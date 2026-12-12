"""Dense two-view stereo between overlapping fisheyes, carried onto the rig views.

For a rig view of fisheye A and a partner fisheye B: a rectified pinhole pair with one shared rotation
(base_from_rect: x along the baseline, z = the view's axis made perpendicular to the baseline, image kept upright
by choosing which of A / B is the left camera), sampled straight from the two fisheye images (one resampling).
A matcher gives disparity with A as reference and with B as reference; left-right consistency keeps pixels whose
disparities agree. z_rect = f B / d is carried into the view (A's centre: a rotation, so no occlusion question).
Log-depth sigma of a pixel: sig_disp / d (disparity noise in px over disparity).
"""

from dataclasses import dataclass

import cv2
import numpy as np


PAIRS = [(i, j) for i in range(6) for j in range(i + 1, 6)]  # fisheye index pairs (FISHEYES order)


@dataclass
class RectPair:
    R: np.ndarray  # 3x3 base_from_rect (both cameras)
    f: float
    cx: float
    cy: float
    w: int
    h: int
    B: float  # baseline (m)
    a_left: bool  # fisheye A is the left image
    map_a: tuple  # (map_x, map_y, valid) into fisheye A's image
    map_b: tuple


def fisheye_maps(fe, R, f, cx, cy, w, h, max_theta=95.0):
    """Rectified pinhole (rotation R = base_from_rect, centre = the fisheye's) -> fisheye pixel maps + validity."""
    v, u = np.mgrid[0:h, 0:w]
    r = np.stack([(u.ravel() - cx) / f, (v.ravel() - cy) / f, np.ones(u.size)], 1)
    q = r @ (fe.base_from_optical[:3, :3].T @ R).T
    uv, th = fe.project(q)
    ok = (th < np.radians(max_theta)) & (uv[:, 0] >= 0) & (uv[:, 0] <= fe.width - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= fe.height - 1)
    return uv[:, 0].reshape(h, w).astype(np.float32), uv[:, 1].reshape(h, w).astype(np.float32), ok.reshape(h, w)


def rect_rotation(view_R, baseline, min_sep_deg=30.0):
    """base_from_rect for a view (base_from_optical rotation) and the baseline A->B (base). None when the view looks
    within min_sep_deg of the baseline (epipole in view). Returns R, a_left."""
    bh = baseline / np.linalg.norm(baseline)
    z = view_R[:, 2] - (view_R[:, 2] @ bh) * bh
    if np.linalg.norm(z) < np.sin(np.radians(min_sep_deg)):
        return None, None
    z /= np.linalg.norm(z)
    x = bh
    a_left = True
    if np.cross(z, x) @ view_R[:, 1] < 0:  # keep the image upright (y like the view's y)
        x, a_left = -bh, False
    return np.stack([x, np.cross(z, x), z], 1), a_left


def rect_pair(fe_a, fe_b, view, f, max_tan=1.7, max_px=900_000, pad=0.0):
    """Rectified pair covering `view` (a View of fisheye A, posed: base_from_optical in base) at focal f (reduced
    when the image would exceed max_px), widened by `pad` px on the side B's matches of near points move to (so they
    stay inside B's image). Returns RectPair or None (view along the baseline)."""
    b = fe_b.base_from_optical[:3, 3] - fe_a.base_from_optical[:3, 3]
    R, a_left = rect_rotation(view.base_from_optical[:3, :3], b)
    if R is None:
        return None
    vv, uu = np.nonzero(view.valid[::8, ::8])
    q = view.rays(np.stack([uu * 8, vv * 8], 1)) @ (R.T @ view.base_from_optical[:3, :3]).T
    q = q[q[:, 2] > 0.2]
    x, y = np.clip(q[:, 0] / q[:, 2], -max_tan, max_tan), np.clip(q[:, 1] / q[:, 2], -max_tan, max_tan)
    ext = (x.max() - x.min() + pad / f) * (y.max() - y.min())
    f = min(f, np.sqrt(max_px / ext))
    w, h = int(np.ceil(f * (x.max() - x.min()) + pad)) + 1, int(np.ceil(f * (y.max() - y.min()))) + 1
    w, h = w + (-w) % 8, h + (-h) % 8
    cx, cy = -f * x.min() + (pad if a_left else 0), -f * y.min()  # A left: B sees near points further left
    return RectPair(R, f, cx, cy, w, h, float(np.linalg.norm(b)), a_left,
                    fisheye_maps(fe_a, R, f, cx, cy, w, h), fisheye_maps(fe_b, R, f, cx, cy, w, h))


def rect_images(rp, img_a, img_b):
    """(left, right) rectified images and their validity."""
    ia = cv2.remap(img_a, rp.map_a[0], rp.map_a[1], cv2.INTER_LINEAR, borderValue=0)
    ib = cv2.remap(img_b, rp.map_b[0], rp.map_b[1], cv2.INTER_LINEAR, borderValue=0)
    ia[~rp.map_a[2]] = 0
    ib[~rp.map_b[2]] = 0
    return (ia, ib, rp.map_a[2], rp.map_b[2]) if rp.a_left else (ib, ia, rp.map_b[2], rp.map_a[2])


def lr_check(d_ref, d_other, ref_left, tol=1.0, valid_other=None):
    """Pixels of the reference disparity (> 0) whose match in the other image has a disparity within tol px.
    ref_left: the reference is the left image (match at u - d), else the right (match at u + d)."""
    h, w = d_ref.shape
    u = np.arange(w)[None].repeat(h, 0).astype(np.float32)
    um = u - d_ref if ref_left else u + d_ref
    dm = cv2.remap(d_other.astype(np.float32), um.astype(np.float32), np.arange(h, dtype=np.float32)[:, None].repeat(w, 1),
                   cv2.INTER_LINEAR, borderValue=-1e6)
    ok = (d_ref > 0) & (np.abs(dm - d_ref) < tol) & (um >= 0) & (um <= w - 1)
    if valid_other is not None:
        ui = np.clip(np.round(um).astype(int), 0, w - 1)
        ok &= valid_other[np.arange(h)[:, None], ui]
    return ok


def match_both(matcher, left, right):
    """Disparity with the left image as reference and with the right as reference (positive), via a horizontal flip.
    matcher: (N,H,W,3) left batch, (N,H,W,3) right batch -> (N,H,W) left disparities (0 = invalid)."""
    d = matcher(np.stack([left, right[:, ::-1]]), np.stack([right, left[:, ::-1]]))
    return d[0], np.ascontiguousarray(d[1][:, ::-1])


def view_depth(rp, view, d_a, ok_a, sig_disp=0.5, min_disp=1.0):
    """A-reference rectified disparity (masked by ok_a) -> view z-depth and log-depth sigma (0 = none).
    The view must share fisheye A's centre (posed: base_from_optical in base)."""
    h, w = view.valid.shape
    v, u = np.mgrid[0:h, 0:w]
    q = view.rays(np.stack([u.ravel(), v.ravel()], 1)) @ (rp.R.T @ view.base_from_optical[:3, :3]).T
    qz = np.maximum(q[:, 2], 1e-6)
    ur = np.round(rp.f * q[:, 0] / qz + rp.cx).astype(int)
    vr = np.round(rp.f * q[:, 1] / qz + rp.cy).astype(int)
    ins = (q[:, 2] > 0.05) & (ur >= 0) & (ur < rp.w) & (vr >= 0) & (vr < rp.h) & view.valid.ravel()
    d = np.zeros(h * w, np.float32)
    d[ins] = np.where(ok_a[vr[ins], ur[ins]], d_a[vr[ins], ur[ins]], 0)
    d[d < min_disp] = 0
    z = np.where(d > 0, rp.f * rp.B / np.maximum(d, 1e-6) / qz, 0).astype(np.float32)
    sig = np.where(d > 0, sig_disp / np.maximum(d, 1e-6), 0).astype(np.float32)
    return z.reshape(h, w), sig.reshape(h, w)


def merge_estimates(zs, sigs, agree=0.05):
    """Per pixel over several estimates (0 = none): the lowest-sigma one; dropped where another estimate
    disagrees by more than `agree` (log) beyond both sigmas. Returns z, sig, number of agreeing estimates, index of
    the estimate kept (-1 = none)."""
    Z, S = np.stack(zs), np.stack(sigs)
    has = Z > 0
    Sm = np.where(has, S, np.inf)
    best = np.argmin(Sm, 0)
    zb = np.take_along_axis(Z, best[None], 0)[0]
    sb = np.take_along_axis(S, best[None], 0)[0]
    lz = np.log(np.where(has, Z, 1.0))
    diff = np.abs(lz - np.log(np.maximum(zb, 1e-6))[None])
    tol = agree + 2 * np.hypot(np.where(has, S, 0), sb[None])
    clash = (has & (diff > tol)).any(0)
    n = (has & (diff <= tol)).sum(0)
    keep = (zb > 0) & ~clash
    return np.where(keep, zb, 0), np.where(keep, sb, 0), np.where(keep, n, 0).astype(np.uint8), np.where(keep, best, -1)


def fine_field(r, w, sigma, prior):
    """Normalized Gaussian convolution of a residual image r with weights w (0 = no data); shrinks to 0 where the
    local weight is small compared to `prior`."""
    num = cv2.GaussianBlur((r * w).astype(np.float32), (0, 0), sigma)
    den = cv2.GaussianBlur(w.astype(np.float32), (0, 0), sigma)
    return num / (den + prior)


def sgbm_matcher(max_disp=256, block=5):
    """Classic semi-global matching (OpenCV), disparity of the left image (0 = invalid)."""
    nd = int(np.ceil(max_disp / 16) * 16)
    sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=nd, blockSize=block, P1=8 * 3 * block ** 2,
                                 P2=32 * 3 * block ** 2, disp12MaxDiff=-1, uniquenessRatio=10, speckleWindowSize=100,
                                 speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)

    def match(lefts, rights):
        d = np.stack([sgbm.compute(np.ascontiguousarray(l), np.ascontiguousarray(r)) for l, r in zip(lefts, rights)])
        d = d.astype(np.float32) / 16.0
        d[d <= 0] = 0
        return d
    return match


def consistency(Z, PR, cams, stride=4, max_r=0.1):
    """Cross-view agreement of stereo depth from different fisheye pairs in one frame. Z, PR (V,H,W): z-depth and pair
    id (255 = none); cams: posed views (base_from_optical, K). Each stereo pixel (every stride px) of view c is carried
    into every other view; where that view has stereo from another pair, r = log(z there / z carried) estimates
    s_p - s_q (log-scales to apply to pair p and pair q). Returns {(p, q): r array}, |r| > max_r dropped (occlusions)."""
    out = {}
    for c, cam in enumerate(cams):
        vv, uu = np.nonzero(Z[c][::stride, ::stride] > 0)
        vv, uu = vv * stride, uu * stride
        if not len(vv):
            continue
        P = cam.rays(np.stack([uu, vv], 1)) * Z[c][vv, uu][:, None]
        P = P @ cam.base_from_optical[:3, :3].T + cam.base_from_optical[:3, 3]
        p_id = PR[c][vv, uu]
        for c2, cam2 in enumerate(cams):
            if c2 == c:
                continue
            q = (P - cam2.base_from_optical[:3, 3]) @ cam2.base_from_optical[:3, :3]
            uv, ins = cam2.project(q)
            u2, v2 = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
            ins &= (u2 >= 0) & (u2 < Z.shape[2]) & (v2 >= 0) & (v2 < Z.shape[1])
            idx = np.nonzero(ins)[0]
            zq, q_id = Z[c2][v2[idx], u2[idx]], PR[c2][v2[idx], u2[idx]]
            ok = (zq > 0) & (q_id != p_id[idx])
            r = np.log(np.maximum(zq[ok], 1e-6) / q[idx[ok], 2])
            keep = np.abs(r) < max_r
            pq = p_id[idx[ok]][keep].astype(int) * 256 + q_id[ok][keep].astype(int)
            for key in np.unique(pq):
                out.setdefault((key // 256, key % 256), []).append(r[keep][pq == key])
    return {k: np.concatenate(v) for k, v in out.items()}


def pair_scales(rows, baselines, sig_t=0.005, sig_r=0.005, min_n=200):
    """Per fisheye-pair log-scales s (z_corrected = z * exp(s)) from cross-pair agreement rows {(p, q): r array}
    (r ~ s_p - s_q, median used) and a prior s_p ~ 0 with sigma sig_t * sqrt(2) / baseline (a mount translation error
    of sig_t per camera changes a pair's baseline length, hence its depth scale, by about that much: short baselines
    are loose, long ones anchor the gauge). baselines (P,) m, nan for unused pairs. Returns s (P,)."""
    P = len(baselines)
    used = np.isfinite(baselines)
    H = np.diag(np.where(used, (baselines / (sig_t * np.sqrt(2))) ** 2, 1.0))
    g = np.zeros(P)
    for (p, q), r in rows.items():
        if len(r) < min_n or not (used[p] and used[q]):
            continue
        a = np.zeros(P)
        a[p], a[q] = 1, -1
        H += np.outer(a, a) / sig_r ** 2
        g += a * np.median(r) / sig_r ** 2
    return np.linalg.solve(H, g)
