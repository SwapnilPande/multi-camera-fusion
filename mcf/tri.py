"""Approach T core: sparse metric points from feature matches, then per-view densification of mono depth.

Sparse points (all cameras are pinhole: the fisheye rig views and the OAK colour images):
  cross     same frame, views of two different fisheyes: midpoint triangulation with the known mounts
  oak       OAK pixel x OAK sensor depth -> 3D point, seen at the matched view pixel (OAK pose re-fitted per frame
            by rotation-only PnP against the fisheye views, which removes most of the wobble)
  temporal  views at frames a != b: triangulated with the rig's relative pose, found by generalized PnP of the
            cross/oak points of one frame seen at the other (odometry only as the initial guess, its scale is
            reported, not used)
Gates: cheirality, parallax angle, reprojection error, range. Repeated observations of one keypoint are merged
(median) and dropped when they disagree. Each point is copied into the other views of the same fisheye (shared
centre, so no occlusion question).

Densify: per view, log(z_sparse / d_mono) = a + b x + c y  (robust IRLS, precision-weighted, ridge prior toward
the frame's pooled scale), optionally + a smooth residual field (Gaussian kernel regression, shrunk to 0 away
from points).
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

SRC = {"cross": 0, "oak": 1, "temporal": 2, "stereo": 3}  # stereo: dense two-view stereo (scripts/run_stereo.py)


@dataclass
class Gates:
    min_parallax_deg: float = 1.5
    max_reproj_px: float = 2.0
    max_range: float = 12.0
    min_range: float = 0.3
    oak_max_depth: float = 6.0
    oak_reproj_px: float = 4.0  # OAK point vs matched view pixel after the wobble fit
    merge_tol: float = 0.08  # |log| spread allowed between repeated observations of a keypoint
    min_conf: float = 0.5  # LightGlue score
    ang_sigma_px: float = 1.0  # pixel noise -> log-depth sigma of triangulated points
    mount_t: float = 0.02  # mount translation uncertainty (m): log-depth sigma += mount_t / baseline (2 fisheyes)


# ---------------------------------------------------------------- geometry (vectorized over matches)

def kvec(cam):
    return np.array([cam.K[0, 0], cam.K[1, 1], cam.K[0, 2], cam.K[1, 2]])


def rays(K, uv):
    """(N,4) fx fy cx cy, (N,2) -> (N,3) z=1 optical rays."""
    return np.stack([(uv[:, 0] - K[:, 2]) / K[:, 0], (uv[:, 1] - K[:, 3]) / K[:, 1], np.ones(len(uv))], 1)


def to_world(T, p):
    return np.einsum("nij,nj->ni", T[:, :3, :3], p) + T[:, :3, 3]


def to_cam(T, P):
    return np.einsum("nji,nj->ni", T[:, :3, :3], P - T[:, :3, 3])


def project(K, q):
    z = q[:, 2]
    zz = np.where(np.abs(z) > 1e-9, z, 1e-9)
    return np.stack([K[:, 0] * q[:, 0] / zz + K[:, 2], K[:, 1] * q[:, 1] / zz + K[:, 3]], 1), z


def midpoint(Ta, Ka, uva, Tb, Kb, uvb):
    """Rays of camera a / b (world_from_optical per row) -> point (N,3), parallax deg, reprojection px (max),
    z in a and b."""
    da = np.einsum("nij,nj->ni", Ta[:, :3, :3], rays(Ka, uva))
    db = np.einsum("nij,nj->ni", Tb[:, :3, :3], rays(Kb, uvb))
    da /= np.linalg.norm(da, axis=1, keepdims=True)
    db /= np.linalg.norm(db, axis=1, keepdims=True)
    ca, cb = Ta[:, :3, 3], Tb[:, :3, 3]
    w = ca - cb
    b = np.sum(da * db, 1)
    d, e = np.sum(da * w, 1), np.sum(db * w, 1)
    den = np.maximum(1 - b * b, 1e-12)
    ta, tb = (b * e - d) / den, (e - b * d) / den
    P = 0.5 * (ca + ta[:, None] * da + cb + tb[:, None] * db)
    par = np.degrees(np.arccos(np.clip(b, -1, 1)))
    qa, qb = to_cam(Ta, P), to_cam(Tb, P)
    ea = np.linalg.norm(project(Ka, qa)[0] - uva, axis=1)
    eb = np.linalg.norm(project(Kb, qb)[0] - uvb, axis=1)
    return P, par, np.maximum(ea, eb), qa[:, 2], qb[:, 2]


def lookup_depth(z, uv, rel_tol=0.03):
    """Sensor depth at (rounded) pixels, 0 where any 3x3 neighbour is invalid or the patch spans an edge."""
    h, w = z.shape
    u = np.clip(np.round(uv[:, 0]).astype(int), 1, w - 2)
    v = np.clip(np.round(uv[:, 1]).astype(int), 1, h - 2)
    patch = np.stack([z[v + dv, u + du] for dv in (-1, 0, 1) for du in (-1, 0, 1)], 1)
    c = patch[:, 4]
    ok = (patch > 0).all(1) & ((patch.max(1) - patch.min(1)) < rel_tol * np.maximum(c, 1e-6))
    return np.where(ok, c, 0.0)


def se3_vec(x):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(x[:3]).as_matrix()
    T[:3, 3] = x[3:]
    return T


def vec_se3(T):
    return np.r_[Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]]


# ---------------------------------------------------------------- pose fits

def fit_oak_rotation(T_oak, p_oak, Tv, Kv, uv, f_scale=2.0):
    """Rotation about the OAK centre so its points (optical frame) land on the matched view pixels.
    Returns corrected base_from_oak, inlier residuals (px)."""
    R0, t0 = T_oak[:3, :3], T_oak[:3, 3]

    def res(w):
        P = (Rotation.from_rotvec(w).as_matrix() @ R0 @ p_oak.T).T + t0
        return (project(Kv, to_cam(Tv, P))[0] - uv).ravel()

    r = least_squares(res, np.zeros(3), loss="soft_l1", f_scale=f_scale)
    T = T_oak.copy()
    T[:3, :3] = Rotation.from_rotvec(r.x).as_matrix() @ R0
    return T, np.linalg.norm(r.fun.reshape(-1, 2), axis=1)


def fit_rel_pose(T0, Pa, Tb, Kb, uvb, Pb, Ta, Ka, uva, f_scale=2.0):
    """base_a_from_base_b: points Pa (base_a) seen at pixels uvb of cameras Tb (base_b frame), and points Pb
    (base_b) seen at uva of cameras Ta (base_a frame). Returns T, per-observation residual px."""

    def res(x):
        T = se3_vec(x)
        r = []
        if len(Pa):
            r.append(project(Kb, to_cam(T[None] @ Tb, Pa))[0] - uvb)
        if len(Pb):
            r.append(project(Ka, to_cam(np.linalg.inv(T)[None] @ Ta, Pb))[0] - uva)
        return np.concatenate(r).ravel()

    r = least_squares(res, vec_se3(T0), loss="soft_l1", f_scale=f_scale)
    return se3_vec(r.x), np.linalg.norm(r.fun.reshape(-1, 2), axis=1)


def calibrate_rig(Tfe, Ofv, Kv, fe_of, cross, oak, trans=False, sig_rot_deg=2.0, sig_t=0.03, f_scale=2.0,
                  gross_px=15.0):
    """Per-fisheye mount correction [Exp(w) R, t + d] from same-frame matches over the clip, structure-less:
    cross = (ca, uva, cb, uvb) between views of different fisheyes (midpoint reprojected into both views);
    oak = (P base, c, uv) OAK sensor points seen in view c (ties down the rig's absolute orientation / scale).
    Returns corrections C (n_fe,4,4) to left-multiply base_from_optical with, and a summary."""
    nfe = len(Tfe)
    npar = 6 if trans else 3
    ca, uva, cb, uvb = cross
    Po, co, uvo = oak

    def mounts(x):
        x = x.reshape(nfe, npar)
        T = Tfe.copy()
        T[:, :3, :3] = Rotation.from_rotvec(x[:, :3]).as_matrix() @ Tfe[:, :3, :3]
        if trans:
            T[:, :3, 3] += x[:, 3:]
        return T[fe_of] @ Ofv

    def data_res(x, keep_c=slice(None), keep_o=slice(None)):
        TV = mounts(x)
        a, b = ca[keep_c], cb[keep_c]
        P = midpoint(TV[a], Kv[a], uva[keep_c], TV[b], Kv[b], uvb[keep_c])[0]
        r1 = project(Kv[a], to_cam(TV[a], P))[0] - uva[keep_c]
        r2 = project(Kv[b], to_cam(TV[b], P))[0] - uvb[keep_c]
        r3 = project(Kv[co[keep_o]], to_cam(TV[co[keep_o]], Po[keep_o]))[0] - uvo[keep_o]
        return np.concatenate([np.c_[r1, r2].ravel(), r3.ravel()])

    x0 = np.zeros(nfe * npar)
    r = data_res(x0)
    nc = len(ca)
    ec = np.abs(r[:4 * nc]).reshape(-1, 4).max(1)
    eo = np.abs(r[4 * nc:]).reshape(-1, 2).max(1)
    kc, ko = ec < gross_px, eo < gross_px
    ca, uva, cb, uvb = ca[kc], uva[kc], cb[kc], uvb[kc]
    Po, co, uvo = Po[ko], co[ko], uvo[ko]
    nc, no = len(ca), len(co)
    sig = np.r_[np.full(3, np.radians(sig_rot_deg)), np.full(3, sig_t)][:npar]

    def res(x):
        return np.r_[data_res(x), (x.reshape(nfe, npar) / sig).ravel() * f_scale]

    before = np.median(np.abs(data_res(x0)))
    sol = least_squares(res, x0, loss="soft_l1", f_scale=f_scale, x_scale=np.tile(sig, nfe))
    x = sol.x.reshape(nfe, npar).copy()
    if no < 50:  # cross rows barely see a common rotation / translation of the whole rig: keep it at 0
        x -= x.mean(0)
    rd = data_res(x.ravel())
    C = np.tile(np.eye(4), (nfe, 1, 1))
    for j in range(nfe):
        T1 = Tfe[j].copy()
        T1[:3, :3] = Rotation.from_rotvec(x[j, :3]).as_matrix() @ Tfe[j][:3, :3]
        if trans:
            T1[:3, 3] += x[j, 3:]
        C[j] = T1 @ np.linalg.inv(Tfe[j])
    summ = {"cross_rows": int(nc), "oak_rows": int(no), "median_abs_px_before": float(before),
            "median_abs_px_after": float(np.median(np.abs(rd))),
            "oak_median_px_after": float(np.median(np.abs(rd[4 * nc:]))) if no else None,
            "rot_deg": np.degrees(x[:, :3]).round(3).tolist(),
            "trans_m": x[:, 3:].round(4).tolist() if trans else None}
    return C, summ


def calib_rows(m, Tcam, Kcam, is_view, fe_of, oak_depth, g, max_rows=12000, rng=np.random.default_rng(0)):
    """Same-frame rows for calibrate_rig from matches (frame/camera indices as in build_sparse)."""
    keep = (m["conf"] >= g.min_conf) & (m["fa"] == m["fb"])
    fa, ca, cb, uva, uvb = m["fa"][keep], m["ca"][keep], m["cb"][keep], m["uva"][keep].astype(float), m["uvb"][keep].astype(float)
    s = is_view[ca] & is_view[cb] & (fe_of[ca] != fe_of[cb])
    s = np.nonzero(s)[0]
    if len(s) > max_rows:
        s = rng.choice(s, max_rows, replace=False)
    cross = (ca[s], uva[s], cb[s], uvb[s])
    sw = is_view[ca] & ~is_view[cb]
    ca, cb = np.where(sw, cb, ca), np.where(sw, ca, cb)
    uva, uvb = np.where(sw[:, None], uvb, uva), np.where(sw[:, None], uva, uvb)
    o = ~is_view[ca] & is_view[cb]
    z = np.zeros(len(ca))
    for (k, c), d in oak_depth.items():
        t = o & (fa == k) & (ca == c)
        if t.any():
            z[t] = lookup_depth(d, uva[t])
    o &= (z > g.min_range) & (z < g.oak_max_depth)
    P = to_world(Tcam[fa[o], ca[o]], rays(Kcam[ca[o]], uva[o]) * z[o, None])
    return cross, (P, cb[o], uvb[o])


# ---------------------------------------------------------------- sparse points over a clip

def key_of(f, c, uv):
    """Hashable keypoint identity (DISK keypoints are shared by every pair an image takes part in)."""
    q = np.round(uv * 8).astype(np.int64)
    return (np.asarray(f, np.int64) * 64 + np.asarray(c, np.int64)) * (1 << 40) + q[:, 0] * (1 << 20) + q[:, 1]


def build_sparse(m, frames, Tcam, Kcam, is_view, fe_of, oak_depth, odom, g=Gates(), temporal=True, log=print):
    """m: matches (fa, ca, fb, cb as frame index k / camera index; uva, uvb, conf), restricted to usable cameras.
    Tcam (F,C,4,4) base_from_optical (OAK rows: recorded pose, refined here), Kcam (C,4), is_view (C,), fe_of (C,)
    fisheye id per view (-1 for OAKs), oak_depth {(k, c): z image}, odom (F,4,4) odom_from_base.
    Returns obs dict (k, c, u, v, z, sig, src) on view cameras, refined Tcam, stats."""
    F, C = Tcam.shape[:2]
    Tcam = Tcam.copy()
    keep = m["conf"] >= g.min_conf
    fa, ca, fb, cb = m["fa"][keep], m["ca"][keep], m["fb"][keep], m["cb"][keep]
    uva, uvb = m["uva"][keep].astype(float), m["uvb"][keep].astype(float)
    # orient OAK-involving rows so the OAK is side a
    sw = is_view[ca] & ~is_view[cb]
    fa, fb, ca, cb = np.where(sw, fb, fa), np.where(sw, fa, fb), np.where(sw, cb, ca), np.where(sw, ca, cb)
    uva, uvb = np.where(sw[:, None], uvb, uva), np.where(sw[:, None], uva, uvb)
    stats = {"matches": int(len(fa))}
    obs = {k: [] for k in ("k", "c", "u", "v", "z", "sig", "src", "key")}
    metric = {}  # keypoint key -> point in its frame's base, sigma (log)

    def add(k, c, uv, z, sig, src, keys):
        obs["k"].append(k); obs["c"].append(c); obs["u"].append(uv[:, 0]); obs["v"].append(uv[:, 1])
        obs["z"].append(z); obs["sig"].append(sig); obs["src"].append(np.full(len(z), SRC[src])); obs["key"].append(keys)

    # ---- OAK points (side a = OAK with sensor depth, side b = a view)
    oak_rows = ~is_view[ca] & is_view[cb]
    za = np.zeros(len(fa))
    for (k, c), z in oak_depth.items():
        s = oak_rows & (fa == k) & (ca == c)
        if s.any():
            za[s] = lookup_depth(z, uva[s])
    oak_rows &= (za > g.min_range) & (za < g.oak_max_depth)
    p_oak = rays(Kcam[ca], uva) * za[:, None]
    same = fa == fb
    wob = []
    for k in range(F):
        for c in np.nonzero(~is_view)[0]:
            s = oak_rows & same & (fa == k) & (ca == c)
            T0 = Tcam[k, c].copy()
            if s.any():  # gross gate (wrong matches are common, e.g. aliasing on repetitive texture)
                e0 = np.linalg.norm(project(Kcam[cb[s]], to_cam(Tcam[k, cb[s]], to_world(T0[None], p_oak[s])))[0] - uvb[s], axis=1)
                s[np.nonzero(s)[0][e0 > 25.0]] = False
            if s.sum() < 15:
                continue
            T, r = fit_oak_rotation(T0, p_oak[s], Tcam[k, cb[s]], Kcam[cb[s]], uvb[s])
            if (r < g.oak_reproj_px).sum() >= 10:
                Tcam[k, c] = T
                ang = np.degrees(np.linalg.norm(Rotation.from_matrix(T[:3, :3] @ T0[:3, :3].T).as_rotvec()))
                wob.append(ang)
    stats["oak_wobble_fit_deg"] = float(np.mean(wob)) if wob else None
    # same-frame OAK points
    s = oak_rows & same
    P = to_world(Tcam[fa[s], ca[s]], p_oak[s])
    q = to_cam(Tcam[fb[s], cb[s]], P)
    e = np.linalg.norm(project(Kcam[cb[s]], q)[0] - uvb[s], axis=1)
    ok = (e < g.oak_reproj_px) & (q[:, 2] > g.min_range)
    idx = np.nonzero(s)[0][ok]
    sig_oak = 0.01 + 0.01 * za[idx]
    kb_ = key_of(fb[idx], cb[idx], uvb[idx])
    add(fb[idx], cb[idx], uvb[idx], q[ok, 2], sig_oak, "oak", kb_)
    for kk, PP, sg in zip(kb_, P[ok], sig_oak):
        metric[kk] = (PP, sg)
    for kk, PP, sg in zip(key_of(fa[idx], ca[idx], uva[idx]), P[ok], sig_oak):
        metric[kk] = (PP, sg)
    stats["oak_points"] = int(ok.sum())
    stats["oak_rows"] = int(s.sum())

    # ---- cross-camera triangulation (same frame, different fisheyes)
    vv = is_view[ca] & is_view[cb]
    s = vv & same & (fe_of[ca] != fe_of[cb])
    P, par, err, z1, z2 = midpoint(Tcam[fa[s], ca[s]], Kcam[ca[s]], uva[s], Tcam[fb[s], cb[s]], Kcam[cb[s]], uvb[s])
    rng = np.linalg.norm(P - Tcam[fa[s], ca[s], :3, 3], axis=1)
    ok = (z1 > g.min_range) & (z2 > g.min_range) & (par > g.min_parallax_deg) & (err < g.max_reproj_px) & (rng < g.max_range)
    idx = np.nonzero(s)[0][ok]
    B = np.linalg.norm(Tcam[fa[idx], ca[idx], :3, 3] - Tcam[fb[idx], cb[idx], :3, 3], axis=1)
    sig = np.hypot(g.ang_sigma_px / Kcam[ca[idx], 0] / np.radians(par[ok]) * np.sqrt(2), g.mount_t / B) + 0.005
    ka_, kb_ = key_of(fa[idx], ca[idx], uva[idx]), key_of(fb[idx], cb[idx], uvb[idx])
    add(fa[idx], ca[idx], uva[idx], z1[ok], sig, "cross", ka_)
    add(fb[idx], cb[idx], uvb[idx], z2[ok], sig, "cross", kb_)
    for keys in (ka_, kb_):
        for kk, PP, sg in zip(keys, P[ok], sig):
            if kk not in metric or metric[kk][1] > sg:
                metric[kk] = (PP, sg)
    stats["cross_rows"], stats["cross_points"] = int(s.sum()), int(ok.sum())

    # ---- relative poses between frames by generalized PnP of metric keypoints
    pairs = sorted({(int(a), int(b)) for a, b in zip(fa[fa != fb], fb[fa != fb])})
    rel, odom_ratio = {}, []
    for a, b in pairs:
        rows = np.nonzero(((fa == a) & (fb == b)) | ((fa == b) & (fb == a)))[0]
        # orient rows a -> b
        A = fa[rows] == a
        rka, rkb = np.where(A, ca[rows], cb[rows]), np.where(A, cb[rows], ca[rows])
        ruva, ruvb = np.where(A[:, None], uva[rows], uvb[rows]), np.where(A[:, None], uvb[rows], uva[rows])
        keya, keyb = key_of(np.full(len(rows), a), rka, ruva), key_of(np.full(len(rows), b), rkb, ruvb)
        ia = [j for j, kk in enumerate(keya) if kk in metric]
        ib = [j for j, kk in enumerate(keyb) if kk in metric]
        T0 = np.linalg.inv(odom[a]) @ odom[b]
        if len(ia) + len(ib) < 20:
            continue
        Pa = np.array([metric[keya[j]][0] for j in ia]).reshape(-1, 3)
        Pb = np.array([metric[keyb[j]][0] for j in ib]).reshape(-1, 3)
        T, r = fit_rel_pose(T0, Pa, Tcam[b, rkb[ia]], Kcam[rkb[ia]], ruvb[ia],
                            Pb, Tcam[a, rka[ib]], Kcam[rka[ib]], ruva[ib])
        if (r < 2.0).sum() < 15:
            continue
        rel[a, b] = T
        if np.linalg.norm(T0[:3, 3]) > 0.02:
            odom_ratio.append(np.linalg.norm(T[:3, 3]) / np.linalg.norm(T0[:3, 3]))
    stats["frame_pairs"], stats["pairs_posed"] = len(pairs), len(rel)
    stats["odom_scale_vs_pnp"] = float(np.median(odom_ratio)) if odom_ratio else None
    stats["temporal_points"] = 0
    stats["temporal_oak_points"] = 0
    if temporal and rel:
        # rows between posed frame pairs, expressed in frame a's base
        tr = np.array([(int(x), int(y)) in rel or (int(y), int(x)) in rel for x, y in zip(fa, fb)]) & (fa != fb)
        Tab = np.tile(np.eye(4), (len(fa), 1, 1))
        for j in np.nonzero(tr)[0]:
            x, y = int(fa[j]), int(fb[j])
            Tab[j] = rel[x, y] if (x, y) in rel else np.linalg.inv(rel[y, x])
        # view <-> view
        s = tr & vv
        Ta, Tb = Tcam[fa[s], ca[s]], Tab[s] @ Tcam[fb[s], cb[s]]
        P, par, err, z1, z2 = midpoint(Ta, Kcam[ca[s]], uva[s], Tb, Kcam[cb[s]], uvb[s])
        rng = np.linalg.norm(P - Ta[:, :3, 3], axis=1)
        ok = (z1 > g.min_range) & (z2 > g.min_range) & (par > g.min_parallax_deg) & (err < g.max_reproj_px) & (rng < g.max_range)
        idx = np.nonzero(s)[0][ok]
        B = np.linalg.norm(Ta[ok, :3, 3] - Tb[ok, :3, 3], axis=1)
        mt = np.where(fe_of[ca[idx]] != fe_of[cb[idx]], g.mount_t, 0.0)  # same fisheye: mount error cancels
        sig = np.hypot(g.ang_sigma_px / Kcam[ca[idx], 0] / np.radians(par[ok]) * np.sqrt(2), mt / B) + 0.01
        add(fa[idx], ca[idx], uva[idx], z1[ok], sig, "temporal", key_of(fa[idx], ca[idx], uva[idx]))
        add(fb[idx], cb[idx], uvb[idx], z2[ok], sig, "temporal", key_of(fb[idx], cb[idx], uvb[idx]))
        stats["temporal_rows"], stats["temporal_points"] = int(s.sum()), int(ok.sum())
        # OAK (frame a) -> view (frame b)
        s = tr & oak_rows
        P = to_world(Tcam[fa[s], ca[s]], p_oak[s])
        Tb = Tab[s] @ Tcam[fb[s], cb[s]]
        q = to_cam(Tb, P)
        e = np.linalg.norm(project(Kcam[cb[s]], q)[0] - uvb[s], axis=1)
        ok = (e < g.oak_reproj_px) & (q[:, 2] > g.min_range)
        idx = np.nonzero(s)[0][ok]
        add(fb[idx], cb[idx], uvb[idx], q[ok, 2], 0.015 + 0.01 * za[idx], "oak", key_of(fb[idx], cb[idx], uvb[idx]))
        stats["temporal_oak_points"] = int(ok.sum())
    out = {k: np.concatenate(v) if v else np.zeros(0) for k, v in obs.items()}
    out["rel"] = rel
    return out, Tcam, stats


def merge(obs, tol):
    """One observation per keypoint: precision-weighted mean of log z; drop keypoints whose estimates disagree."""
    key = obs["key"]
    order = np.argsort(key, kind="stable")
    key_s = key[order]
    starts = np.r_[0, np.nonzero(np.diff(key_s))[0] + 1]
    lz = np.log(obs["z"][order])
    w = 1 / obs["sig"][order] ** 2
    sw = np.add.reduceat(w, starts)
    mean = np.add.reduceat(w * lz, starts) / sw
    lo = np.minimum.reduceat(lz, starts)
    hi = np.maximum.reduceat(lz, starts)
    n = np.diff(np.r_[starts, len(key_s)])
    ok = (hi - lo) < tol
    first = order[starts]
    out = {k: obs[k][first][ok] for k in ("k", "c", "u", "v", "src")}
    out["z"] = np.exp(mean[ok])
    out["sig"] = (1 / np.sqrt(sw[ok]))
    out["n"] = n[ok]
    return out, int((~ok).sum())


def oak_grid_points(Tk, Kcam, V, oak_imgs, valid, step=8, min_range=0.3, max_depth=6.0):
    """OAK sensor depth on a pixel grid (OAK pose = this frame's, wobble-corrected) -> z in every view it lands in.
    Tk (C,4,4) one frame's cameras, oak_imgs {camera index: z image}. Returns c, u, v, z, sig (sig as OAK points)."""
    out = {k: [] for k in ("c", "u", "v", "z", "sig")}
    for c, z in oak_imgs.items():
        h, w = z.shape
        vv, uu = np.mgrid[step // 2:h:step, step // 2:w:step]
        uv = np.stack([uu.ravel(), vv.ravel()], 1).astype(float)
        d = lookup_depth(z, uv)
        ok = (d > min_range) & (d < max_depth)
        P = to_world(np.repeat(Tk[c][None], ok.sum(), 0), rays(np.repeat(Kcam[c][None], ok.sum(), 0), uv[ok]) * d[ok, None])
        for j in range(V):
            uvj, zj = project(np.repeat(Kcam[j][None], len(P), 0), to_cam(np.repeat(Tk[j][None], len(P), 0), P))
            hj, wj = valid[j].shape
            ui, vi = np.round(uvj[:, 0]).astype(int), np.round(uvj[:, 1]).astype(int)
            ins = (zj > min_range) & (ui >= 0) & (ui < wj) & (vi >= 0) & (vi < hj)
            ins[ins] = valid[j][vi[ins], ui[ins]]
            for k, val in (("c", np.full(ins.sum(), j)), ("u", uvj[ins, 0]), ("v", uvj[ins, 1]), ("z", zj[ins]),
                           ("sig", 0.01 + 0.01 * zj[ins])):
                out[k].append(val)
    return {k: np.concatenate(v) if v else np.zeros(0) for k, v in out.items()}


def spread_to_siblings(obs, Kcam, R_fv, fe_of, valid, is_view):
    """Copy each view point into the other views of its fisheye (same centre: a rotation)."""
    V = len(R_fv)
    rows = {k: [obs[k]] for k in ("k", "c", "u", "v", "z", "sig", "src", "n")}
    q = rays(Kcam[obs["c"]], np.stack([obs["u"], obs["v"]], 1)) * obs["z"][:, None]
    p_fe = np.einsum("nij,nj->ni", R_fv[obs["c"]], q)  # fisheye optical frame
    for c2 in range(V):
        s = (fe_of[obs["c"]] == fe_of[c2]) & (obs["c"] != c2)
        if not s.any():
            continue
        q2 = p_fe[s] @ R_fv[c2]  # R_fv^T p
        uv, z = project(np.repeat(Kcam[c2][None], s.sum(), 0), q2)
        h, w = valid[c2].shape
        u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        ins = (z > 0.1) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        ins[ins] = valid[c2][v[ins], u[ins]]
        for k, val in (("k", obs["k"][s][ins]), ("c", np.full(ins.sum(), c2)), ("u", uv[ins, 0]), ("v", uv[ins, 1]),
                       ("z", z[ins]), ("sig", obs["sig"][s][ins]), ("src", obs["src"][s][ins]), ("n", obs["n"][s][ins])):
            rows[k].append(val)
    return {k: np.concatenate(v) for k, v in rows.items()}


# ---------------------------------------------------------------- densification

def _xy(w, h, u, v):
    return 2 * u / (w - 1) - 1, 2 * v / (h - 1) - 1


def wmedian(x, w):
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return float(x[o][np.searchsorted(cw, cw[-1] / 2)])


def fit_view(depth, valid, u, v, z, sig, a0, prior_n=8.0, sig0=0.05, huber=2.0, iters=8, quad=False,
             init_gate=0.3, gate=0.05):
    """Robust weighted LSQ of log(z / depth) = a + b x + c y (+ x^2, y^2, xy) with a ridge prior a ~ a0, b, c ~ 0.
    prior_n: prior strength in 'points of sigma sig0'. Outliers (wrong matches, e.g. aliasing along the epipolar
    line, pass every geometric gate): points further than init_gate (log) from the view's weighted median are
    dropped up front, and after each solve points with |residual| > gate + 2 sigma get weight 0.
    Returns params, (u, v, residuals, weights) of the points (weight 0 = rejected)."""
    h, w = depth.shape
    ui, vi = np.clip(np.round(u).astype(int), 0, w - 1), np.clip(np.round(v).astype(int), 0, h - 1)
    d = depth[vi, ui]
    ok = valid[vi, ui] & (d > 0.05) & np.isfinite(d)
    x, y = _xy(w, h, ui[ok], vi[ok])
    t = np.log(z[ok]) - np.log(d[ok])
    sg = sig[ok]
    s = np.sqrt(sg ** 2 + 0.03 ** 2)  # + mono shape noise at a pixel
    cols = [np.ones_like(x), x, y] + ([x * x, y * y, x * y] if quad else [])
    A = np.stack(cols, 1)
    npar = A.shape[1]
    p0 = np.zeros(npar)
    p0[0] = a0
    Lp = np.full(npar, prior_n / sig0 ** 2) * np.r_[1.0, 4.0, 4.0, 16.0, 16.0, 16.0][:npar]
    p = p0.copy()
    wr = np.ones(len(t))
    if init_gate and len(t) >= 5:
        wr = (np.abs(t - wmedian(t, 1 / s ** 2)) < init_gate).astype(float)
    for _ in range(iters):
        W = wr / s ** 2
        H = A.T @ (A * W[:, None]) + np.diag(Lp)
        p = np.linalg.solve(H, A.T @ (W * t) + Lp * p0)
        ra = A @ p - t
        wr = np.minimum(1.0, huber / np.maximum(np.abs(ra / s), 1e-9))
        if gate:
            wr *= np.abs(ra) < gate + 2 * sg
    return p, (ui[ok], vi[ok], t - A @ p, wr / s ** 2)


def apply_view(depth, p, field=None):
    h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w]
    x, y = _xy(w, h, u, v)
    cols = [np.ones_like(x), x, y, x * x, y * y, x * y][:len(p)]
    ls = sum(c * pp for c, pp in zip(cols, p))
    if field is not None:
        ls = ls + field
    return depth * np.exp(ls)


def residual_field(shape, u, v, r, w, sigma_px=40.0, prior=None, step=8):
    """Kernel regression of residuals r (log) at (u, v), weights w; shrinks to 0 where support is low.
    prior: weight of a zero pseudo-observation per kernel (default: 2 typical points)."""
    h, w_ = shape
    if len(r) == 0:
        return np.zeros(shape)
    gv, gu = np.mgrid[step // 2:h:step, step // 2:w_:step]
    G = np.stack([gu.ravel(), gv.ravel()], 1).astype(float)
    num = np.zeros(len(G))
    den = np.zeros(len(G))
    for i0 in range(0, len(r), 2000):
        d2 = ((G[:, None, :] - np.stack([u[i0:i0 + 2000], v[i0:i0 + 2000]], 1)[None]) ** 2).sum(2)
        K = np.exp(-0.5 * d2 / sigma_px ** 2) * w[None, i0:i0 + 2000]
        num += K @ r[i0:i0 + 2000]
        den += K.sum(1)
    lam = 2 * np.median(w) if prior is None else prior
    f = (num / (den + lam)).reshape(gu.shape)
    import cv2
    return cv2.resize(f.astype(np.float32), (w_, h), interpolation=cv2.INTER_LINEAR)
