"""Approach AM: same-frame sparse matches as extra constraints on approach A's per-view log-scale solve.

Rows for align.solve_scales(extra=...), none of which reproject dense depth through possibly-wrong poses:
  ff_rows   fisheye view <-> fisheye view. With known mounts the triangle (centre_i, centre_j, point) fixes the
            ratio of the two ranges by its angles alone (law of sines; stays well-conditioned at small parallax)
            and, when the parallax allows, each absolute range (triangulation). Views of one fisheye share a
            centre: the two ranges are equal.
  oak_rows  fisheye view <-> OAK. The OAK's sensor depth at its matched pixel is a metric point; its range along
            the view's exact ray (projection onto the ray, first-order blind to pose error across the ray) is an
            anchor.
OAK wobble from the same matches: oak_pnp, a generalized PnP (OAK's own metric points vs rays from several
fisheye centres), robust Gauss-Newton with a prior around the recorded pose, 6-DoF or rotation-only about the
OAK centre (the register.py convention).
"""

import numpy as np
from scipy.spatial.transform import Rotation

from .align import _xy


def view_rays(cam, uv):
    """(N,2) pixels -> unit rays in base, (N,) norm of the z=1 ray (range = z-depth * norm)."""
    r = cam.rays(uv)
    n = np.linalg.norm(r, axis=1)
    return (r / n[:, None]) @ cam.base_from_optical[:3, :3].T, n


def frame_matches(m, i, conf_min=0.2):
    """Same-frame matches of clip frame i from matches.npz: (name_a, name_b, uva, uvb)."""
    s = (m["fa"] == i) & (m["fb"] == i) & (m["conf"] >= conf_min)
    names = np.asarray(m["cams"])
    return names[m["ca"][s]], names[m["cb"][s]], m["uva"][s].astype(float), m["uvb"][s].astype(float)


def drop_masked(na, nb, uva, uvb, masks):
    """Drop matches with either end on a masked pixel (masks: image name -> bool image, e.g. the chair body)."""
    keep = np.ones(len(na), bool)
    for names, uv in ((na, uva), (nb, uvb)):
        for n in np.unique(names):
            if n in masks:
                s = names == n
                h, w = masks[n].shape
                u = np.clip(np.round(uv[s, 0]).astype(int), 0, w - 1)
                v = np.clip(np.round(uv[s, 1]).astype(int), 0, h - 1)
                keep[s] &= ~masks[n][v, u]
    return na[keep], nb[keep], uva[keep], uvb[keep]


def _lookup(item, uv):
    u = np.clip(np.round(uv[:, 0]).astype(int), 0, item.depth.shape[1] - 1)
    v = np.clip(np.round(uv[:, 1]).astype(int), 0, item.depth.shape[0] - 1)
    d = item.depth[v, u]
    return d, item.valid[v, u] & (d > 0.05) & np.isfinite(d)


def _w(sigma, ref):
    return (ref / np.maximum(sigma, ref)) ** 2


def ff_rows(items, index, na, nb, uva, uvb, ratio=True, tri=False, sigma_ang=np.radians(1.0), w_ratio=2.0,
            w_tri=2.0, ref=0.03, max_sigma=0.3, max_epi=np.radians(1.5), min_beta=np.radians(5), max_pred=0.5):
    """Rows from fisheye-view matches. index: view name -> item index. sigma_ang: ray direction noise incl. mount
    error; each row's weight is w * (ref / sigma_log)^2 capped at w. max_pred: drop rows whose implied log
    correction of the raw prediction exceeds this (mismatches, occlusions). Returns (rows, counts)."""
    rows, cnt = [], {"same": 0, "ratio": 0, "tri": 0}
    pairs = {(a, b) for a, b in zip(na, nb) if a in index and b in index and a != b}
    for a, b in sorted(pairs):
        s = (na == a) & (nb == b)
        i, j = index[a], index[b]
        A, B = items[i], items[j]
        da, oka = _lookup(A, uva[s])
        db, okb = _lookup(B, uvb[s])
        ok = oka & okb
        if not ok.any():
            continue
        ua, ub, da, db = uva[s][ok], uvb[s][ok], da[ok], db[ok]
        ri, ni = view_rays(A.cam, ua)
        rj, nj = view_rays(B.cam, ub)
        xi, yi = _xy(A.cam, ua[:, 0], ua[:, 1])
        xj, yj = _xy(B.cam, ub[:, 0], ub[:, 1])
        li, lj = np.log(da * ni), np.log(db * nj)  # log predicted range
        if A.group == B.group:  # shared centre: equal ranges along (nearly) the same ray
            keep = np.einsum("ij,ij->i", ri, rj) > np.cos(max_epi)
            t = lj - li
            keep &= np.abs(t) < max_pred
            if keep.any():
                rows.append((i, xi[keep], yi[keep], j, xj[keep], yj[keep], t[keep], np.full(keep.sum(), w_ratio)))
                cnt["same"] += int(keep.sum())
            continue
        b = B.cam.base_from_optical[:3, 3] - A.cam.base_from_optical[:3, 3]
        bl = np.linalg.norm(b)
        bh = b / bl
        bi = np.arccos(np.clip(ri @ bh, -1, 1))  # angle at centre i between ray and baseline
        bj = np.arccos(np.clip(-rj @ bh, -1, 1))
        nrm = np.cross(bh, ri)
        epi = np.arcsin(np.clip(np.abs(np.einsum("ij,ij->i", rj, nrm)) / np.maximum(np.linalg.norm(nrm, axis=1), 1e-9),
                                0, 1))
        gam = np.pi - bi - bj  # parallax
        keep = (epi < max_epi) & (bi > min_beta) & (bj > min_beta) & (bi < np.pi - min_beta) & (bj < np.pi - min_beta) \
            & (gam > -max_epi)
        if ratio:
            L = np.log(np.sin(bj)) - np.log(np.sin(bi))  # log(range_i / range_j)
            sig = sigma_ang * np.hypot(1 / np.tan(bi), 1 / np.tan(bj))
            t = L - li + lj
            k = keep & (np.abs(t) < max_pred) & (sig < max_sigma)
            if k.any():
                rows.append((i, xi[k], yi[k], j, xj[k], yj[k], t[k], w_ratio * _w(sig[k], ref)))
                cnt["ratio"] += int(k.sum())
        if tri:
            g = np.maximum(gam, 1e-6)
            cg = 1 / np.tan(g)
            for (m_, x_, y_, l_, bo, sig) in (
                    (i, xi, yi, li, bj, sigma_ang * np.hypot(1 / np.tan(bj) + cg, cg)),
                    (j, xj, yj, lj, bi, sigma_ang * np.hypot(1 / np.tan(bi) + cg, cg))):
                t = np.log(bl * np.sin(bo) / np.sin(g)) - l_
                k = keep & (gam > np.radians(1)) & (np.abs(t) < max_pred) & (sig < max_sigma)
                if k.any():
                    rows.append((m_, x_[k], y_[k], t[k], w_tri * _w(sig[k], ref)))
                    cnt["tri"] += int(k.sum())
    return rows, cnt


def oak_corr(items, index, oak, depth, na, nb, uva, uvb, rel_edge=0.15, max_z=8.0):
    """Fisheye-view <-> OAK matches with a usable OAK depth at the OAK pixel: 3x3 median, no depth edge
    (range < rel_edge * z). Returns dict: X (N,3) OAK optical points, i (N,) item index, uv (N,2) view pixel,
    c (N,3) view centre, r (N,3) unit view ray in base, n (N,) z=1 ray norm."""
    out = {k: [] for k in ("X", "i", "uv")}
    h, w = depth.shape
    for flip in (False, True):
        a, b, ua, ub = (nb, na, uvb, uva) if flip else (na, nb, uva, uvb)
        s = (b == oak.name) & np.isin(a, list(index))
        if not s.any():
            continue
        uo = np.round(ub[s]).astype(int)
        uo[:, 0], uo[:, 1] = np.clip(uo[:, 0], 1, w - 2), np.clip(uo[:, 1], 1, h - 2)
        patch = np.stack([depth[uo[:, 1] + dv, uo[:, 0] + du] for dv in (-1, 0, 1) for du in (-1, 0, 1)], 1)
        z = np.median(patch, 1)
        ok = (patch.min(1) > 0.3) & (z < max_z) & ((patch.max(1) - patch.min(1)) < rel_edge * z)
        X = oak.rays(ub[s][ok]) * z[ok, None]
        out["X"].append(X)
        out["i"].append(np.array([index[x] for x in a[s][ok]], int))
        out["uv"].append(ua[s][ok])
    if not out["X"]:
        return None
    c = {k: np.concatenate(v) for k, v in out.items()}
    if not len(c["i"]):
        return None
    c["c"] = np.zeros((len(c["i"]), 3))
    c["r"] = np.zeros((len(c["i"]), 3))
    c["n"] = np.zeros(len(c["i"]))
    for i in np.unique(c["i"]):
        s = c["i"] == i
        c["r"][s], c["n"][s] = view_rays(items[i].cam, c["uv"][s])
        c["c"][s] = items[i].cam.base_from_optical[:3, 3]
    return c


def _ang(T, oc):
    q = oc["X"] @ T[:3, :3].T + T[:3, 3] - oc["c"]
    lam = np.einsum("ij,ij->i", q, oc["r"])
    return np.arctan2(np.linalg.norm(q - lam[:, None] * oc["r"], axis=1), lam), lam


def _pnp_gn(oc, a0, t0, R, dt, rot_only, sig_rot, sig_t, scales_deg, iters):
    """Cauchy-robust Gauss-Newton on the angular residual from (R, dt), annealing the scale."""
    npar = 3 if rot_only else 6
    for sc in scales_deg:
        s2 = np.radians(sc) ** 2
        for _ in range(iters):
            a = a0 @ R.T
            q = a + t0 + dt - oc["c"]
            dist = np.linalg.norm(q, axis=1)
            Pi = np.eye(3)[None] - oc["r"][:, :, None] * oc["r"][:, None, :]
            e = np.einsum("nij,nj->ni", Pi, q) / dist[:, None]
            dEdq = Pi / dist[:, None, None]
            ax = np.zeros((len(a), 3, 3))  # -[a]_x : d(exp(w) a)/dw
            ax[:, 0, 1], ax[:, 0, 2], ax[:, 1, 2] = a[:, 2], -a[:, 1], a[:, 0]
            ax[:, 1, 0], ax[:, 2, 0], ax[:, 2, 1] = -a[:, 2], a[:, 1], -a[:, 0]
            J = np.einsum("nij,njk->nik", dEdq, ax)
            if not rot_only:
                J = np.concatenate([J, dEdq], 2)
            wt = 1 / (1 + (e**2).sum(1) / s2)  # Cauchy
            H = np.einsum("n,nij,nik->jk", wt, J, J) / s2
            g = np.einsum("n,nij,ni->j", wt, J, e) / s2
            rv = Rotation.from_matrix(R).as_rotvec()
            H[:3, :3] += np.eye(3) / sig_rot**2
            g[:3] += rv / sig_rot**2
            if not rot_only:
                H[3:, 3:] += np.eye(3) / sig_t**2
                g[3:] += dt / sig_t**2
            x = -np.linalg.solve(H + 1e-9 * np.eye(npar), g)
            R = Rotation.from_rotvec(x[:3]).as_matrix() @ R
            if not rot_only:
                dt = dt + x[3:]
            if np.linalg.norm(x) < 1e-7:
                break
    return R, dt


def oak_pnp(oc, T0, rot_only=False, sig_rot=np.radians(3.0), sig_t=0.02, scales_deg=(4.0, 2.0, 1.0), iters=8,
            inlier_deg=1.5, min_inliers=12, min_frac=0.25, starts=24, start_deg=5.0,
            rng=np.random.default_rng(0)):
    """Generalized PnP: OAK points oc["X"] (optical, metric) seen along unit rays oc["r"] from centres oc["c"]
    (base). Multi-start consensus: rotation-only robust GN from TF and from `starts` random rotations within
    start_deg of it (repetitive texture gives structured outliers that can capture a single start); the start
    with the most inliers (< inlier_deg) is refined with the prior around T0 (base_from_optical): rotation about
    the OAK centre (sig_rot) + translation (sig_t) unless rot_only. Returns (T, inlier mask); T is None when
    the consensus is too small (< min_inliers or < min_frac of the correspondences)."""
    R0, t0 = T0[:3, :3], T0[:3, 3]
    a0 = oc["X"] @ R0.T
    best = None
    for k in range(starts + 1):
        Rs = np.eye(3) if k == 0 else Rotation.from_rotvec(
            rng.normal(size=3) / np.sqrt(3) * np.radians(start_deg) * rng.uniform(0.2, 1.0)).as_matrix()
        R, _ = _pnp_gn(oc, a0, t0, Rs, np.zeros(3), True, np.radians(10.0), sig_t, (2.0, 1.0), iters)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R @ R0, t0
        n = int((_ang(T, oc)[0] < np.radians(inlier_deg)).sum())
        if best is None or n > best[0]:
            best = (n, R)
    R, dt = _pnp_gn(oc, a0, t0, best[1], np.zeros(3), rot_only, sig_rot, sig_t, scales_deg[-2:], iters)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R @ R0, t0 + dt
    ang, lam = _ang(T, oc)
    inl = (ang < np.radians(inlier_deg)) & (lam > 0.2)
    ok = inl.sum() >= max(min_inliers, min_frac * len(inl))
    return (T if ok else None), inl


def oak_rows(items, oc, T, w=4.0, max_deg=2.0, max_pred=0.7, noise_per_m=0.01, ref=0.03):
    """Anchor rows: the OAK point (placed by pose T) projected onto the view's ray -> view z-depth target.
    Weight w * (ref / sigma)^2 capped at w, sigma = noise_per_m * OAK depth (stereo: relative error grows with z)."""
    ang, lam = _ang(T, oc)
    z = lam / oc["n"]
    rows, n = [], 0
    for i in np.unique(oc["i"]):
        s = (oc["i"] == i) & (ang < np.radians(max_deg)) & (lam > 0.2)
        if not s.any():
            continue
        d, ok = _lookup(items[i], oc["uv"][s])
        t = np.log(np.maximum(z[s], 1e-3)) - np.log(np.maximum(d, 1e-3))
        ok &= np.abs(t) < max_pred
        if ok.any():
            x, y = _xy(items[i].cam, oc["uv"][s][ok, 0], oc["uv"][s][ok, 1])
            zo = oc["X"][s][ok, 2]
            rows.append((i, x, y, t[ok], w * _w(noise_per_m * zo, ref)))
            n += int(ok.sum())
    return rows, n
