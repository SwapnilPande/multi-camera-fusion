"""Approach A core: per-view smooth scale corrections so mono depths agree with each other, OAK depth and the floor.

Each view v gets log s_v(x, y) = a + b x + c y (x, y in [-1, 1] across the image). Residuals, all in log depth:
  anchor   view pixel vs an OAK point that projects there
  overlap  view i's 3D point vs view j's depth where it projects (different fisheyes or adjacent views)
  floor    pixels near the floor plane vs the ray/floor intersection
  prior    a, b, c toward 0 (or the previous frame's solution)
Solved by iteratively reweighted (Huber) linear least squares, re-linearising the overlap terms.
"""

from dataclasses import dataclass

import numpy as np

NP = 3  # params per view


@dataclass
class Item:
    cam: object  # Pinhole/View with base_from_optical
    depth: np.ndarray  # predicted z-depth (m)
    valid: np.ndarray  # bool
    group: str = ""  # fisheye name (views of the same fisheye share a centre)


def _sample(item, n):
    h, w = item.depth.shape
    step = max(1, int(np.sqrt(h * w / n)))
    v, u = np.mgrid[step // 2:h:step, step // 2:w:step]
    u, v = u.ravel(), v.ravel()
    ok = item.valid[v, u] & (item.depth[v, u] > 0.05) & np.isfinite(item.depth[v, u])
    return u[ok], v[ok]


def _xy(cam, u, v):
    return 2 * u / (cam.width - 1) - 1, 2 * v / (cam.height - 1) - 1


def _logs(p, i, x, y):
    return p[i, 0] + p[i, 1] * x + p[i, 2] * y


def _points(item, u, v, scale):
    d = item.depth[v, u] * scale
    p = item.cam.rays(np.stack([u, v], 1)) * d[:, None]
    T = item.cam.base_from_optical
    return p @ T[:3, :3].T + T[:3, 3]


def _project(cam, P):
    T = np.linalg.inv(cam.base_from_optical)
    q = P @ T[:3, :3].T + T[:3, 3]
    uv, ok = cam.project(q)
    return uv, q[:, 2], ok


def _bilinear(img, uv):
    """Nearest lookup (bilinear smears depth edges)."""
    u = np.clip(np.round(uv[:, 0]).astype(int), 0, img.shape[1] - 1)
    v = np.clip(np.round(uv[:, 1]).astype(int), 0, img.shape[0] - 1)
    return img[v, u], u, v


def fit_floor(points, max_height=0.25, iters=300, tol=0.02, rng=np.random.default_rng(0)):
    """RANSAC plane among low points with a near-vertical normal -> (n, d) with n.p + d = 0, n up; or None."""
    P = points[points[:, 2] < max_height]
    if len(P) < 200:
        return None
    best, best_n = None, 0
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        if n[2] < 0:
            n = -n
        if n[2] < 0.95:
            continue
        d = -n @ a
        k = int((np.abs(P @ n + d) < tol).sum())
        if k > best_n:
            best, best_n = (n, d), k
    if best is None or best_n < 100:
        return None
    n, d = best
    inl = P[np.abs(P @ n + d) < tol]  # refit
    c = inl.mean(0)
    n = np.linalg.svd(inl - c)[2][2]
    n = n if n[2] > 0 else -n
    return n, -n @ c


def solve_scales(items, anchors, floor=None, prior=None, iters=6, n_samples=1500,
                 w_anchor=1.0, w_overlap=0.5, w_floor=0.3, w_prior=(0.05, 0.5, 0.5), huber=0.05, extra=()):
    """items: [Item] predicted views; anchors: [(cam, z-depth m)] OAK sensor depth (trusted, scale fixed).
    extra: fixed rows from outside (sparse matches, mcf/match_align.py): (i, x, y, t, w) for log s_i(x, y) = t,
    or (i, xi, yi, j, xj, yj, t, w) for log s_i(xi, yi) - log s_j(xj, yj) = t; w per row.
    Returns params (V, 3)."""
    V = len(items)
    p = np.zeros((V, NP)) if prior is None else prior.copy()
    p0 = p.copy()
    samples = [_sample(it, n_samples) for it in items]

    # anchor correspondences are fixed (OAK points don't move): OAK point -> view pixel, observed z
    anc = []
    for cam, z in anchors:
        h, w = z.shape
        vv, uu = np.mgrid[0:h:4, 0:w:4]
        uu, vv = uu.ravel(), vv.ravel()
        ok = (z[vv, uu] > 0.1) & (z[vv, uu] < 6.0)
        uu, vv = uu[ok], vv[ok]
        P = cam.rays(np.stack([uu, vv], 1)) * z[vv, uu][:, None]
        P = P @ cam.base_from_optical[:3, :3].T + cam.base_from_optical[:3, 3]
        for i, it in enumerate(items):
            uv, zi, inside = _project(it.cam, P)
            if inside.sum() < 30:
                continue
            uv, zi = uv[inside], zi[inside]
            d, u, v = _bilinear(it.depth, uv)
            good = it.valid[v, u] & (d > 0.05)
            if good.sum() < 30:
                continue
            x, y = _xy(it.cam, u[good], v[good])
            anc.append((i, x, y, np.log(zi[good]) - np.log(d[good])))

    for _ in range(iters):
        rows_i, rows_x, rows_y, rows_t, rows_w = [], [], [], [], []
        J_extra = []  # overlap rows involve two views: (i, xi, yi, j, xj, yj, target)

        for i, x, y, t in anc:
            rows_i.append(i); rows_x.append(x); rows_y.append(y); rows_t.append(t)
            rows_w.append(np.full(len(t), w_anchor))

        # overlap: view i's points (current scale) seen by view j; residual log z_ij - (log s_j + log d_j)
        for i, it in enumerate(items):
            u, v = samples[i]
            xi, yi = _xy(it.cam, u, v)
            P = _points(it, u, v, np.exp(_logs(p, i, xi, yi)))
            for j, jt in enumerate(items):
                if j == i or (jt.group == it.group and jt.group):
                    continue
                uv, zj, inside = _project(jt.cam, P)
                if inside.sum() < 30:
                    continue
                d, uj, vj = _bilinear(jt.depth, uv[inside])
                good = jt.valid[vj, uj] & (d > 0.05)
                if good.sum() < 30:
                    continue
                xj, yj = _xy(jt.cam, uj[good], vj[good])
                sel = np.nonzero(inside)[0][good]
                # d log z_ij / d log s_i ~= 1 (small baseline): linearise around current p
                t = np.log(zj[sel]) - np.log(d[good])
                J_extra.append((i, xi[sel], yi[sel], j, xj, yj, t, _logs(p, i, xi[sel], yi[sel])))

        # floor: points near the plane -> target depth from the ray/plane intersection
        if floor is not None:
            n, dpl = floor
            for i, it in enumerate(items):
                u, v = samples[i]
                x, y = _xy(it.cam, u, v)
                P = _points(it, u, v, np.exp(_logs(p, i, x, y)))
                near = np.abs(P @ n + dpl) < 0.08
                if near.sum() < 30:
                    continue
                T = it.cam.base_from_optical
                r = it.cam.rays(np.stack([u[near], v[near]], 1)) @ T[:3, :3].T  # z=1 rays in base
                denom = r @ n
                tz = -(T[:3, 3] @ n + dpl) / np.where(np.abs(denom) > 1e-6, denom, np.nan)
                ok = np.isfinite(tz) & (tz > 0.1) & (tz < 6)
                if ok.sum() < 30:
                    continue
                dd = it.depth[v[near][ok], u[near][ok]]
                rows_i.append(i); rows_x.append(x[near][ok]); rows_y.append(y[near][ok])
                rows_t.append(np.log(tz[ok]) - np.log(dd)); rows_w.append(np.full(ok.sum(), w_floor))

        # assemble normal equations
        H = np.zeros((V * NP, V * NP))
        g = np.zeros(V * NP)

        def add(cols, coefs, t, w):
            # residual r = coefs . p[cols] - t ; robust weights from current residual
            pv = sum(c * p.ravel()[k] for k, c in zip(cols, coefs))
            r = pv - t
            ww = w * np.minimum(1.0, huber / np.maximum(np.abs(r), 1e-9))
            for a_, ca in zip(cols, coefs):
                g[a_] += np.sum(ww * ca * t)
                for b_, cb in zip(cols, coefs):
                    H[a_, b_] += np.sum(ww * ca * cb)

        for i, x, y, t, w in zip(rows_i, rows_x, rows_y, rows_t, rows_w):
            one = np.ones_like(x)
            add([i * NP, i * NP + 1, i * NP + 2], [one, x, y], t, w)
        for i, xi, yi, j, xj, yj, t, li in J_extra:
            one = np.ones_like(xi)
            # linearised: log s_i - log s_j = li - t, with t = log z_ij(current) - log d_j
            add([i * NP, i * NP + 1, i * NP + 2, j * NP, j * NP + 1, j * NP + 2],
                [one, xi, yi, -one, -xj, -yj], li - t, np.full(len(t), w_overlap))
        for r in extra:
            i, xi, yi = r[:3]
            one = np.ones_like(xi)
            if len(r) == 5:
                add([i * NP, i * NP + 1, i * NP + 2], [one, xi, yi], r[3], r[4])
            else:
                j, xj, yj, t, w = r[3:]
                add([i * NP, i * NP + 1, i * NP + 2, j * NP, j * NP + 1, j * NP + 2],
                    [one, xi, yi, -one, -xj, -yj], t, w)
        for i in range(V):
            for k in range(NP):
                H[i * NP + k, i * NP + k] += w_prior[k] * 1e3 / V
                g[i * NP + k] += w_prior[k] * 1e3 / V * p0[i, k]
        p = np.linalg.solve(H + 1e-9 * np.eye(V * NP), g).reshape(V, NP)
    return p


def apply_scales(items, p):
    out = []
    for i, it in enumerate(items):
        h, w = it.depth.shape
        v, u = np.mgrid[0:h, 0:w]
        x, y = _xy(it.cam, u, v)
        out.append(it.depth * np.exp(p[i, 0] + p[i, 1] * x + p[i, 2] * y))
    return out
