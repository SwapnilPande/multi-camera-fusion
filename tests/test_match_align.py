import numpy as np
from scipy.spatial.transform import Rotation

from mcf.align import Item
from mcf.camera import Pinhole, se3, upright_frame
from mcf.match_align import ff_rows, oak_corr, oak_pnp, oak_rows

K = np.array([[300, 0, 319.5], [0, 300, 199.5], [0, 0, 1.0]])
rng = np.random.default_rng(0)


def cam(name, fwd, c):
    return Pinhole(name, 640, 400, K, se3(upright_frame(fwd), c))


def scene(n=300):
    """Points 1.5-4 m in front of the rig (+x)."""
    return np.c_[rng.uniform(1.5, 4, n), rng.uniform(-1.5, 1.5, n), rng.uniform(-0.3, 1.2, n)]


def observe(c, P):
    T = np.linalg.inv(c.base_from_optical)
    q = P @ T[:3, :3].T + T[:3, 3]
    uv, ok = c.project(q)
    return uv, q[:, 2], ok


def item_with_scale(c, P, uv, z, s):
    """Predicted depth image = truth * s at the observed pixels (nearest-pixel lookup)."""
    d = np.zeros((c.height, c.width), np.float32)
    u, v = np.round(uv).astype(int).T
    d[v, u] = z * s
    return Item(c, d, d > 0, c.name.split("/")[0])


def test_ff_rows_ratio_and_triangulation():
    P = scene()
    a, b = cam("fa/0", [1, 0.2, 0], [0.4, 0.25, 0.8]), cam("fb/0", [1, -0.2, 0], [0.4, -0.25, 0.8])
    c = cam("fa/1", [1, 0.5, 0], [0.4, 0.25, 0.8])  # same centre as a
    uva, za, oka = observe(a, P)
    uvb, zb, okb = observe(b, P)
    uvc, zc, okc = observe(c, P)
    ok = oka & okb & okc
    # pixels rounded to the grid so the depth lookup is exact
    P = P[ok]
    uva, za, _ = observe(a, P); uvb, zb, _ = observe(b, P); uvc, zc, _ = observe(c, P)
    items = [item_with_scale(a, P, uva, za, 1.2), item_with_scale(b, P, uvb, zb, 0.9),
             item_with_scale(c, P, uvc, zc, 1.0)]
    index = {"fa/0": 0, "fb/0": 1, "fa/1": 2}
    n = len(P)
    na = np.array(["fa/0"] * n + ["fa/0"] * n)
    nb = np.array(["fb/0"] * n + ["fa/1"] * n)
    rows, cnt = ff_rows(items, index, na, nb, np.r_[uva, uva], np.r_[uvb, uvc], tri=True)
    assert cnt["ratio"] > 0.8 * n and cnt["tri"] > 0.5 * n and cnt["same"] > 0.8 * n
    for r in rows:
        if len(r) == 8:
            i, j, t = r[0], r[3], r[6]
            want = np.log(1 / [1.2, 0.9, 1.0][i]) - np.log(1 / [1.2, 0.9, 1.0][j])
            # pixel rounding of the lookup only: well under 1 %
            assert np.median(np.abs(t - want)) < 0.01, (i, j, np.median(t), want)
        else:
            i, t = r[0], r[3]
            assert np.median(np.abs(t - np.log(1 / [1.2, 0.9][i]))) < 0.02


def test_oak_pnp_recovers_wobble_and_anchors():
    P = scene(600)
    oak = cam("scene_camera", [1, 0, -0.2], [0.3, 0.0, 1.0])
    fes = [cam(f"f{k}/0", [1, y, -0.1], [0.4, y * 0.5, 0.7]) for k, y in enumerate((-0.6, 0.0, 0.6))]
    uvo, zo, oko = observe(oak, P)
    depth = np.zeros((400, 640), np.float32)
    u, v = np.round(uvo[oko]).astype(int).T
    depth[v, u] = zo[oko]
    depth = np.maximum.reduce([np.roll(np.roll(depth, dy, 0), dx, 1) for dy in (-2, -1, 0, 1, 2) for dx in (-2, -1, 0, 1, 2)])
    # matches: OAK pixel -> fisheye-view pixel of the 3D point at the OAK's (dilated) depth
    X = oak.rays(uvo) * depth[np.round(uvo[:, 1]).astype(int).clip(0, 399), np.round(uvo[:, 0]).astype(int).clip(0, 639)][:, None]
    Pb = X @ oak.base_from_optical[:3, :3].T + oak.base_from_optical[:3, 3]
    items, na, nb, uva, uvb = [], [], [], [], []
    for k, f in enumerate(fes):
        uv, z, ok = observe(f, Pb)
        ok &= oko & (X[:, 2] > 0.3)
        items.append(item_with_scale(f, Pb[ok], uv[ok], z[ok], 1.3))
        uv_noisy = uv[ok] + rng.normal(0, 0.3, (ok.sum(), 2))
        bad = rng.random(ok.sum()) < 0.1  # 10 % gross mismatches
        uv_noisy[bad] = rng.uniform([0, 0], [639, 399], (bad.sum(), 2))
        na += ["scene_camera"] * ok.sum(); nb += [f.name] * ok.sum()
        uva.append(uvo[ok]); uvb.append(uv_noisy)
    index = {f.name: k for k, f in enumerate(fes)}
    na, nb, uva, uvb = np.array(na), np.array(nb), np.concatenate(uva), np.concatenate(uvb)
    wob = Rotation.from_euler("xyz", [1.5, -2.0, 2.5], degrees=True).as_matrix()
    c0 = oak.base_from_optical[:3, 3]
    T_bad = se3(wob @ oak.base_from_optical[:3, :3], c0 + [0.01, -0.015, 0.01])
    bad_oak = Pinhole("scene_camera", 640, 400, K, T_bad)
    oc = oak_corr(items, index, bad_oak, depth, na, nb, uva, uvb)
    assert oc is not None and len(oc["i"]) > 100
    for rot_only, tol in ((True, 0.6), (False, 0.2)):  # rot-only also absorbs the 1.8 cm shift
        T, inl = oak_pnp(oc, T_bad, rot_only=rot_only)
        err = np.degrees(np.linalg.norm(Rotation.from_matrix(T[:3, :3] @ oak.base_from_optical[:3, :3].T).as_rotvec()))
        print(f"rot_only={rot_only}: rot err {err:.2f} deg (from 3.5), {inl.mean():.0%} inliers")
        assert err < tol
    rows, n = oak_rows(items, oc, T)
    assert n > 100
    for i, x, y, t, w in rows:  # predicted depth is 1.3x truth -> log-scale correction -log 1.3
        assert abs(np.median(t) + np.log(1.3)) < 0.02
