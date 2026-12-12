import numpy as np

from mcf.camera import Fisheye, make_views, se3, upright_frame
from mcf.stereo import fine_field, lr_check, merge_estimates, rect_pair, view_depth

K4 = np.array([0.031329, -0.027551, 0.0027694, 0.0])


def fisheye(name, fwd, t):
    T = se3(upright_frame(fwd) @ np.diag([-1, -1, 1]), t)  # upside-down mounts, as on the chair
    return Fisheye(name, 1280, 800, 484.667, 484.667, 639.83, 399.83, K4, T)


def rig():
    a = fisheye("a", [1, 0.1, -0.15], [0.2, 0.3, 0.5])
    b = fisheye("b", [1, -0.1, -0.15], [0.05, -0.25, 0.48])
    return a, b


def rect_px(rp, centre, P):
    q = (P - centre) @ rp.R
    return np.stack([rp.f * q[:, 0] / q[:, 2] + rp.cx, rp.f * q[:, 1] / q[:, 2] + rp.cy], 1), q[:, 2]


def test_rectified_rows_and_disparity():
    a, b = rig()
    for v in make_views(a, yaws=(-40.0, 0.0, 20.0), size=(640, 400)):
        rp = rect_pair(a, b, v, 300.0)
        assert rp is not None
        rng = np.random.default_rng(0)
        P = a.base_from_optical[:3, 3] + (np.c_[rng.uniform(-0.8, 0.8, (50, 2)), np.ones(50)] * rng.uniform(1, 6, (50, 1))) @ v.base_from_optical[:3, :3].T
        ua, za = rect_px(rp, a.base_from_optical[:3, 3], P)
        ub, _ = rect_px(rp, b.base_from_optical[:3, 3], P)
        np.testing.assert_allclose(ua[:, 1], ub[:, 1], atol=1e-6)  # same row
        d = (ua[:, 0] - ub[:, 0]) if rp.a_left else (ub[:, 0] - ua[:, 0])
        np.testing.assert_allclose(d, rp.f * rp.B / za, rtol=1e-6)  # left minus right = f B / Z
        # upright: the rectified image's y points like the view's y
        assert rp.R[:, 1] @ v.base_from_optical[:3, 1] > 0


def test_view_depth_of_a_plane():
    a, b = rig()
    v = make_views(a, yaws=(0.0,), size=(640, 400))[0]
    rp = rect_pair(a, b, v, 300.0)
    # wall 4 m ahead of A (base x = const): disparity of every rectified A pixel
    n, c = np.array([1.0, 0, 0]), a.base_from_optical[0, 3] + 4.0
    vv, uu = np.mgrid[0:rp.h, 0:rp.w]
    ray = np.stack([(uu - rp.cx) / rp.f, (vv - rp.cy) / rp.f, np.ones_like(uu, float)], -1) @ rp.R.T
    s = (c - a.base_from_optical[0, 3]) / (ray @ n)
    Z = s  # rect rays have z = 1, so the ray scale is the rect z-depth
    d = np.where(s > 0, rp.f * rp.B / s, 0)
    z, sig = view_depth(rp, v, d, d > 0)
    vy, vx = np.mgrid[0:400, 0:640]
    ray_v = np.stack([(vx - v.K[0, 2]) / v.K[0, 0], (vy - v.K[1, 2]) / v.K[1, 1], np.ones_like(vx, float)], -1)
    zt = (c - a.base_from_optical[0, 3]) / (ray_v @ v.base_from_optical[:3, :3].T @ n)
    m = z > 0
    assert m.mean() > 0.75 and Z.max() > 0  # corners past max_tan off the rectified axis are cut
    assert np.median(np.abs(z[m] / zt[m] - 1)) < 0.01  # nearest-pixel sampling of a slanted plane
    assert np.all(sig[m] > 0)


def test_lr_check_and_merge():
    dl = np.full((20, 40), 5.0)
    dr = np.full((20, 40), 5.0)
    dr[:, 10:15] = 9.0  # occlusion-like disagreement seen from the left at u = 15..19
    ok = lr_check(dl, dr, True)
    assert not ok[:, :5].any()  # match falls off the right image
    assert not ok[:, 15:20].any() and ok[:, 25:].all()
    okr = lr_check(dr, dl, False)
    assert okr[:, 20:30].all() and not okr[:, 36:].any()
    z1 = np.array([[2.0, 2.0, 0.0, 3.0]])
    z2 = np.array([[2.02, 3.0, 4.0, 0.0]])
    s = np.full((1, 4), 0.01)
    z, sg, n, idx = merge_estimates([z1, z2], [s, s * 2])
    np.testing.assert_allclose(z, [[2.0, 0.0, 4.0, 3.0]])
    assert n.tolist() == [[2, 0, 1, 1]] and idx.tolist() == [[0, -1, 1, 0]]


def test_fine_field_fills_near_data_and_fades():
    r = np.zeros((60, 200), np.float32)
    w = np.zeros_like(r)
    r[:, :80], w[:, :80] = 0.1, 1.0
    f = fine_field(r, w, 6.0, 0.05)
    assert abs(f[30, 40] - 0.1 / 1.05) < 1e-3  # inside the data: the residual (slightly shrunk)
    assert 0 < f[30, 85] < f[30, 40] and abs(f[30, 150]) < 1e-6  # fades out away from it


def test_pair_scales_pulls_short_baseline_to_long_ones():
    from mcf.stereo import pair_scales
    # pairs 0, 1 long (0.6 m), pair 2 short (0.13 m) reads 5% too deep: r(2, 0) = s_2 - s_0 = log(z_0 / z_2) = -0.05
    rows = {(2, 0): np.full(1000, -0.05), (2, 1): np.full(1000, -0.05), (0, 1): np.zeros(1000)}
    s = pair_scales(rows, np.array([0.6, 0.6, 0.13]))
    assert abs(s[2] + 0.05) < 0.005 and abs(s[0]) < 0.003 and abs(s[1]) < 0.003


def test_consistency_reads_scale_between_views():
    from mcf.camera import Pinhole, se3
    from mcf.stereo import consistency
    K = np.array([[300.0, 0, 159.5], [0, 300, 99.5], [0, 0, 1]])
    a = Pinhole("a", 320, 200, K, se3(np.eye(3), [0, 0, 0]))
    b = Pinhole("b", 320, 200, K, se3(np.eye(3), [0.2, 0, 0]))
    Z = np.full((2, 200, 320), 3.0, np.float32)  # fronto-parallel wall 3 m ahead of both
    Z[1] *= 1.05  # view b's pair reads 5% deep
    PR = np.zeros((2, 200, 320), np.uint8)
    PR[1] = 1
    rows = consistency(Z, PR, [a, b])
    np.testing.assert_allclose(np.median(rows[(0, 1)]), np.log(1.05), atol=1e-3)  # s_0 - s_1
    np.testing.assert_allclose(np.median(rows[(1, 0)]), -np.log(1.05), atol=1e-3)
