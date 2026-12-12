import numpy as np

from mcf.camera import Fisheye, Pinhole, make_views, se3, transform, upright_frame
from mcf.metrics import depth_errors, render_depth

K4 = np.array([0.031329, -0.027551, 0.0027694, 0.0])


def fisheye(T=np.eye(4)):
    return Fisheye("f", 1280, 800, 484.667, 484.667, 639.83, 399.83, K4, T)


def test_fisheye_roundtrip():
    cam = fisheye()
    rng = np.random.default_rng(0)
    rays = rng.normal(size=(1000, 3))
    rays[:, 2] = np.abs(rays[:, 2]) - 0.3  # include some > 90 deg
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    uv, th = cam.project(rays)
    back = cam.unproject(uv)
    assert np.abs(back - rays).max() < 1e-6


def test_view_samples_consistent_pixels():
    T = se3(upright_frame([1, 0, -0.2]) @ np.diag([-1, -1, 1]), [0.1, 0.2, 0.5])  # upside-down mount
    cam = fisheye(T)
    v = make_views(cam)[1]
    uv = np.array([[100.0, 50.0], [320, 240], [600, 400]])
    p_base = transform(v.base_from_optical, v.rays(uv) * 2.0)
    fuv, _ = cam.project(transform(np.linalg.inv(T), p_base))
    np.testing.assert_allclose(fuv[:, 0], v.map_x[uv[:, 1].astype(int), uv[:, 0].astype(int)], atol=1e-3)
    np.testing.assert_allclose(fuv[:, 1], v.map_y[uv[:, 1].astype(int), uv[:, 0].astype(int)], atol=1e-3)


def test_render_pinhole_recovers_depth():
    K = np.array([[300, 0, 159.5], [0, 300, 119.5], [0, 0, 1.0]])
    cam = Pinhole("p", 320, 240, K, se3(upright_frame([1, 0, 0]), [0, 0, 1]))
    depth = np.full((240, 320), 3.0, np.float32)
    pts, _ = cam.backproject(depth)
    rendered = render_depth(transform(cam.base_from_optical, pts), cam)
    e = depth_errors(rendered, depth)
    assert e["coverage"] > 0.99 and e["abs_rel"] < 1e-5
