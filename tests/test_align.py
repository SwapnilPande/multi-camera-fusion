import numpy as np

from mcf.align import Item, apply_scales, fit_floor, solve_scales, _xy
from mcf.camera import Fisheye, Pinhole, se3, upright_frame
from mcf.views import rig_views

K4 = np.array([0.031329, -0.027551, 0.0027694, 0.0])
ROOM = np.array([[-3.0, -2.5, 0.0], [4.0, 3.0, 2.5]])  # box: floor z=0


def raycast(cam):
    """z-depth of the room box seen by a pinhole camera."""
    v, u = np.mgrid[0:cam.height, 0:cam.width]
    r = cam.rays(np.stack([u.ravel(), v.ravel()], 1)) @ cam.base_from_optical[:3, :3].T
    o = cam.base_from_optical[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.stack([(ROOM[k][a] - o[a]) / r[:, a] for k in (0, 1) for a in range(3)], 1)
    t[t <= 0] = np.inf
    return t.min(1).reshape(cam.height, cam.width)  # rays have z=1 in camera, so t == z-depth


def fisheye(name, fwd, pos):
    R = upright_frame(fwd) @ np.diag([-1.0, -1.0, 1.0])  # upside down, like the chair
    return Fisheye(name, 1280, 800, 484.667, 484.667, 639.83, 399.83, K4, se3(R, pos))


def test_recovers_view_scales():
    fe = {"fl": fisheye("fl", [1, 0.3, -0.2], [0.2, 0.3, 0.5]), "fr": fisheye("fr", [1, -0.3, -0.2], [0.0, -0.25, 0.47])}
    views = rig_views(fe, size=(160, 120))
    rng = np.random.default_rng(1)
    items, truth = [], []
    for name, vs in views.items():
        for v in vs:
            z = raycast(v)
            a, b, c = rng.normal(0, 0.15), rng.normal(0, 0.05), rng.normal(0, 0.05)
            x, y = _xy(v, *np.meshgrid(np.arange(v.width), np.arange(v.height)))
            items.append(Item(v, z * np.exp(a + b * x + c * y), v.valid & np.isfinite(z), name))
            truth.append(z)
    oak = Pinhole("oak", 160, 100, np.array([[90, 0, 79.5], [0, 90, 49.5], [0, 0, 1.0]]),
                  se3(upright_frame([1, 0, -0.35]), [0.1, 0.0, 0.9]))
    zo = raycast(oak)
    pts = np.concatenate([(v.rays(np.stack(np.nonzero(np.ones((v.height, v.width)))[::-1], 1)) * t.reshape(-1)[:, None])
                          @ v.base_from_optical[:3, :3].T + v.base_from_optical[:3, 3] for v, t in [(oak, zo)]])
    floor = fit_floor(pts)
    assert floor is not None and abs(floor[1]) < 5e-3
    p = solve_scales(items, [(oak, zo)], floor=floor)
    fixed = apply_scales(items, p)
    before = np.mean([np.nanmedian(np.abs(np.log(it.depth[it.valid] / t[it.valid]))) for it, t in zip(items, truth)])
    after = np.mean([np.nanmedian(np.abs(np.log(f[it.valid] / t[it.valid]))) for it, f, t in zip(items, fixed, truth)])
    print(f"median |log err| before {before:.3f} after {after:.3f}")
    assert after < 0.25 * before
