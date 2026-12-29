import numpy as np
import pytest

from mcf.align import _xy
from mcf.camera import Pinhole, se3, upright_frame
from mcf.views import rig_views
from tests.test_align import fisheye, raycast

torch = pytest.importorskip("torch")
from mcf.live import LiveSolver  # noqa: E402


def test_live_solver_recovers_view_scales():
    fe = {"fl": fisheye("fl", [1, 0.3, -0.2], [0.2, 0.3, 0.5]), "fr": fisheye("fr", [1, -0.3, -0.2], [0.0, -0.25, 0.47])}
    views = [v for vs in rig_views(fe, size=(160, 120)).values() for v in vs]
    truth = np.stack([raycast(v) for v in views]).astype(np.float32)
    valid = np.stack([v.valid for v in views]) & np.isfinite(truth)
    rng, x, y = np.random.default_rng(1), *_xy(views[0], *np.meshgrid(np.arange(160), np.arange(120)))
    wrong = np.stack([z * np.exp(rng.normal(0, 0.15) + rng.normal(0, 0.05) * x + rng.normal(0, 0.05) * y) for z in truth])
    oak = Pinhole("oak", 160, 100, np.array([[90, 0, 79.5], [0, 90, 49.5], [0, 0, 1.0]]),
                  se3(upright_frame([1, 0, -0.35]), [0.1, 0.0, 0.9]))
    k4 = lambda K: [K[0, 0], K[1, 1], K[0, 2], K[1, 2]]
    solver = LiveSolver(np.array([k4(v.K) for v in views]), np.stack([v.base_from_optical for v in views]), valid,
                        [0] * 5 + [1] * 5, np.array([k4(oak.K)]), oak.base_from_optical[None], ([0, 0, 1.0], 0.0), dev="cpu")
    depth = torch.from_numpy(np.where(valid, wrong, 0).astype(np.float32))
    p = solver.solve(depth, [torch.from_numpy(raycast(oak).astype(np.float32))])
    fixed = solver.apply(depth, p).numpy()
    err = lambda d: np.mean([np.median(np.abs(np.log(a[m] / t[m]))) for a, t, m in zip(d, truth, valid)])
    assert err(fixed) < 0.25 * err(wrong)
