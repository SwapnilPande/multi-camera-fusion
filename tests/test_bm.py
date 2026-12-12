import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_triangulate_exact():
    from run_bm import triangulate, unit_rays
    K = np.array([[300.0, 0, 320], [0, 300, 200], [0, 0, 1]])
    rng = np.random.default_rng(0)
    P = rng.uniform([-1, -1, 2], [1, 1, 5], (50, 3))  # world = camera a
    th = np.radians(20)
    Rb = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])  # world_from_b
    Cb = np.array([0.4, 0.0, 0.1])
    qa, qb = P, (P - Cb) @ Rb
    uva = (qa @ K.T)[:, :2] / qa[:, 2:]
    uvb = (qb @ K.T)[:, :2] / qb[:, 2:]
    za, zb, gap, ang = triangulate(np.zeros(3), np.eye(3), unit_rays(K, uva), Cb, Rb, unit_rays(K, uvb))
    assert np.allclose(za, qa[:, 2]) and np.allclose(zb, qb[:, 2]) and gap.max() < 1e-9 and (ang > 0).all()


def test_depth_splat_and_gate():
    from run_bm import Sparse
    sp = Sparse.__new__(Sparse)
    sp.f = np.array([0, 0, 0, 0])
    sp.c = np.array([1, 1, 1, 1])
    sp.u = np.array([10.2, 10.7, 30.0, 30.0])  # first two share a pixel and agree; last two disagree
    sp.v = np.array([5.0, 5.0, 8.0, 8.0])
    sp.z = np.array([2.0, 2.04, 1.0, 1.5])
    sp.src = np.zeros(4, int)
    d = sp.depth(0, 1, 20, 40)
    assert abs(d[5, 10] - np.sqrt(2.0 * 2.04)) < 1e-4  # log-mean
    assert d[8, 30] == 0 and d[8, 31] == 0  # spread > 10%: dropped
    assert (d[5:7, 10:12] > 0).all() and (d > 0).sum() == 4  # both floor to the same 2x2 block
    ref = np.full((20, 40), 2.0, np.float32)
    assert sp.gate(0, 1, ref, 0.1) == 2 and len(sp.z) == 2
    sp.z = sp.z * 1.5  # a reference with the wrong scale still keeps points that agree with its shape
    assert sp.gate(0, 1, ref, 0.1, min_pts=2) == 2
