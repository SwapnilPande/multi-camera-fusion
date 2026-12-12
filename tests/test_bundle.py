import numpy as np
from scipy.spatial.transform import Rotation

from mcf.bundle import (Corr, Epi, Odom, Problem, Rig, State, apply, linearize, make_anchors, make_floor, make_overlaps, norm_xy,
                        rays, solve, FloorObs)
from mcf.camera import Pinhole, se3, upright_frame
from mcf.views import rig_views
from tests.test_align import fisheye, raycast

F = 3


def scene():
    fe = {"fl": fisheye("fl", [1, 0.3, -0.2], [0.2, 0.3, 0.5]), "fr": fisheye("fr", [1, -0.3, -0.2], [0.0, -0.25, 0.47])}
    vs = [v for n in fe for v in rig_views(fe, size=(160, 120))[n]]
    oak = Pinhole("oak", 160, 100, np.array([[90, 0, 79.5], [0, 90, 49.5], [0, 0, 1.0]]),
                  se3(upright_frame([1, 0, -0.35]), [0.1, 0.0, 0.9]))
    cams = vs + [oak]
    rig = Rig(np.array([[c.K[0, 0], c.K[1, 1], c.K[0, 2], c.K[1, 2]] for c in cams]),
              np.array([[c.width, c.height] for c in cams]), np.array([0 if v.camera == "fl" else 1 for v in vs]),
              np.stack([v.optical_from_view[:3, :3] for v in vs]))
    W = np.stack([se3(Rotation.from_euler("z", 0.08 * f).as_matrix(), [0.12 * f, 0.04 * f, 0]) for f in range(F)])
    truth = State(W, np.stack([fe["fl"].base_from_optical, fe["fr"].base_from_optical]),
                  np.stack([[oak.base_from_optical]] * F), np.zeros((F, len(vs), 3)))
    rng = np.random.default_rng(0)
    err = np.c_[rng.normal(0, 0.15, len(vs)), rng.normal(0, 0.05, (len(vs), 2))]
    depth, pred = [], []
    for f in range(F):
        z = [raycast(Pinhole(c.name, c.width, c.height, c.K, W[f] @ c.base_from_optical)) for c in cams]
        depth.append(z)
        p = []
        for i, v in enumerate(vs):
            uu, vv = np.meshgrid(np.arange(v.width), np.arange(v.height))
            x, y = 2 * uu / (v.width - 1) - 1, 2 * vv / (v.height - 1) - 1
            p.append(np.where(v.valid, z[i] * np.exp(err[i, 0] + err[i, 1] * x + err[i, 2] * y), 0))
        pred.append(p)
    return rig, cams, truth, depth, pred, err


def true_matches(rig, cams, truth, depth, pred):
    """Exact correspondences between every pair of views (frames f, f+1), lifted with the (wrong) predicted depth."""
    out = []
    V = rig.V
    for fa in range(F):
        for fb in range(fa, min(F, fa + 2)):
            for ca in range(V):
                for cb in range(V):
                    if (fa, ca) == (fb, cb):
                        continue
                    v, u = np.mgrid[5:120:12, 5:160:12]
                    u, v = u.ravel(), v.ravel()
                    ok = cams[ca].valid[v, u] & np.isfinite(depth[fa][ca][v, u])
                    u, v = u[ok], v[ok]
                    uv = np.c_[u, v].astype(float)
                    Tw_a = truth.W[fa] @ cams[ca].base_from_optical
                    Tw_b = truth.W[fb] @ cams[cb].base_from_optical
                    P = (rays(rig, np.full(len(u), ca), uv) * depth[fa][ca][v, u][:, None]) @ Tw_a[:3, :3].T + Tw_a[:3, 3]
                    q = (P - Tw_b[:3, 3]) @ Tw_b[:3, :3]
                    uvb = q[:, :2] / q[:, 2:] * rig.K[cb, :2] + rig.K[cb, 2:]
                    ui, vi = np.round(uvb[:, 0]).astype(int), np.round(uvb[:, 1]).astype(int)
                    ins = (q[:, 2] > 0.1) & (ui >= 0) & (ui < 160) & (vi >= 0) & (vi < 120)
                    ins[ins] &= cams[cb].valid[vi[ins], ui[ins]]
                    ins[ins] &= np.abs(np.log(q[ins, 2] / depth[fb][cb][vi[ins], ui[ins]])) < 0.02  # not occluded
                    n = int(ins.sum())
                    if n < 5:
                        continue
                    out.append(Corr(np.full(n, fa), np.full(n, ca), rays(rig, np.full(n, ca), uv[ins]),
                                    pred[fa][ca][v[ins], u[ins]], norm_xy(rig, np.full(n, ca), uv[ins]),
                                    np.full(n, fb), np.full(n, cb), uvb[ins], pred[fb][cb][vi[ins], ui[ins]],
                                    norm_xy(rig, np.full(n, cb), uvb[ins]), np.ones(n), np.full(n, 20.0), np.zeros((n, 2))))
    return Corr.cat(out)


def epi_rows(rig, m):
    """Same-frame matches as unit-ray epipolar rows."""
    s = m.select(m.fa == m.fb)
    ub = rays(rig, s.cb, s.uvb)
    return Epi(s.fa, s.ca, s.cb, s.ray / np.linalg.norm(s.ray, axis=1, keepdims=True),
               ub / np.linalg.norm(ub, axis=1, keepdims=True), np.full(len(s), 200.0))


def test_jacobian_matches_finite_differences():
    rig, cams, truth, depth, pred, _ = scene()
    st = truth.copy()
    st.s += 0.05
    st.W[1:, :3, 3] += 0.02
    st.oak[:, 0, :3, :3] = Rotation.from_euler("xy", [1, -1], degrees=True).as_matrix() @ st.oak[:, 0, :3, :3]
    m = true_matches(rig, cams, truth, depth, pred)
    m = m.select(np.random.default_rng(0).choice(len(m), 300, replace=False))
    plane = (np.array([0, 0, 1.0]), 0.0)
    fl = FloorObs.cat([make_floor(rig, st, 1, 2, pred[1][2], cams[2].valid, plane, 0.05),
                       make_floor(rig, st, 1, rig.V, depth[1][-1], None, plane, 0.05)])  # a view and the OAK
    a = make_anchors(rig, st, 1, 0, depth[1][-1], pred[1], [c.valid for c in cams[:-1]], 0.03)
    O = truth.W.copy()
    O[:, :3, 3] *= 1.1
    ov = make_overlaps(rig, st, 1, pred[1], [c.valid for c in cams[:-1]], 0.05, step=8, n_max=300)
    pb = Problem(rig, truth, matches=m, anchors=a, overlaps=ov, floor=fl, plane=plane, odom=Odom(O, np.full(F - 1, 0.07)),
                 epi=epi_rows(rig, m))
    r0, _, J, seg, L = linearize(st, pb)
    assert seg["epi"][1][0] > 50
    assert seg["overlap"][1][0] > 50
    s0, shape = seg["floor"]
    assert (r0[s0:s0 + shape[0]] != 0).all()
    J = J.toarray()
    rng = np.random.default_rng(1)
    for col in rng.choice(L.n, 80, replace=False):
        dx = np.zeros(L.n)
        dx[col] = 1e-6
        num = (linearize(apply(st, dx, L), pb, jac=False)[0] - r0) / 1e-6
        assert np.allclose(num, J[:, col], atol=1e-3 * (1 + np.abs(num).max())), col


def test_recovers_scales_wobble_and_odom_scale():
    rig, cams, truth, depth, pred, err = scene()
    m = true_matches(rig, cams, truth, depth, pred)
    m = m.select(np.random.default_rng(0).choice(len(m), min(len(m), 6000), replace=False))
    # odometry reads 18% long; the OAK's recorded pose is wobbled by ~2 deg each frame
    O = truth.W.copy()
    O[:, :3, 3] *= 1.18
    wob = Rotation.from_euler("xyz", [[1.5, -2, 1], [-2, 1, 1.5], [1, 2, -1.5]], degrees=True).as_matrix()
    ref = truth.copy()
    for f in range(F):
        ref.oak[f, 0, :3, :3] = wob[f] @ truth.oak[f, 0, :3, :3]
    # the fisheyes' recorded mounts are off by ~1 deg (calibration error)
    fe_err = Rotation.from_euler("xyz", [[0.8, -0.6, 0.5], [-0.5, 0.7, -0.8]], degrees=True).as_matrix()
    ref.fe[:, :3, :3] = fe_err @ truth.fe[:, :3, :3]
    st = ref.copy()
    st.W = O.copy()
    plane = (np.array([0, 0, 1.0]), 0.0)
    pb = Problem(rig, ref, matches=m, plane=plane, odom=Odom(O), epi=epi_rows(rig, m))
    for _ in range(3):  # anchors/floor re-assigned at the current estimate, as run_c does
        pb.anchors = Corr.cat([make_anchors(rig, st, f, 0, depth[f][-1], pred[f], [c_.valid for c_ in cams[:-1]], 0.03)
                               for f in range(F)])
        fl = [make_floor(rig, st, f, cv, pred[f][cv], cams[cv].valid, plane, 0.05) for f in range(F) for cv in range(rig.V)]
        fl += [make_floor(rig, st, f, rig.V, depth[f][-1], None, plane, 0.05, step=8) for f in range(F)]
        pb.floor = FloorObs.cat([o for o in fl if o is not None])
        st = solve(st, pb, iters=15, verbose=False)
    k = np.exp(st.k)
    oak_err = [np.degrees(np.linalg.norm(Rotation.from_matrix(st.oak[f, 0, :3, :3] @ truth.oak[f, 0, :3, :3].T).as_rotvec()))
               for f in range(F)]
    fe_rot_err = [np.degrees(np.linalg.norm(Rotation.from_matrix(st.fe[j, :3, :3] @ truth.fe[j, :3, :3].T).as_rotvec()))
                  for j in range(2)]
    log_err = []
    for f in range(F):
        for i, v in enumerate(cams[:-1]):
            uu, vv = np.meshgrid(np.arange(v.width), np.arange(v.height))
            x, y = 2 * uu / (v.width - 1) - 1, 2 * vv / (v.height - 1) - 1
            ok = v.valid & np.isfinite(depth[f][i])
            fixed = pred[f][i] * np.exp(st.s[f, i, 0] + st.s[f, i, 1] * x + st.s[f, i, 2] * y)
            log_err.append(np.median(np.abs(np.log(fixed[ok] / depth[f][i][ok]))))
    before = np.median(np.abs(err[:, 0]))
    print(f"odom scale {k:.3f} (true {1 / 1.18:.3f}); OAK rot err {np.round(oak_err, 2)} deg; "
          f"scale |log err| {before:.3f} -> {np.mean(log_err):.3f}; fisheye rot err {np.round(fe_rot_err, 2)} deg")
    assert abs(k - 1 / 1.18) < 0.02
    assert max(oak_err) < 0.4
    assert max(fe_rot_err) < 0.25
    assert np.mean(log_err) < 0.25 * before
