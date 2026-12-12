"""Approach C core: depth-prior bundle adjustment over a whole clip.

Unknowns, all kept as matrices / arrays and corrected in place:
  W[f]       world_from_base per frame (frame 0 fixed)
  k          log odometry scale: true translation = e^k x odometry translation
  fe[j]      base_from_fisheye per fisheye (rotation, prior around the nominal mount; translation only with
             Problem.fe_trans: it trades off against mono depth offsets)
  oak[f,o]   base_from_oak per frame: wobble, rotation about the camera centre (translation held tightly)
  s[f,v]     per-view log-scale a + b x + c y as in mcf/align.py, smooth over time
Every SE(3) T = [R, t] is perturbed as [Exp(w) R, t + d] (rotation about its own origin).

Residuals, whitened by their sigma:
  corr   a point of camera a (its scaled mono depth, or OAK sensor depth) moved into camera b: reprojection
         (px; feature matches only) and log z vs camera b's scaled depth (matches, dense OAK anchors, and dense
         same-frame overlaps between views of different fisheyes)
  epi    same-frame matches as rays only (no depth): sine of ray b's angle off the epipolar plane of ray a; fixes
         the relative rotation of the cameras without mono-depth bias
  floor  log depth vs the ray's intersection with the floor plane, fixed in base_link (a point-to-plane distance
         would reward shrinking a camera's depths while lowering its mount onto the floor)
  odom   relative pose of consecutive frames (translation x e^k); gyro yaw increment
  prior  mounts (weight grows with sqrt of the fisheye's data rows; rotation bounded to fe_rot_max), OAK wobble
         and its smoothness over time, scale params (absolute and over time)
Data terms and scale smoothness use a Cauchy loss. Levenberg-Marquardt on analytic sparse Jacobians, IRLS weights.
"""

from dataclasses import dataclass, field, replace

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

I3 = np.eye(3)


@dataclass
class Rig:
    K: np.ndarray  # (C,4) fx fy cx cy; cameras 0..V-1 are the fisheye views, then the OAKs
    size: np.ndarray  # (C,2) width, height
    fe_of: np.ndarray  # (V,) fisheye index of each view
    R_fv: np.ndarray  # (V,3,3) fisheye-optical-from-view rotation (views share the fisheye centre)

    @property
    def V(self):
        return len(self.fe_of)


@dataclass
class State:
    W: np.ndarray  # (F,4,4)
    fe: np.ndarray  # (n_fe,4,4)
    oak: np.ndarray  # (F,O,4,4)
    s: np.ndarray  # (F,V,3)
    k: float = 0.0

    def copy(self):
        return State(self.W.copy(), self.fe.copy(), self.oak.copy(), self.s.copy(), self.k)


@dataclass
class Corr:
    """Point of camera ca at frame fa (z=1 ray x depth da, scaled if a view) compared in camera cb at frame fb.
    wpx: 1/sigma of the reprojection to uvb (0 = depth only); wd: 1/sigma of log z vs depth db (scaled if a view).
    gb: d log db / d pixel at uvb, so a depth-only row follows the surface as the point slides across camera b."""
    fa: np.ndarray
    ca: np.ndarray
    ray: np.ndarray
    da: np.ndarray
    xa: np.ndarray  # (N,2) normalised image coords of the point in camera a (scale model)
    fb: np.ndarray
    cb: np.ndarray
    uvb: np.ndarray
    db: np.ndarray
    xb: np.ndarray
    wpx: np.ndarray
    wd: np.ndarray
    gb: np.ndarray  # (N,2)

    def __len__(self):
        return len(self.fa)

    def select(self, m):
        return Corr(*[getattr(self, k)[m] for k in self.__dataclass_fields__])

    @staticmethod
    def cat(cs):
        return Corr(*[np.concatenate([getattr(c, k) for c in cs]) for k in Corr.__dataclass_fields__])


@dataclass
class Epi:
    """Same-frame match as two unit rays (camera frames): depth-free epipolar row, constrains the two cameras'
    relative rotation (and baseline direction) only. w: 1/sigma (rad)."""
    f: np.ndarray
    ca: np.ndarray
    cb: np.ndarray
    ua: np.ndarray
    ub: np.ndarray
    w: np.ndarray

    def __len__(self):
        return len(self.f)

    def select(self, m):
        return Epi(*[getattr(self, k)[m] for k in self.__dataclass_fields__])


@dataclass
class FloorObs:
    f: np.ndarray
    c: np.ndarray
    ray: np.ndarray
    d: np.ndarray
    x: np.ndarray
    w: np.ndarray  # 1/sigma (m)

    @staticmethod
    def cat(fs):
        return FloorObs(*[np.concatenate([getattr(o, k) for o in fs]) for k in FloorObs.__dataclass_fields__])


@dataclass
class Sigmas:
    px: float = 1.0
    logd: float = 0.05  # match log-depth consistency
    epi: float = 0.005  # rad, same-frame epipolar (ray off the epipolar plane)
    anchor: float = 0.05  # OAK depth vs scaled view depth (log)
    overlap: float = 0.02  # scaled view depth vs another fisheye's scaled view depth (log), dense
    floor: float = 0.05  # log depth
    robust: float = 2.0  # Cauchy scale, in sigmas
    fe_rot: float = 1.5  # deg
    fe_rot_max: float = 3.0  # deg, hard bound on a fisheye's rotation correction
    prior_rows: float = 2000.0  # mount prior weight x sqrt(data rows on that fisheye / this): rows are correlated
    fe_trans: float = 0.015  # m; only with Problem.fe_trans
    oak_rot: float = 2.0
    oak_trans: float = 0.01
    oak_smooth: float = 2.0  # deg, frame to frame change of the wobble
    scale_abs: tuple = (0.5, 0.3, 0.3)
    scale_smooth: tuple = (0.05, 0.05, 0.05)
    odom_t: float = 0.02  # m + odom_t_rel x distance
    odom_t_rel: float = 0.05
    odom_z: float = 0.01
    odom_rp: float = 0.5  # deg
    odom_yaw: float = 1.0
    gyro_yaw: float = 0.3
    odom_k: float = 0.5  # prior on log odom scale


@dataclass
class Odom:
    O: np.ndarray  # (F,4,4) odom_from_base
    dyaw: np.ndarray | None = None  # (F-1,) gyro yaw increments (rad) or None


# ---------------------------------------------------------------- small helpers

def skew(v):
    S = np.zeros(v.shape[:-1] + (3, 3))
    S[..., 0, 1], S[..., 0, 2], S[..., 1, 2] = -v[..., 2], v[..., 1], -v[..., 0]
    S[..., 1, 0], S[..., 2, 0], S[..., 2, 1] = v[..., 2], -v[..., 1], v[..., 0]
    return S


def tr(R):
    return np.swapaxes(R, -1, -2)


def mv(R, p):
    return np.einsum("nij,nj->ni", R, p)


def rotvec(R):
    return Rotation.from_matrix(R.reshape(-1, 3, 3)).as_rotvec().reshape(R.shape[:-2] + (3,))


def expm(w):
    return Rotation.from_rotvec(w.reshape(-1, 3)).as_matrix().reshape(w.shape[:-1] + (3, 3))


def jl_inv(phi):
    """Inverse left Jacobian of SO(3): d Log(Exp(w) Exp(phi)) / dw at w = 0."""
    th = np.linalg.norm(phi, axis=-1)[..., None, None]
    K = skew(phi)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(th > 1e-6, 1 / th**2 - (1 + np.cos(th)) / (2 * th * np.sin(th)), 1 / 12)
    return I3 - 0.5 * K + a * K @ K


def basis(x):
    return np.c_[np.ones(len(x)), x]  # (N,3): 1, x, y


def norm_xy(rig, c, uv):
    wh = rig.size[c]
    return 2 * uv / (wh - 1) - 1


def cam_T(st, rig, f, c):
    """base_from_camera (R (N,3,3), t (N,3)) for frames f, camera indices c."""
    V = rig.V
    cv = np.minimum(c, V - 1)
    j = rig.fe_of[cv]
    R, t = st.fe[j, :3, :3] @ rig.R_fv[cv], st.fe[j, :3, 3]
    if st.oak.shape[1]:
        o = np.clip(c - V, 0, st.oak.shape[1] - 1)
        isv = (c < V)[:, None]
        R = np.where(isv[:, :, None], R, st.oak[f, o, :3, :3])
        t = np.where(isv, t, st.oak[f, o, :3, 3])
    return R, t


def logscale(st, rig, f, c, x):
    isv = c < rig.V
    p = st.s[f, np.minimum(c, rig.V - 1)]
    return np.where(isv, np.einsum("ni,ni->n", p, basis(x)), 0.0)


class Layout:
    """Column of each parameter block (-1 = fixed / absent)."""

    def __init__(self, F, n_fe, O, V):
        self.F, self.n_fe, self.O, self.V = F, n_fe, O, V
        self.k = 6 * (F - 1)
        self.fe0 = self.k + 1
        self.oak0 = self.fe0 + 6 * n_fe
        self.s0 = self.oak0 + 6 * F * O
        self.n = self.s0 + 3 * F * V

    def pose(self, f):
        return np.where(f > 0, 6 * (f - 1), -1)

    def mount(self, f, c, fe_of):
        return np.where(c < self.V, self.fe0 + 6 * fe_of[np.minimum(c, self.V - 1)],
                        self.oak0 + 6 * (f * self.O + c - self.V))

    def scale(self, f, c):
        return np.where(c < self.V, self.s0 + 3 * (f * self.V + np.minimum(c, self.V - 1)), -1)


class _System:
    def __init__(self):
        self.r, self.c, self.I, self.J, self.X, self.seg = [], [], [], [], [], {}
        self.n = 0

    def res(self, r, cauchy, name):
        rows = self.n + np.arange(r.size).reshape(r.shape)
        self.seg[name] = (self.n, r.shape)
        self.n += r.size
        self.r.append(r.ravel())
        self.c.append(np.full(r.size, cauchy or 0.0))
        return rows

    def jac(self, rows, col0, vals):
        """rows (N,k), col0 (N,) first column of an m-wide block, vals (N,k,m)."""
        ok = col0 >= 0
        if not ok.any():
            return
        rows, col0, vals = rows[ok], col0[ok], vals[ok]
        cols = col0[:, None] + np.arange(vals.shape[2])
        self.I.append(np.broadcast_to(rows[:, :, None], vals.shape).ravel())
        self.J.append(np.broadcast_to(cols[:, None, :], vals.shape).ravel())
        self.X.append(vals.ravel())


# ---------------------------------------------------------------- residual blocks

def _corr(S, st, rig, L, c, robust, name, jac):
    N = len(c)
    if N == 0:
        return
    Ra, ta = cam_T(st, rig, c.fa, c.ca)
    Rb, tb = cam_T(st, rig, c.fb, c.cb)
    Po = c.ray * (c.da * np.exp(logscale(st, rig, c.fa, c.ca, c.xa)))[:, None]
    RPo = mv(Ra, Po)
    Pa = RPo + ta
    RWa, tWa, RWb, tWb = st.W[c.fa, :3, :3], st.W[c.fa, :3, 3], st.W[c.fb, :3, :3], st.W[c.fb, :3, 3]
    Pw = mv(RWa, Pa) + tWa
    Q = mv(tr(RWb), Pw - tWb)
    Pb = mv(tr(Rb), Q - tb)
    good = Pb[:, 2] > 0.05
    X, Y, Z = Pb[:, 0], Pb[:, 1], np.maximum(Pb[:, 2], 0.05)
    K = rig.K[c.cb]
    uv = np.c_[K[:, 0] * X / Z + K[:, 2], K[:, 1] * Y / Z + K[:, 3]]
    wpx, wd = c.wpx * good, c.wd * good * (c.db > 0)
    lb = logscale(st, rig, c.fb, c.cb, c.xb)
    r = np.c_[(uv - c.uvb) * wpx[:, None],
              (np.log(Z) - np.log(np.maximum(c.db, 1e-6)) - np.einsum("ni,ni->n", c.gb, uv - c.uvb) - lb) * wd]
    rows = S.res(r, robust, name)
    if not jac:
        return
    D = np.zeros((N, 3, 3))
    D[:, 0, 0], D[:, 0, 2] = K[:, 0] / Z, -K[:, 0] * X / Z**2
    D[:, 1, 1], D[:, 1, 2] = K[:, 1] / Z, -K[:, 1] * Y / Z**2
    D[:, 2, 2] = 1 / Z
    D[:, 2] -= c.gb[:, :1] * D[:, 0] + c.gb[:, 1:] * D[:, 1]
    D *= np.c_[wpx, wpx, wd][:, :, None]
    DG = D @ tr(RWb @ Rb)  # d r / d Pw
    eye = np.broadcast_to(I3, (N, 3, 3))
    S.jac(rows, L.pose(c.fa), DG @ np.concatenate([-skew(Pw - tWa), eye], 2))
    S.jac(rows, L.mount(c.fa, c.ca, rig.fe_of), DG @ RWa @ np.concatenate([-skew(RPo), eye], 2))
    S.jac(rows, L.scale(c.fa, c.ca), mv(DG, mv(RWa, RPo))[:, :, None] * basis(c.xa)[:, None, :])
    DRb = D @ tr(Rb)  # d r / d Q
    S.jac(rows, L.pose(c.fb), DRb @ np.concatenate([tr(RWb) @ skew(Pw - tWb), -tr(RWb)], 2))
    S.jac(rows, L.mount(c.fb, c.cb, rig.fe_of), D @ np.concatenate([tr(Rb) @ skew(Q - tb), -tr(Rb)], 2))
    Js = np.zeros((N, 3, 3))
    Js[:, 2] = -wd[:, None] * basis(c.xb)
    S.jac(rows, L.scale(c.fb, c.cb), Js)


def _floor(S, st, rig, L, fl, plane, robust, jac):
    if fl is None or len(fl.f) == 0:
        return
    n, d0 = plane
    R, t = cam_T(st, rig, fl.f, fl.c)
    Rr = mv(R, fl.ray)
    q, h = -(Rr @ n), t @ n + d0  # camera height h over the floor; z-depth of the floor along the ray: h / q
    w = fl.w * (q > 1e-3) * (h > 0)
    q, h = np.where(w > 0, q, 1.0), np.where(w > 0, h, 1.0)
    r = np.log(h / q) - np.log(fl.d) - logscale(st, rig, fl.f, fl.c, fl.x)
    rows = S.res((r * w)[:, None], robust, "floor")
    if jac:
        Jm = np.c_[np.cross(Rr, n) / q[:, None], np.broadcast_to(n, Rr.shape) / h[:, None]] * w[:, None]
        S.jac(rows, L.mount(fl.f, fl.c, rig.fe_of), Jm[:, None, :])
        S.jac(rows, L.scale(fl.f, fl.c), -w[:, None, None] * basis(fl.x)[:, None, :])


def _epi_r(Ra, ta, Rb, tb, ua, ub):
    """sin of the angle between ray b and the epipolar plane of ray a (base frame), and |n| / |baseline|."""
    ra, rb = mv(Ra, ua), mv(Rb, ub)
    b = ta - tb
    n = np.cross(b, ra)
    nn = np.linalg.norm(n, axis=1)
    return np.einsum("ni,ni->n", rb, n) / np.maximum(nn, 1e-9), nn / np.maximum(np.linalg.norm(b, axis=1), 1e-9)


def _epi(S, st, rig, L, e, robust, jac, h=1e-6):
    if len(e) == 0:
        return
    Ra, ta = cam_T(st, rig, e.f, e.ca)
    Rb, tb = cam_T(st, rig, e.f, e.cb)
    r0, sn = _epi_r(Ra, ta, Rb, tb, e.ua, e.ub)
    w = e.w * (sn > 0.05)  # ray a nearly along the baseline: no epipolar plane
    rows = S.res((r0 * w)[:, None], robust, "epi")
    if not jac:
        return
    for side, c in ((0, e.ca), (1, e.cb)):  # central differences in the solver's own perturbation (rot left, trans add)
        Jx = np.zeros((len(e), 1, 6))
        for k in range(6):
            d = np.zeros(3)
            d[k % 3] = h
            args = []
            for sgn in (1, -1):
                R_, t_ = [Ra, Rb][side], [ta, tb][side]
                R2, t2 = (expm(sgn * d) @ R_, t_) if k < 3 else (R_, t_ + sgn * d)
                A = (R2, t2, Rb, tb) if side == 0 else (Ra, ta, R2, t2)
                args.append(_epi_r(*A, e.ua, e.ub)[0])
            Jx[:, 0, k] = (args[0] - args[1]) / (2 * h) * w
        S.jac(rows, L.mount(e.f, c, rig.fe_of), Jx)


def _odom(S, st, L, od, sg, jac):
    F = len(st.W)
    if od is None or F < 2:
        return
    i, j = np.arange(F - 1), np.arange(1, F)
    Ri, ti, Rj, tj = st.W[i, :3, :3], st.W[i, :3, 3], st.W[j, :3, :3], st.W[j, :3, 3]
    rel = np.linalg.inv(od.O[i]) @ od.O[j]
    Ro, to = rel[:, :3, :3], rel[:, :3, 3]
    ek = np.exp(st.k)
    dist = np.linalg.norm(to, axis=1)
    wr = 1 / np.radians([sg.odom_rp, sg.odom_rp, sg.odom_yaw])
    st_xy = sg.odom_t + sg.odom_t_rel * dist
    wt = 1 / np.c_[st_xy, st_xy, np.full(F - 1, sg.odom_z)]
    rR = rotvec(tr(Ro) @ tr(Ri) @ Rj)
    rt = mv(tr(Ri), tj - ti) - ek * to
    rows = S.res(np.c_[rR * wr, rt * wt], None, "odom")
    if jac:
        Z = np.zeros((F - 1, 3, 3))
        W6 = np.c_[np.broadcast_to(wr, (F - 1, 3)), wt][:, :, None]
        S.jac(rows, L.pose(i), W6 * np.block([[-tr(Rj), Z], [tr(Ri) @ skew(tj - ti), -tr(Ri)]]))
        S.jac(rows, L.pose(j), W6 * np.block([[tr(Rj), Z], [Z, tr(Ri)]]))
        Jk = np.zeros((F - 1, 6, 1))
        Jk[:, 3:, 0] = -ek * to * wt
        S.jac(rows, np.full(F - 1, L.k), Jk)
    if od.dyaw is not None:
        wy = 1 / np.radians(sg.gyro_yaw)
        ry = rotvec(tr(Ri) @ Rj)[:, 2] - od.dyaw
        rows = S.res(ry[:, None] * wy, None, "gyro")
        if jac:
            Jy = np.c_[tr(Rj)[:, 2], np.zeros((F - 1, 3))][:, None, :] * wy
            S.jac(rows, L.pose(i), -Jy)
            S.jac(rows, L.pose(j), Jy)


def fe_rows(pb):
    """Data rows touching each fisheye (both ends of correspondences, floor points)."""
    V, fe_of, n_fe = pb.rig.V, pb.rig.fe_of, len(pb.ref.fe)
    cs = [c_ for c in (pb.matches, pb.anchors, pb.overlaps) if c is not None for c_ in (c.ca, c.cb)]
    if pb.floor is not None and pb.plane is not None:
        cs.append(pb.floor.c)
    n = np.zeros(n_fe)
    for c in cs:
        n += np.bincount(fe_of[c[c < V]], minlength=n_fe)
    return n


def _priors(S, st, ref, L, sg, robust, jac, fe_w=None):
    def mount_prior(T, T0, col0, sr, stt, name, wm=None):
        n = len(T)
        wm = np.ones(n) if wm is None else wm
        c = rotvec(T[:, :3, :3] @ tr(T0[:, :3, :3]))
        rows = S.res(np.c_[c / np.radians(sr), (T[:, :3, 3] - T0[:, :3, 3]) / stt] * wm[:, None], None, name)
        if jac:
            Jp = np.zeros((n, 6, 6))
            Jp[:, :3, :3] = jl_inv(c) / np.radians(sr)
            Jp[:, 3:, 3:] = I3 / stt
            S.jac(rows, col0, Jp * wm[:, None, None])

    mount_prior(st.fe, ref.fe, L.fe0 + 6 * np.arange(L.n_fe), sg.fe_rot, sg.fe_trans, "prior_fe", fe_w)
    F, O = st.oak.shape[:2]
    if O:
        oak, oak0 = st.oak.reshape(-1, 4, 4), ref.oak.reshape(-1, 4, 4)
        mount_prior(oak, oak0, L.oak0 + 6 * np.arange(F * O), sg.oak_rot, sg.oak_trans, "prior_oak")
        if F > 1:
            c = rotvec(st.oak[:, :, :3, :3] @ tr(ref.oak[:, :, :3, :3]))
            w = 1 / np.radians(sg.oak_smooth)
            rows = S.res((c[1:] - c[:-1]).reshape(-1, 3) * w, None, "smooth_oak")
            if jac:
                ff, oo = np.meshgrid(np.arange(F - 1), np.arange(O), indexing="ij")
                col = L.oak0 + 6 * (ff.ravel() * O + oo.ravel())
                Jc = np.concatenate([jl_inv(c) * w, np.zeros((F, O, 3, 3))], -1)
                S.jac(rows, col + 6 * O, Jc[1:].reshape(-1, 3, 6))
                S.jac(rows, col, -Jc[:-1].reshape(-1, 3, 6))
    FV = F * st.s.shape[1]
    wa = 1 / np.array(sg.scale_abs)
    rows = S.res(st.s.reshape(-1, 3) * wa, None, "prior_scale")
    if jac:
        S.jac(rows, L.s0 + 3 * np.arange(FV), np.broadcast_to(np.diag(wa), (FV, 3, 3)))
    if F > 1:
        ws = 1 / np.array(sg.scale_smooth)
        rows = S.res((st.s[1:] - st.s[:-1]).reshape(-1, 3) * ws, robust, "smooth_scale")
        if jac:
            col = L.s0 + 3 * np.arange(FV - st.s.shape[1])
            E = np.broadcast_to(np.diag(ws), (len(col), 3, 3))
            S.jac(rows, col + 3 * st.s.shape[1], E)
            S.jac(rows, col, -E)
    rows = S.res(np.array([[st.k / sg.odom_k]]), None, "prior_k")
    if jac:
        S.jac(rows, np.array([L.k]), np.full((1, 1, 1), 1 / sg.odom_k))


# ---------------------------------------------------------------- solver

@dataclass
class Problem:
    rig: Rig
    ref: State  # nominal mounts / recorded OAK poses (prior centres)
    matches: Corr | None = None
    anchors: Corr | None = None
    overlaps: Corr | None = None
    floor: FloorObs | None = None
    epi: Epi | None = None
    plane: tuple | None = None  # (n, d) in base_link
    odom: Odom | None = None
    sg: Sigmas = field(default_factory=Sigmas)
    fe_trans: bool = False  # refine fisheye mount translation (else held: it trades off against mono depth offsets)
    hold_mounts: bool = False  # hold fisheye mounts and OAK poses (already calibrated)


def linearize(st, pb, jac=True):
    L = Layout(len(st.W), len(st.fe), st.oak.shape[1], pb.rig.V)
    S = _System()
    rb = pb.sg.robust
    if pb.matches is not None:
        _corr(S, st, pb.rig, L, pb.matches, rb, "match", jac)
    if pb.anchors is not None:
        _corr(S, st, pb.rig, L, pb.anchors, rb, "anchor", jac)
    if pb.overlaps is not None:
        _corr(S, st, pb.rig, L, pb.overlaps, rb, "overlap", jac)
    if pb.plane is not None:
        _floor(S, st, pb.rig, L, pb.floor, pb.plane, rb, jac)
    if pb.epi is not None:
        _epi(S, st, pb.rig, L, pb.epi, rb, jac)
    _odom(S, st, L, pb.odom, pb.sg, jac)
    fe_w = np.sqrt(np.maximum(1.0, fe_rows(pb) / pb.sg.prior_rows)) if pb.sg.prior_rows else None
    _priors(S, st, pb.ref, L, pb.sg, rb, jac, fe_w)
    r, c = np.concatenate(S.r), np.concatenate(S.c)
    J = sp.csr_matrix((np.concatenate(S.X), (np.concatenate(S.I), np.concatenate(S.J))), shape=(S.n, L.n)) if jac else None
    return r, c, J, S.seg, L


def robust_cost(r, c):
    rob = c > 0
    cc = np.where(rob, c, 1.0)
    return float(np.sum(np.where(rob, 0.5 * cc**2 * np.log1p((r / cc) ** 2), 0.5 * r**2)))


def apply(st, dx, L):
    st = st.copy()
    F = len(st.W)

    def upd(T, d):
        T[..., :3, :3] = expm(d[..., :3]) @ T[..., :3, :3]
        T[..., :3, 3] += d[..., 3:]

    if F > 1:
        upd(st.W[1:], dx[:L.k].reshape(F - 1, 6))
    st.k += dx[L.k]
    upd(st.fe, dx[L.fe0:L.oak0].reshape(-1, 6))
    if st.oak.shape[1]:
        upd(st.oak, dx[L.oak0:L.s0].reshape(F, -1, 6))
    st.s += dx[L.s0:].reshape(st.s.shape)
    return st


def clamp_mounts(st, ref, max_deg):
    """Pull any fisheye rotation correction beyond max_deg back onto the bound."""
    c = rotvec(st.fe[:, :3, :3] @ tr(ref.fe[:, :3, :3]))
    a = np.linalg.norm(c, axis=1)
    over = a > np.radians(max_deg)
    if over.any():
        c[over] *= (np.radians(max_deg) / a[over])[:, None]
        st.fe[over, :3, :3] = expm(c[over]) @ ref.fe[over, :3, :3]
    return st


def solve(st, pb, iters=20, verbose=True):
    """Levenberg-Marquardt with Cauchy IRLS. Returns the refined State."""
    r, c, J, _, L = linearize(st, pb)
    cost, lam = robust_cost(r, c), 1e-4
    held = np.zeros(L.n, bool)
    if not pb.fe_trans:
        held[(L.fe0 + 6 * np.arange(L.n_fe)[:, None] + np.arange(3, 6)).ravel()] = True
    if pb.hold_mounts:
        held[L.fe0:L.s0] = True
    for it in range(iters):
        w = np.where(c > 0, 1 / (1 + (r / np.where(c > 0, c, 1)) ** 2), 1.0)
        JtW = (J.T @ sp.diags(w)).tocsr()
        H, g = (JtW @ J).tocsc(), JtW @ r
        dH = H.diagonal()
        while True:
            dx = spsolve(H + sp.diags(lam * dH + 1e-9 + 1e12 * held), -np.where(held, 0, g))
            dx[held] = 0
            st2 = clamp_mounts(apply(st, dx, L), pb.ref, pb.sg.fe_rot_max)
            r2, c2, _, _, _ = linearize(st2, pb, jac=False)
            cost2 = robust_cost(r2, c2)
            if cost2 < cost:
                break
            lam *= 10
            if lam > 1e6:
                return st
        if verbose:
            print(f"    LM {it}: cost {cost:.1f} -> {cost2:.1f} (lambda {lam:.0e}, |dx| {np.abs(dx).max():.2e})", flush=True)
        done = cost - cost2 < 1e-5 * cost
        st, cost, lam = st2, cost2, max(lam / 10, 1e-7)
        if done:
            break
        r, c, J, _, L = linearize(st, pb)
    return st


def residual_stats(st, pb):
    """Median |whitened residual| per block (x sigma to get units), and fraction beyond the robust scale."""
    r, c, _, seg, _ = linearize(st, pb, jac=False)
    out = {}
    for name, (s0, shape) in seg.items():
        x = np.abs(r[s0:s0 + int(np.prod(shape))].reshape(shape))
        out[name] = {"n": int(shape[0]), "median_whitened": np.median(x, 0).round(3).tolist(),
                     "outlier_frac": float((x.max(1) > pb.sg.robust).mean())}
    return out


# ---------------------------------------------------------------- observation builders

def grid(h, w, step):
    v, u = np.mgrid[step // 2:h:step, step // 2:w:step]
    return u.ravel(), v.ravel()


def rays(rig, c, uv):
    K = rig.K[c]
    return np.c_[(uv[:, 0] - K[:, 2]) / K[:, 0], (uv[:, 1] - K[:, 3]) / K[:, 1], np.ones(len(uv))]


def project(rig, st, f, c, P_base):
    """base_link points -> pixels (N,2) and z in camera c at frame f (c, f scalars)."""
    R, t = cam_T(st, rig, np.array([f]), np.array([c]))
    q = (P_base - t[0]) @ R[0]
    K = rig.K[c]
    z = q[:, 2]
    zz = np.maximum(z, 1e-6)
    return np.c_[K[0] * q[:, 0] / zz + K[2], K[1] * q[:, 1] / zz + K[3]], z


def lift(rig, st, f, c, uv, d):
    """Pixels with (already scaled) z-depth -> base_link points."""
    R, t = cam_T(st, rig, np.array([f]), np.array([c]))
    return (rays(rig, np.full(len(uv), c), uv) * d[:, None]) @ R[0].T + t[0]


def log_grad(depth, u, v):
    """Central-difference d log depth / d (u, v) at integer pixels (nan where a neighbour is missing)."""
    h, w = depth.shape
    with np.errstate(divide="ignore", invalid="ignore"):
        ld = lambda uu, vv: np.log(depth[np.clip(vv, 0, h - 1), np.clip(uu, 0, w - 1)].astype(float))
        g = np.c_[ld(u + 1, v) - ld(u - 1, v), ld(u, v + 1) - ld(u, v - 1)] / 2
    g[~np.isfinite(g)] = np.nan
    return g


def make_anchors(rig, st, f, o, z_oak, preds, valid, sigma, step=4, n_max=1500, rng=np.random.default_rng(0)):
    """Dense OAK depth -> every view of the same frame where it lands (depth-only Corr rows)."""
    c_oak = rig.V + o
    h, w = z_oak.shape
    u, v = grid(h, w, step)
    z = z_oak[v, u]
    ok = (z > 0.1) & (z < 6.0)
    uv_o = np.c_[u[ok], v[ok]].astype(float)
    z = z[ok]
    P = lift(rig, st, f, c_oak, uv_o, z)
    out = []
    for cv in range(rig.V):
        uv, zz = project(rig, st, f, cv, P)
        W, H = rig.size[cv]
        ui, vi = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        ins = (zz > 0.1) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
        ins[ins] &= valid[cv][vi[ins], ui[ins]] & (preds[cv][vi[ins], ui[ins]] > 0.05)
        if ins.sum() < 20:
            continue
        ui, vi = ui[ins], vi[ins]
        g = log_grad(preds[cv], ui, vi)
        keep = np.isfinite(g).all(1) & (np.abs(g).max(1) < 0.03)  # skip depth edges
        ui, vi, g = ui[keep], vi[keep], g[keep]
        n = len(ui)
        uvb = np.c_[ui, vi].astype(float)
        out.append(Corr(np.full(n, f), np.full(n, c_oak), rays(rig, np.full(n, c_oak), uv_o[ins][keep]), z[ins][keep],
                        np.zeros((n, 2)), np.full(n, f), np.full(n, cv), uvb, preds[cv][vi, ui].astype(float),
                        norm_xy(rig, np.full(n, cv), uvb), np.zeros(n), np.full(n, 1 / sigma), g))
    if not out:
        return None
    a = Corr.cat(out)
    return a.select(rng.choice(len(a), n_max, replace=False)) if len(a) > n_max else a


def make_overlaps(rig, st, f, preds, valid, sigma, step=16, n_max=3000, rng=np.random.default_rng(0)):
    """Dense same-frame overlaps: grid pixels of each view, lifted with its current scaled depth, compared in depth
    with every view of another fisheye they land in (depth-only Corr rows, as approach A's cross-view term)."""
    out = []
    for ca in range(rig.V):
        h, w = preds[ca].shape
        u, v = grid(h, w, step)
        d = preds[ca][v, u].astype(float)
        ok = valid[ca][v, u] & (d > 0.3) & (d < 20)
        uv_a = np.c_[u[ok], v[ok]].astype(float)
        d = d[ok]
        xa = norm_xy(rig, np.full(len(d), ca), uv_a)
        P = lift(rig, st, f, ca, uv_a, d * np.exp(logscale(st, rig, np.full(len(d), f), np.full(len(d), ca), xa)))
        for cb in np.nonzero(rig.fe_of != rig.fe_of[ca])[0]:
            uv, zz = project(rig, st, f, cb, P)
            W, H = rig.size[cb]
            ui, vi = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
            ins = (zz > 0.1) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
            ins[ins] &= valid[cb][vi[ins], ui[ins]]
            if ins.sum() < 20:
                continue
            ui, vi = ui[ins], vi[ins]
            g = log_grad(preds[cb], ui, vi)
            keep = np.isfinite(g).all(1) & (np.abs(g).max(1) < 0.03)  # skip depth edges
            sel = np.nonzero(ins)[0][keep]
            ui, vi, g = ui[keep], vi[keep], g[keep]
            n = len(ui)
            uvb = np.c_[ui, vi].astype(float)
            out.append(Corr(np.full(n, f), np.full(n, ca), rays(rig, np.full(n, ca), uv_a[sel]), d[sel], xa[sel],
                            np.full(n, f), np.full(n, cb), uvb, preds[cb][vi, ui].astype(float),
                            norm_xy(rig, np.full(n, cb), uvb), np.zeros(n), np.full(n, 1 / sigma), g))
    if not out:
        return None
    o = Corr.cat(out)
    return o.select(rng.choice(len(o), n_max, replace=False)) if len(o) > n_max else o


def make_floor(rig, st, f, c, depth, valid, plane, sigma, step=24, tol=0.1):
    """Sampled pixels of camera c whose current (scaled) 3D point is within tol of the floor plane."""
    h, w = depth.shape
    u, v = grid(h, w, step)
    d = depth[v, u].astype(float)
    ok = (d > 0.05) & np.isfinite(d) & (valid[v, u] if valid is not None else True)
    uv = np.c_[u[ok], v[ok]].astype(float)
    d = d[ok]
    n = len(d)
    cc = np.full(n, c)
    x = norm_xy(rig, cc, uv)
    ls = logscale(st, rig, np.full(n, f), cc, x)
    P = lift(rig, st, f, c, uv, d * np.exp(ls))
    near = np.abs(P @ plane[0] + plane[1]) < tol
    if near.sum() < 10:
        return None
    return FloorObs(np.full(near.sum(), f), cc[near], rays(rig, cc[near], uv[near]), d[near], x[near],
                    np.full(near.sum(), 1 / sigma))
