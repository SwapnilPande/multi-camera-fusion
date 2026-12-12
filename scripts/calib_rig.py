#!/usr/bin/env python3
"""Self-calibrate the camera rig from a clip: fisheye intrinsics + mounts, OAK mounts, odometry scale.

  python scripts/calib_rig.py CLIP [--frames-file F] [--fit rot|all] [--truth frames.jsonl] [--out CLIP_cal]

Nothing in the recorded calibration is trusted (the bag's fisheye camera_info is one generic model; the mounts were
done in a rush). Each part is pinned by something physical:
  - fisheye<->fisheye epipolar rows, same frame and across frames (odometry motion; one odometry scale fitted):
    relative rotations, intrinsics, translation directions, and yaw (the driving direction);
  - fisheye<->OAK matches lifted by the OAK's sensor depth (factory stereo, metric): absolute ray directions;
  - scene<->wrist OAK matches with both depths: the OAKs' relative pose, metric;
  - floor: OAK depth points on the floor sit at z = --floor-z in base: height, roll and pitch.
Per fisheye: rotation, translation, focal (fx = fy), principal point, k1..k<--k>. Per OAK: one fixed correction
T = T_recorded @ dT (the arm doesn't move in the clips used). Weak priors keep the gauge. `--fit rot` is the
earlier fisheye-only fit (rotations + intrinsics, translations and OAKs fixed).

Frames are split even/odd: fit on even, every report is on odd (held out). `--truth` (sim) also reports mount
errors against the true frames file before and after. With --out, writes a calibrated copy of the clip
(images/depth/chair_mask symlinked; meta.json and frames.jsonl rewritten); re-run predict_clip / match_clip on it.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcf.camera import Fisheye  # noqa: E402
from mcf.dataset import FISHEYES, OAKS, Clip  # noqa: E402
from mcf.views import clip_views  # noqa: E402


def epi(ra, rb, ta, tb):
    """sin of the angle between ray b and the epipolar plane of ray a (rays and centres in one frame)."""
    n = np.cross(ta - tb, ra)
    return np.einsum("ni,ni->n", rb, n) / np.maximum(np.linalg.norm(n, axis=1), 1e-9)


def rv(x):
    return Rotation.from_rotvec(x).as_matrix()


def rot_err(Ra, Rb):
    return np.degrees(np.linalg.norm(Rotation.from_matrix(Ra.T @ Rb).as_rotvec()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--frames-file", default="frames.jsonl", help="sim: frames_wobble.jsonl (perturbed calibration)")
    ap.add_argument("--truth", help="sim: frames file with the true calibration, for reporting only")
    ap.add_argument("--fit", choices=("rot", "all"), default="all")
    ap.add_argument("--out", help="write a calibrated copy of the clip here")
    ap.add_argument("--n", type=int, default=100000, help="same-frame fisheye matches sampled")
    ap.add_argument("--n-temporal", type=int, default=100000, help="cross-frame fisheye matches sampled")
    ap.add_argument("--n-oak", type=int, default=50000, help="fisheye<->OAK matches sampled per OAK")
    ap.add_argument("--anchor", nargs="*", default=list(OAKS), help="OAKs whose depth anchors the fit")
    ap.add_argument("--k", type=int, default=2, help="distortion terms fitted (k1..k<k>)")
    ap.add_argument("--floor-z", type=float, default=0.0, help="floor height in base (m)")
    ap.add_argument("--sig-epi-deg", type=float, default=0.3)
    ap.add_argument("--sig-oak-deg", type=float, default=1.0, help="fisheye ray vs OAK-lifted point")
    ap.add_argument("--prior-deg", type=float, default=5.0)
    ap.add_argument("--prior-cm", type=float, default=10.0)
    ap.add_argument("--prior-px", type=float, default=20.0)
    ap.add_argument("--fit-odom-scale", action="store_true", help="also fit one odometry scale (couples with a rig shift)")
    a = ap.parse_args()
    clip = Clip(a.clip, a.frames_file)
    fes = [n for n in FISHEYES if n in clip.meta["cameras"]]
    oaks = [o for o in a.anchor if o in clip.meta["cameras"]]
    cams = {n: clip.camera(n) for n in fes}
    views = clip_views(clip)
    flat = [(n, v) for n in fes for v in views[n]]
    F = len(clip)
    frames = [clip[i] for i in range(F)]
    mounts = {n: frames[0].cams[n].base_from_optical for n in fes}
    drift = max(np.abs(f.cams[n].base_from_optical - mounts[n]).max() for f in frames for n in fes)
    print(f"fisheye mount change over the clip (max abs entry): {drift:.2e}; anchors {oaks}; fit {a.fit}")
    oakT = {o: np.stack([f.cams[o].base_from_optical if o in f.cams else np.full((4, 4), np.nan) for f in frames])
            for o in oaks}
    odom = np.stack([f.odom_from_base for f in frames])
    Ro, po = odom[:, :3, :3], odom[:, :3, 3]

    m = np.load(Path(a.clip) / "matches" / "matches.npz")
    mcams = list(m["cams"])
    rng = np.random.default_rng(0)
    nv = len(flat)
    fe_idx = {n: i for i, n in enumerate(fes)}

    def raw(c_idx, uv):
        """view pixels -> raw fisheye pixels under the clip's (recorded) intrinsics."""
        out = np.zeros_like(uv, dtype=np.float64)
        for c in np.unique(c_idx):
            n, v = flat[c]
            k = c_idx == c
            out[k] = cams[n].project(v.rays(uv[k].astype(np.float64)) @ v.optical_from_view[:3, :3].T)[0]
        return out

    def oak_point(o, f_idx, uv):
        """OAK pixels -> 3D points in that OAK's optical frame from its depth (NaN where invalid)."""
        X = np.full((len(uv), 3), np.nan)
        for f in np.unique(f_idx):
            k = f_idx == f
            fr = frames[int(f)]
            d, cam = fr.depth(o), fr.cams.get(o)
            if d is None or cam is None:
                continue
            u = np.round(uv[k]).astype(int)
            inb = (u[:, 0] >= 0) & (u[:, 0] < d.shape[1]) & (u[:, 1] >= 0) & (u[:, 1] < d.shape[0])
            z = np.full(len(u), np.nan)
            z[inb] = d[u[inb, 1], u[inb, 0]]
            z[~((z > 0.3) & (z < 5))] = np.nan
            K = cam.K
            X[k] = np.stack([(uv[k][:, 0] - K[0, 2]) / K[0, 0], (uv[k][:, 1] - K[1, 2]) / K[1, 1], np.ones(len(u))], 1) * z[:, None]
        return X

    # --- rows
    fe_pair = (m["ca"] < nv) & (m["cb"] < nv)
    sel = np.concatenate([rng.choice(s, min(len(s), 2 * n), replace=False) for s, n in
                          ((np.flatnonzero((m["kind"] == 0) & fe_pair), a.n), (np.flatnonzero((m["kind"] == 3) & fe_pair), a.n_temporal))])
    E = {"fa": m["fa"][sel], "fb": m["fb"][sel], "ia": np.array([fe_idx[flat[c][0]] for c in m["ca"][sel]]),
         "ib": np.array([fe_idx[flat[c][0]] for c in m["cb"][sel]]), "pa": raw(m["ca"][sel], m["uva"][sel]),
         "pb": raw(m["cb"][sel], m["uvb"][sel])}
    L = {"i": [], "o": [], "f": [], "p": [], "X": []}  # fisheye<->OAK lifted
    for j, o in enumerate(oaks):
        oi = mcams.index(o)
        s = np.flatnonzero((m["kind"] == 1) & ((m["ca"] == oi) | (m["cb"] == oi)))
        s = rng.choice(s, min(len(s), 2 * a.n_oak), replace=False)
        sw = m["ca"][s] == oi
        cf, uf = np.where(sw, m["cb"][s], m["ca"][s]), np.where(sw[:, None], m["uvb"][s], m["uva"][s])
        X = oak_point(o, m["fa"][s], np.where(sw[:, None], m["uva"][s], m["uvb"][s]))
        g = np.isfinite(X).all(1)
        L["i"].append(np.array([fe_idx[flat[c][0]] for c in cf[g]], int))
        L["o"].append(np.full(g.sum(), j))
        L["f"].append(m["fa"][s][g])
        L["p"].append(raw(cf[g], uf[g]))
        L["X"].append(X[g])
    L = {k: np.concatenate(v) if v else np.zeros((0,) if k in "iof" else (0, 2 if k == "p" else 3)) for k, v in L.items()}
    O = None  # scene<->wrist with both depths
    if len(oaks) == 2:
        o0, o1 = (mcams.index(o) for o in oaks)
        s = np.flatnonzero((m["kind"] == 2))
        sw = m["ca"][s] == o1
        u0 = np.where(sw[:, None], m["uvb"][s], m["uva"][s])
        u1 = np.where(sw[:, None], m["uva"][s], m["uvb"][s])
        X0, X1 = oak_point(oaks[0], m["fa"][s], u0), oak_point(oaks[1], m["fa"][s], u1)
        g = np.isfinite(X0).all(1) & np.isfinite(X1).all(1)
        O = {"f": m["fa"][s][g], "X0": X0[g], "X1": X1[g]}
    Fl = {"o": [], "f": [], "X": []}  # floor points from OAK depth
    for j, o in enumerate(oaks):
        for f in range(0, F, 3):
            fr = frames[f]
            d, cam = fr.depth(o), fr.cams.get(o)
            if d is None or cam is None:
                continue
            vv, uu = np.mgrid[0:d.shape[0]:12, 0:d.shape[1]:12]
            X = oak_point(o, np.full(vv.size, f), np.stack([uu.ravel(), vv.ravel()], 1).astype(float))
            T = oakT[o][f]
            Pb = X @ T[:3, :3].T + T[:3, 3]
            g = np.isfinite(X).all(1) & (np.abs(Pb[:, 2] - a.floor_z) < 0.15) & (np.hypot(Pb[:, 0], Pb[:, 1]) > 0.8)
            Fl["o"].append(np.full(g.sum(), j))
            Fl["f"].append(np.full(g.sum(), f))
            Fl["X"].append(X[g])
    Fl = {k: np.concatenate(v) if v else np.zeros((0,) if k != "X" else (0, 3)) for k, v in Fl.items()}
    print(f"rows: {len(E['fa'])} fisheye epipolar ({(E['fa'] == E['fb']).sum()} same-frame), {len(L['i'])} OAK-lifted, "
          f"{0 if O is None else len(O['f'])} OAK<->OAK, {len(Fl['o'])} floor")

    # --- parameters
    K = a.k
    NF, NO = 6 + 3 + K, 6
    base = np.array([[c.fx, c.cx, c.cy] for c in cams.values()])
    k0 = np.array([c.k for c in cams.values()])
    Rm = np.stack([mounts[n][:3, :3] for n in fes])
    tm = np.stack([mounts[n][:3, 3] for n in fes])
    nfe = len(fes) * NF
    npar = nfe + len(oaks) * NO + 1
    free = np.ones(npar, bool)
    free[-1] = a.fit_odom_scale
    if a.fit == "rot":
        for i in range(len(fes)):
            free[i * NF + 3:i * NF + 6] = False
        free[nfe:nfe + len(oaks) * NO] = False

    def unpack(x):
        xf = x[:nfe].reshape(len(fes), NF)
        R = np.stack([Rm[i] @ rv(xf[i, :3]) for i in range(len(fes))])
        t = tm + xf[:, 3:6]
        cs = []
        for i, n in enumerate(fes):
            c = cams[n]
            k = k0[i].copy()
            k[:K] += xf[i, 9:9 + K]
            f, cx, cy = base[i] + xf[i, 6:9]
            cs.append(Fisheye(n, c.width, c.height, f, f, cx, cy, k, c.base_from_optical))
        xo = x[nfe:nfe + len(oaks) * NO].reshape(len(oaks), NO)
        dT = np.tile(np.eye(4), (len(oaks), 1, 1))
        for j in range(len(oaks)):
            dT[j, :3, :3], dT[j, :3, 3] = rv(xo[j, :3]), xo[j, 3:6]
        return R, t, cs, dT, np.exp(x[-1])

    def rays(cs, idx, px):
        out = np.zeros((len(px), 3))
        for i in np.unique(idx):
            k = idx == i
            out[k] = cs[i].unproject(px[k])
        return out

    R0o = np.stack([oakT[o][0][:3, :3] for o in oaks]) if oaks else np.zeros((0, 3, 3))

    def oak_base(dT, j, f, X):
        T = oakT[oaks[j]][f] @ dT[j]
        return np.einsum("nij,nj->ni", T[:, :3, :3], X) + T[:, :3, 3]

    se, so = np.sin(np.radians(a.sig_epi_deg)), np.sin(np.radians(a.sig_oak_deg))

    def groups(x, mk):
        """Normalised residual groups on frames where mk(frame) is True."""
        R, t, cs, dT, s = unpack(x)
        out = {}
        k = mk(E["fa"])
        A, B, FA, FB = E["ia"][k], E["ib"][k], E["fa"][k], E["fb"][k]
        ra = np.einsum("nij,nj->ni", Ro[FA] @ R[A], rays(cs, A, E["pa"][k]))
        rb = np.einsum("nij,nj->ni", Ro[FB] @ R[B], rays(cs, B, E["pb"][k]))
        out["epi"] = epi(ra, rb, s * po[FA] + np.einsum("nij,nj->ni", Ro[FA], t[A]),
                         s * po[FB] + np.einsum("nij,nj->ni", Ro[FB], t[B])) / se
        out["epi_same"] = FA == FB
        k = mk(L["f"])
        if k.any():
            I = L["i"][k]
            ray = np.einsum("nij,nj->ni", R[I], rays(cs, I, L["p"][k]))
            P = np.zeros((k.sum(), 3))
            for j in range(len(oaks)):
                kj = L["o"][k] == j
                P[kj] = oak_base(dT, j, L["f"][k][kj], L["X"][k][kj])
            d = P - t[I]
            out["oak"] = np.cross(ray, d / np.linalg.norm(d, axis=1, keepdims=True)) / so
            out["oak_which"] = L["o"][k]
        if O is not None:
            k = mk(O["f"])
            P0, P1 = oak_base(dT, 0, O["f"][k], O["X0"][k]), oak_base(dT, 1, O["f"][k], O["X1"][k])
            sig = 0.01 + 0.02 * (O["X0"][k][:, 2:3] + O["X1"][k][:, 2:3]) / 2
            out["oakoak"] = (P0 - P1) / sig
        k = mk(Fl["f"])
        if k.any():
            z = np.zeros(k.sum())
            for j in range(len(oaks)):
                kj = Fl["o"][k] == j
                z[kj] = oak_base(dT, j, Fl["f"][k][kj], Fl["X"][k][kj])[:, 2] - a.floor_z
            out["floor"] = z / (0.01 + 0.01 * Fl["X"][k][:, 2])
            out["floor_which"] = Fl["o"][k]
        return out

    fit = lambda f: f % 2 == 0  # noqa: E731
    test = lambda f: f % 2 == 1  # noqa: E731
    sig_prior = np.concatenate([np.tile(np.r_[[np.radians(a.prior_deg)] * 3, [a.prior_cm / 100] * 3, [a.prior_px] * 3,
                                              [0.05] * K], len(fes)),
                                np.tile(np.r_[[np.radians(a.prior_deg)] * 3, [a.prior_cm / 100] * 3], len(oaks)), [0.1]])

    def resid(xf):
        x = np.zeros(npar)
        x[free] = xf
        g = groups(x, fit)
        parts = [g["epi"]] + [g[k].ravel() for k in ("oak", "oakoak") if k in g] + ([g["floor"]] if "floor" in g else [])
        # gauge: where the rig sits vs base_link is barely observable (odometry lever arm only), so the mean
        # translation correction over all cameras (OAKs in base frame) is held at zero; relative positions are free
        xf_ = x[:nfe].reshape(len(fes), NF)[:, 3:6]
        xo_ = x[nfe:nfe + len(oaks) * NO].reshape(len(oaks), NO)[:, 3:6]
        shift = np.concatenate([xf_, np.einsum("jik,jk->ji", R0o, xo_)]).mean(0)
        return np.concatenate(parts + [shift / 0.002, (x / sig_prior)[free]])

    # sparsity: which parameters each row touches
    def blocks_fe(i):
        return np.arange(i * NF, (i + 1) * NF)

    def blocks_oak(j):
        return np.arange(nfe + j * NO, nfe + (j + 1) * NO)

    k = fit(E["fa"])
    rows = [np.r_[blocks_fe(i), blocks_fe(j), [npar - 1]] for i, j in zip(E["ia"][k], E["ib"][k])]
    k = fit(L["f"])
    rows += [np.r_[blocks_fe(i), blocks_oak(j)] for i, j in zip(L["i"][k], L["o"][k]) for _ in range(3)]
    if O is not None:
        rows += [np.r_[blocks_oak(0), blocks_oak(1)]] * (3 * fit(O["f"]).sum())
    k = fit(Fl["f"])
    rows += [blocks_oak(j) for j in Fl["o"][k]]
    tcols = np.r_[np.concatenate([blocks_fe(i)[3:6] for i in range(len(fes))]),
                  np.concatenate([blocks_oak(j) for j in range(len(oaks))]) if oaks else []].astype(int)
    rows += [tcols] * 3
    rows += [np.array([p]) for p in range(npar)]
    rows = [r for r in rows]
    prior_rows = [r for r in rows[-npar:] if free[r[0]]]
    rows = rows[:-npar] + prior_rows
    col = np.cumsum(free) - 1
    J = lil_matrix((len(rows), free.sum()), dtype=np.int8)
    for r, cols in enumerate(rows):
        c = col[cols[free[cols]]]
        J[r, c] = 1

    def report(tag, x):
        g = groups(x, test)
        ang = lambda v: np.degrees(np.arcsin(np.clip(np.abs(v), 0, 1)))  # noqa: E731
        e = ang(g["epi"] * se)
        msg = [f"epi same {np.median(e[g['epi_same']]):.3f} / cross {np.median(e[~g['epi_same']]):.3f} deg"]
        if "oak" in g:
            r = ang(np.linalg.norm(g["oak"], axis=1) * so)
            msg += [f"{o} lifted {np.median(r[g['oak_which'] == j]):.2f} deg" for j, o in enumerate(oaks)]
        if "oakoak" in g:
            msg.append(f"OAK<->OAK {np.median(np.linalg.norm(g['oakoak'], axis=1)):.2f} sigma")
        if "floor" in g:
            R, t, cs, dT, s = unpack(x)
            for j, o in enumerate(oaks):
                kk = Fl["o"] == j
                z = np.concatenate([oak_base(dT, j, Fl["f"][kk], Fl["X"][kk])[:, 2]]) - a.floor_z
                msg.append(f"{o} floor median {np.median(z) * 100:+.1f} cm")
        print(f"{tag} (held-out frames): " + ", ".join(msg) + f"; odom scale {np.exp(x[-1]):.3f}")

    x0 = np.zeros(npar)
    report("recorded", x0)
    sol = least_squares(resid, x0[free], jac_sparsity=J, loss="soft_l1", f_scale=1.0, x_scale="jac", max_nfev=200,
                        verbose=1)
    x = np.zeros(npar)
    x[free] = sol.x
    report("fitted  ", x)
    R, t, cs, dT, s = unpack(x)
    gx, gy = np.meshgrid(np.arange(8, 1280, 16), np.arange(8, 800, 16))
    grid = np.stack([gx.ravel(), gy.ravel()], 1).astype(float)
    truth_clip = Clip(a.clip, a.truth) if a.truth else None
    truth = truth_clip[0] if a.truth else None
    if truth is not None:
        truth.camera = truth_clip.camera
    for i, n in enumerate(fes):
        inside = np.arccos(np.clip(cams[n].unproject(grid)[:, 2], -1, 1)) < np.radians(95)
        r0, r1 = cams[n].unproject(grid) @ Rm[i].T, cs[i].unproject(grid) @ R[i].T
        d = np.degrees(np.arccos(np.clip(np.einsum("ni,ni->n", r0, r1), -1, 1)))[inside]
        line = (f"  {n:20s} rot {rot_err(Rm[i], R[i]):.2f} deg, trans {np.round((t[i] - tm[i]) * 100, 1).tolist()} cm, "
                f"f {cs[i].fx:.1f}, c ({cs[i].cx:.1f}, {cs[i].cy:.1f}); ray change median {np.median(d):.2f} deg")
        if truth is not None:
            Tt = truth.cams[n].base_from_optical
            rt = truth.camera(n).unproject(grid) @ Tt[:3, :3].T  # true intrinsics are the clip's meta (sim)
            e0 = np.degrees(np.arccos(np.clip(np.einsum("ni,ni->n", r0, rt), -1, 1)))[inside]
            e1 = np.degrees(np.arccos(np.clip(np.einsum("ni,ni->n", r1, rt), -1, 1)))[inside]
            line += f" | ray err vs truth {np.median(e0):.2f} -> {np.median(e1):.2f} deg"
            line += (f", rot {rot_err(Rm[i], Tt[:3, :3]):.2f} -> {rot_err(R[i], Tt[:3, :3]):.2f} deg, "
                     f"trans {np.linalg.norm(tm[i] - Tt[:3, 3]) * 100:.1f} -> {np.linalg.norm(t[i] - Tt[:3, 3]) * 100:.1f} cm")
        print(line)
    for j, o in enumerate(oaks):
        line = f"  {o:20s} correction rot {rot_err(np.eye(3), dT[j, :3, :3]):.2f} deg, trans {np.round(dT[j, :3, 3] * 100, 1).tolist()} cm"
        if a.truth:
            tc = Clip(a.clip, a.truth)
            e0 = [(rot_err(oakT[o][f][:3, :3], tc[f].cams[o].base_from_optical[:3, :3]),
                   np.linalg.norm(oakT[o][f][:3, 3] - tc[f].cams[o].base_from_optical[:3, 3])) for f in range(0, F, 10)]
            e1 = [(rot_err((oakT[o][f] @ dT[j])[:3, :3], tc[f].cams[o].base_from_optical[:3, :3]),
                   np.linalg.norm((oakT[o][f] @ dT[j])[:3, 3] - tc[f].cams[o].base_from_optical[:3, 3])) for f in range(0, F, 10)]
            line += (f" | vs truth (mean over frames): rot {np.mean([e[0] for e in e0]):.2f} -> {np.mean([e[0] for e in e1]):.2f} deg, "
                     f"trans {np.mean([e[1] for e in e0]) * 100:.1f} -> {np.mean([e[1] for e in e1]) * 100:.1f} cm")
        print(line)

    if a.out:
        src, dst = Path(a.clip).resolve(), Path(a.out)
        dst.mkdir(parents=True, exist_ok=True)
        for d in ("images", "depth", "chair_mask"):
            if (src / d).exists() and not (dst / d).exists():
                (dst / d).symlink_to(src / d)
        meta = json.loads((src / "meta.json").read_text())
        fix = {}
        for i, n in enumerate(fes):
            meta["cameras"][n].update(fx=cs[i].fx, fy=cs[i].fy, cx=cs[i].cx, cy=cs[i].cy, k=cs[i].k.tolist())
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = R[i], t[i]
            fix[n] = ("set", T)
        for j, o in enumerate(oaks):
            fix[o] = ("right", dT[j])
        for n, (how, T) in fix.items():
            mc = meta["cameras"][n]
            if "base_from_optical" in mc:
                mc["base_from_optical"] = (T if how == "set" else np.array(mc["base_from_optical"]) @ T).tolist()
        meta["source"]["calib_rig"] = {"from": str(src), "args": vars(a), "odom_scale_fitted": s}
        (dst / "meta.json").write_text(json.dumps(meta, indent=1))
        with open(src / a.frames_file) as fi, open(dst / "frames.jsonl", "w") as fo:
            for line in fi:
                r = json.loads(line)
                for n, (how, T) in fix.items():
                    if n in r["cams"]:
                        r["cams"][n]["base_from_optical"] = (T if how == "set" else np.array(r["cams"][n]["base_from_optical"]) @ T).tolist()
                fo.write(json.dumps(r) + "\n")
        print("wrote", dst, f"(odometry not rescaled; fitted scale {s:.3f})")


if __name__ == "__main__":
    main()
