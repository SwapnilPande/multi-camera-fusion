#!/usr/bin/env python3
"""Approach C: depth-prior bundle adjustment over the whole clip (mcf/bundle.py).

  python scripts/match_clip.py CLIP --model M [--perturbed]          (GPU; writes CLIP/matches/matches.npz)
  python scripts/run_c.py CLIP --model M [--perturbed] [--holdout scene_camera]

Initialises from approach A's output if present (CLIP/out/A_<model>[_pert][_wob][_no-x]: scale params, OAK poses,
fisheye_T.json), else from the raw prediction; poses from odometry. Writes CLIP/out/C_<model>[_tags]/<i>.npz with
`views` (V,H,W) float16 corrected z-depth, `view_T` (V,4,4) base_from_optical, `oak_T_<oak>`, `world_from_base`,
`params` (V,3); plus summary.json (odom scale, fisheye corrections, OAK corrections, residual stats).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcf.bundle import (Corr, Epi, FloorObs, Odom, Problem, Rig, Sigmas, State, cam_T, linearize, log_grad,  # noqa: E402
                        make_anchors, make_floor, make_overlaps, norm_xy, rays, residual_stats, solve)
from mcf.dataset import FISHEYES, OAKS, Clip  # noqa: E402
from mcf.views import clip_views  # noqa: E402
from run_a import clip_floor  # noqa: E402


def setup(clip_dir, model, perturbed, holdout=(), frames_slice=None):
    """Clip, frame indices, flat view list, Rig, OAK names, fisheye names, approach-A init dir (or None)."""
    clip = Clip(clip_dir, "frames_wobble.jsonl" if perturbed else "frames.jsonl")
    pred_dir = Path(clip_dir) / "pred" / model
    frames = sorted(int(p.stem) for p in pred_dir.glob("*.npz"))
    if frames_slice:
        frames = frames[slice(*[int(x) if x else None for x in frames_slice.split(":")])]
    f0 = clip[frames[0]]
    fes = [n for n in FISHEYES if n in f0.cams]
    views = clip_views(clip)  # nominal layout, as pred/ and matches.npz
    flat = [(n, v) for n in fes for v in views[n]]
    oaks = [o for o in OAKS if o in f0.cams and o not in holdout]
    cams = [v for _, v in flat] + [f0.cams[o] for o in oaks]
    rig = Rig(np.array([[c.K[0, 0], c.K[1, 1], c.K[0, 2], c.K[1, 2]] for c in cams]),
              np.array([[c.width, c.height] for c in cams]), np.array([fes.index(n) for n, _ in flat]),
              np.stack([v.optical_from_view[:3, :3] for _, v in flat]))
    tags = "_pert" if perturbed else ""
    hold = "".join(f"_no-{h.split('_')[0]}" for h in holdout)
    init = next((d for d in [Path(clip_dir) / "out" / f"A_{model}{tags}{w}{hold}" for w in ("_wob_fe", "_wob", "")]
                 if (d / f"{frames[-1]:06d}.npz").exists()), None)
    return clip, frames, flat, rig, oaks, fes, init


def odometry(clip, frames, perturbed):
    """odom_from_base per frame; perturbed sim clips use their noisy wheel odometry (odom_noisy) as the robot would."""
    key = "odom_noisy" if perturbed and all("odom_noisy" in clip.records[i] for i in frames) else "odom_from_base"
    return np.stack([np.array(clip.records[i][key]) for i in frames])


def init_state(clip, frames, flat, rig, oaks, fes, init, perturbed=False):
    """(initial State, reference State = recorded mounts / OAK poses used as prior centres)."""
    recs = [clip[i] for i in frames]
    O = odometry(clip, frames, perturbed)
    W = np.linalg.inv(O[0]) @ O
    fe = np.stack([recs[0].cams[n].base_from_optical for n in fes])
    oak = np.stack([[f.cams[o].base_from_optical for o in oaks] for f in recs]).reshape(len(frames), len(oaks), 4, 4)
    ref = State(W, fe, oak, np.zeros((len(frames), rig.V, 3)))
    st = ref.copy()
    if init is not None:
        if (init / "fisheye_T.json").exists():
            T = json.loads((init / "fisheye_T.json").read_text())
            st.fe = np.stack([np.array(T[n]) if n in T else st.fe[j] for j, n in enumerate(fes)])
        for k, i in enumerate(frames):
            r = np.load(init / f"{i:06d}.npz")
            st.s[k] = r["params"]
            for j, o in enumerate(oaks):
                if f"oak_T_{o}" in r:
                    st.oak[k, j] = r[f"oak_T_{o}"]
    return st, ref


def chair_masks(clip_root, flat, oaks):
    """{image index: bool mask of chair pixels} from chair_mask/<cam>.png, or {} when the clip has none."""
    d = Path(clip_root) / "chair_mask"
    if not d.exists():
        return {}
    k = np.ones((9, 9), np.uint8)
    raw = {p.stem: cv2.dilate(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE), k) > 0 for p in d.glob("*.png")}
    out = {c: v.sample(raw[n].astype(np.uint8), cv2.INTER_NEAREST) > 0 for c, (n, v) in enumerate(flat) if n in raw}
    out.update({len(flat) + j: raw[o] for j, o in enumerate(oaks) if o in raw})
    return out


def load_pred(clip, model, i):
    return np.load(clip.root / "pred" / model / f"{i:06d}.npz")["views"].astype(np.float32)


def load_matches(clip, model, frames, flat, rig, oaks, sg, st, gate_px=40.0, max_matches=None, max_epi=0,
                 same_frame_px=True):
    """CLIP/matches/matches.npz -> (Corr rows (source = the side with depth; OAK sensor depth preferred), Epi rows
    for same-frame matches or None). same_frame_px=False: same-frame Corr rows keep only their depth term (the
    depth-free Epi rows carry their geometry)."""
    p = clip.root / "matches" / "matches.npz"
    if not p.exists():
        print("no matches at", p)
        return None, None
    m = np.load(p)
    names = [v.name for _, v in flat] + oaks
    cmap = np.array([names.index(n) if n in names else -1 for n in m["cams"]])
    fmap = {i: k for k, i in enumerate(frames)}
    fa = np.array([fmap.get(i, -1) for i in m["fa"]])
    fb = np.array([fmap.get(i, -1) for i in m["fb"]])
    ca, cb = cmap[m["ca"]], cmap[m["cb"]]
    keep = (fa >= 0) & (fb >= 0) & (ca >= 0) & (cb >= 0)
    epi = make_epi(rig, st, sg, fa, ca, cb, m["uva"], m["uvb"], keep & (fa == fb), max_epi) if max_epi else None
    if max_matches and keep.sum() > max_matches:  # uniform subsample (memory)
        keep[np.random.default_rng(0).permutation(np.nonzero(keep)[0])[max_matches:]] = False
    fa, fb, ca, cb, uva, uvb = fa[keep], fb[keep], ca[keep], cb[keep], m["uva"][keep], m["uvb"][keep]
    # depth at both ends
    da, db = np.zeros(len(fa)), np.zeros(len(fa))
    for k, i in enumerate(frames):
        pred, fr = load_pred(clip, model, i), clip[i]
        dep = [fr.depth(o) for o in oaks]
        for f_, c_, uv, out in ((fa, ca, uva, da), (fb, cb, uvb, db)):
            for c in np.unique(c_[f_ == k]):
                sel = (f_ == k) & (c_ == c)
                img = pred[c] if c < rig.V else dep[c - rig.V]
                if img is None:
                    continue
                h, w = img.shape
                u = np.clip(np.round(uv[sel, 0]).astype(int), 0, w - 1)
                v = np.clip(np.round(uv[sel, 1]).astype(int), 0, h - 1)
                out[sel] = img[v, u]
    ok_a = (da > 0.3) & (da < 20) & ((ca < rig.V) | (da < 6))
    ok_b = (db > 0.3) & (db < 20) & ((cb < rig.V) | (db < 6))
    swap = (~ok_a & ok_b) | ((cb >= rig.V) & ok_b & (ca < rig.V))  # lift from the side with (metric) depth
    fa, fb = np.where(swap, fb, fa), np.where(swap, fa, fb)
    ca, cb = np.where(swap, cb, ca), np.where(swap, ca, cb)
    uva, uvb = np.where(swap[:, None], uvb, uva), np.where(swap[:, None], uva, uvb)
    da, db = np.where(swap, db, da), np.where(swap, da, db)
    db = np.where((db > 0.3) & (db < 20), db, 0.0)
    good = (da > 0.3) & (da < 20)
    n = len(fa)
    c = Corr(fa, ca, rays(rig, ca, uva), da, norm_xy(rig, ca, uva), fb, cb, uvb.astype(float), db,
             norm_xy(rig, cb, uvb), np.full(n, 1 / sg.px), np.full(n, 1 / sg.logd), np.zeros((n, 2))).select(good)
    r = linearize(st, Problem(rig, st, matches=c, sg=sg), jac=False)[0][:3 * len(c)].reshape(-1, 3)
    inl = np.linalg.norm(r[:, :2], axis=1) * sg.px < gate_px
    print(f"matches: {len(m['fa'])} stored, {len(c)} with depth, {inl.sum()} within {gate_px:.0f} px at init")
    c = c.select(inl)
    if epi is not None and not same_frame_px:
        c.wpx = np.where(c.fa == c.fb, 0.0, c.wpx)
    return c, epi


def make_epi(rig, st, sg, f, ca, cb, uva, uvb, sel, n_max, gate_rad=0.05):
    """Same-frame matches -> depth-free epipolar rows (unit rays), subsampled, gated at the initial state."""
    idx = np.nonzero(sel)[0]
    if len(idx) > n_max:
        idx = np.sort(np.random.default_rng(1).choice(idx, n_max, replace=False))
    unit = lambda c, uv: (lambda r: r / np.linalg.norm(r, axis=1, keepdims=True))(rays(rig, c, uv.astype(float)))
    e = Epi(f[idx], ca[idx], cb[idx], unit(ca[idx], uva[idx]), unit(cb[idx], uvb[idx]), np.full(len(idx), 1 / sg.epi))
    r = linearize(st, Problem(rig, st, epi=e, sg=sg), jac=False)[0][:len(e)] * sg.epi
    print(f"epipolar: {sel.sum()} same-frame matches, {len(e)} sampled, {(np.abs(r) < gate_rad).sum()} within "
          f"{np.degrees(gate_rad):.1f} deg at init")
    return e.select(np.abs(r) < gate_rad)


def build_obs(clip, model, frames, rig, oaks, st, plane, sg, n_anchor, n_overlap, chair):
    anchors, floor, overlaps = [], [], []
    for k, i in enumerate(frames):
        pred, fr = load_pred(clip, model, i), clip[i]
        valid = pred > 0.05
        for c in range(rig.V):
            if c in chair:
                valid[c] &= ~chair[c]
        for j, o in enumerate(oaks):
            z = fr.depth(o)
            if z is None:
                continue
            if rig.V + j in chair:
                z = np.where(chair[rig.V + j], 0, z)
            a = make_anchors(rig, st, k, j, z, pred, valid, sg.anchor, n_max=n_anchor)
            if a is not None:
                anchors.append(a)
            if plane is not None:
                floor.append(make_floor(rig, st, k, rig.V + j, z, (z > 0.1) & (z < 6), plane, sg.floor, step=8))
        if plane is not None:
            floor += [make_floor(rig, st, k, c, pred[c], valid[c], plane, sg.floor) for c in range(rig.V)]
        if n_overlap:
            overlaps.append(make_overlaps(rig, st, k, pred, valid, sg.overlap, n_max=n_overlap))
    floor, overlaps = [f for f in floor if f is not None], [o for o in overlaps if o is not None]
    return ((Corr.cat(anchors) if anchors else None), (FloorObs.cat(floor) if floor else None),
            (Corr.cat(overlaps) if overlaps else None))


def calib_gate(st, ref, pb, min_oak=5000, max_epi_out=0.15, max_rot=3.0, max_trans=0.08):
    """Accept --calib mounts only with enough OAK-lifted matches, a clean epipolar fit and plausible corrections."""
    res = residual_stats(st, pb)
    n_oak = res.get("match", {}).get("n", 0)
    epi_out = res.get("epi", {}).get("outlier_frac", 1.0)
    C = st.fe @ np.linalg.inv(ref.fe)
    rot = max(rot_deg(c[:3, :3]) for c in C)
    trans = float(np.max(np.linalg.norm(st.fe[:, :3, 3] - ref.fe[:, :3, 3], axis=1)))
    why = [w for w, bad in ((f"{n_oak} OAK-lifted matches < {min_oak}", n_oak < min_oak),
                            (f"epipolar outlier fraction {epi_out:.2f} > {max_epi_out}", epi_out > max_epi_out),
                            (f"rotation correction {rot:.2f} deg > {max_rot}", rot > max_rot),
                            (f"translation correction {trans * 100:.1f} cm > {max_trans * 100:.0f}", trans > max_trans)) if bad]
    return {"accepted": not why, "why": why, "oak_matches": n_oak, "epi_outlier_frac": epi_out,
            "max_rot_deg": rot, "max_trans_m": trans}


def gyro_dyaw(clip, frames):
    recs = [clip.records[i] for i in frames]
    if not all(r.get("imu") and r["imu"].get("gyro") for r in recs):
        return None
    g = np.array([r["imu"]["gyro"][2] for r in recs])
    t = np.array([r["t"] for r in recs])
    return 0.5 * (g[1:] + g[:-1]) * np.diff(t)


def rot_deg(R):
    return float(np.degrees(np.linalg.norm(Rotation.from_matrix(R).as_rotvec())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--model", required=True)
    ap.add_argument("--holdout", action="append", default=[], help="OAK not used at all (for scoring)")
    ap.add_argument("--perturbed", action="store_true", help="sim: use frames_wobble.jsonl (perturbed poses)")
    ap.add_argument("--frames", default=None, help="slice a:b:c")
    ap.add_argument("--no-init", action="store_true", help="ignore approach A's output")
    ap.add_argument("--no-matches", action="store_true", help="ablation: OAK anchors, floor, odom and priors only")
    ap.add_argument("--no-gyro", action="store_true")
    ap.add_argument("--outer", type=int, default=3, help="re-assign anchors/floor this many times")
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--anchors-per-frame", type=int, default=3000)
    ap.add_argument("--overlaps-per-frame", type=int, default=3000, help="dense cross-fisheye depth rows (0 = off)")
    ap.add_argument("--max-matches", type=int, default=400000)
    ap.add_argument("--max-epi", type=int, default=300000, help="depth-free same-frame epipolar rows (0 = off)")
    ap.add_argument("--same-frame-px", action="store_true", help="keep the depth-lifted reprojection of same-frame matches")
    ap.add_argument("--fe-trans", action="store_true", help="also refine fisheye mount translations")
    ap.add_argument("--prior-rows", type=float, default=Sigmas.prior_rows, help="mount prior row normalisation (0 = off)")
    ap.add_argument("--tag", default="", help="suffix for the output dir")
    ap.add_argument("--calib", action="store_true", help="geometric calibration stage: mounts (with translation), OAK "
                    "wobble and poses from epipolar rows, OAK-depth-lifted matches and odometry only (no mono-depth rows); "
                    "mounts kept only if calib_gate accepts (else recorded)")
    ap.add_argument("--mounts-from", default=None, help="METHOD under CLIP/out (e.g. a --calib run): take its fisheye "
                    "mounts (view_T of its first frame) and OAK poses and hold them")
    ap.add_argument("--gate-px", type=float, default=40.0, help="drop matches off by more than this at the initial state")
    a = ap.parse_args()
    t0 = time.time()
    sg = Sigmas(prior_rows=a.prior_rows)
    clip, frames, flat, rig, oaks, fes, init = setup(a.clip, a.model, a.perturbed, a.holdout, a.frames)
    if a.no_init:
        init = None
    print(f"{len(frames)} frames, {rig.V} views, OAKs {oaks}; init from {init}")
    st, ref = init_state(clip, frames, flat, rig, oaks, fes, init, a.perturbed)
    chair = chair_masks(clip.root, flat, oaks)  # dense terms skip the chair body (matches already do)
    if a.mounts_from:
        vt = np.load(sorted((Path(a.clip) / "out" / a.mounts_from).glob("[0-9]*.npz"))[0])["view_T"]
        for j in range(len(fes)):
            k = int(np.nonzero(rig.fe_of == j)[0][0])
            st.fe[j] = ref.fe[j] = vt[k] @ np.linalg.inv(flat[k][1].optical_from_view)
        src = Path(a.clip) / "out" / a.mounts_from
        for k, i in enumerate(frames):
            z = np.load(src / f"{i:06d}.npz")
            for j, o in enumerate(oaks):
                st.oak[k, j] = ref.oak[k, j] = z[f"oak_T_{o}"]
        print("mounts and OAK poses from", a.mounts_from, "(held)")
    plane = clip_floor(clip, frames[::max(1, len(frames) // 30)], oaks)
    print("floor:", None if plane is None else (plane[0].round(3), round(float(plane[1]), 3)))
    pb = Problem(rig, ref, plane=plane, sg=sg, fe_trans=a.fe_trans, hold_mounts=bool(a.mounts_from), odom=Odom(odometry(clip, frames, a.perturbed),
                                                         None if a.no_gyro else gyro_dyaw(clip, frames)))
    if a.calib:
        pb.fe_trans, pb.plane = True, None
    if not a.no_matches:
        pb.matches, pb.epi = load_matches(clip, a.model, frames, flat, rig, oaks, sg, st, a.gate_px, a.max_matches,
                                          a.max_epi, a.same_frame_px)
    if a.calib and pb.matches is not None:
        pb.matches = pb.matches.select(pb.matches.ca >= rig.V)  # OAK sensor depth only
        print(f"calib: {len(pb.matches)} OAK-lifted matches")
    for it in range(a.outer):
        if a.calib:
            st = solve(st, pb, iters=a.iters)
            continue
        pb.anchors, pb.floor, pb.overlaps = build_obs(clip, a.model, frames, rig, oaks, st, plane, sg,
                                                      a.anchors_per_frame // max(1, len(oaks)), a.overlaps_per_frame, chair)
        print(f"outer {it}: {0 if pb.anchors is None else len(pb.anchors)} anchors, "
              f"{0 if pb.overlaps is None else len(pb.overlaps)} overlaps, "
              f"{0 if pb.floor is None else len(pb.floor.f)} floor points", flush=True)
        st = solve(st, pb, iters=a.iters)
        print(f"  odom scale {np.exp(st.k):.4f}, mean OAK correction "
              f"{np.mean([rot_deg(st.oak[k, j, :3, :3] @ ref.oak[k, j, :3, :3].T) for k in range(len(frames)) for j in range(len(oaks))] or [0]):.2f} deg", flush=True)

    gate = calib_gate(st, ref, pb) if a.calib else None
    if gate is not None and not gate["accepted"]:
        gate["proposed"] = {n: {"rot_deg": round(rot_deg(st.fe[j, :3, :3] @ ref.fe[j, :3, :3].T), 2),
                                "trans_cm": ((st.fe[j, :3, 3] - ref.fe[j, :3, 3]) * 100).round(1).tolist()}
                            for j, n in enumerate(fes)}
        st.fe = ref.fe.copy()
        print("calib gate REJECTED, recorded mounts kept:", gate["why"], "proposed:", gate["proposed"])
    elif gate is not None:
        print("calib gate accepted:", {k: v for k, v in gate.items() if k != "why"})
    tags = "".join(["_pert" if a.perturbed else "", "_calib" if a.calib else "", "_nomatch" if a.no_matches else "", "_noov" if not a.overlaps_per_frame else "", "_noepi" if not a.max_epi else "", "_noinit" if a.no_init else "",
                    "".join(f"_no-{h.split('_')[0]}" for h in a.holdout), a.tag])
    out = Path(a.clip) / "out" / f"C_{a.model}{tags}"
    out.mkdir(parents=True, exist_ok=True)
    V = rig.V
    for k, i in enumerate(frames):
        pred = load_pred(clip, a.model, i)
        h, w = pred.shape[1:]
        v, u = np.mgrid[0:h, 0:w]
        R, t = cam_T(st, rig, np.full(V, k), np.arange(V))
        view_T = np.tile(np.eye(4), (V, 1, 1))
        view_T[:, :3, :3], view_T[:, :3, 3] = R, t
        fixed = []
        for c in range(V):
            x, y = 2 * u / (rig.size[c, 0] - 1) - 1, 2 * v / (rig.size[c, 1] - 1) - 1
            fixed.append(pred[c] * np.exp(st.s[k, c, 0] + st.s[k, c, 1] * x + st.s[k, c, 2] * y))
        np.savez_compressed(out / f"{i:06d}.npz", views=np.stack(fixed).astype(np.float16), view_T=view_T, params=st.s[k],
                 world_from_base=st.W[k], **{f"oak_T_{o}": st.oak[k, j] for j, o in enumerate(oaks)})
    fe_corr = {}
    for j, n in enumerate(fes):
        C = st.fe[j] @ np.linalg.inv(ref.fe[j])
        fe_corr[n] = {"rot_deg": rot_deg(C[:3, :3]), "rotvec_deg": np.degrees(Rotation.from_matrix(C[:3, :3]).as_rotvec()).round(3).tolist(),
                      "trans_m": (st.fe[j, :3, 3] - ref.fe[j, :3, 3]).round(4).tolist()}
    summary = {"odom_scale": float(np.exp(st.k)), "frames": len(frames), "init": str(init),
               "fisheye_corrections": fe_corr,
               "oak_corrections_deg": {o: [rot_deg(st.oak[k, j, :3, :3] @ ref.oak[k, j, :3, :3].T) for k in range(len(frames))]
                                       for j, o in enumerate(oaks)},
               "residuals": residual_stats(st, pb), "sigmas": vars(sg), "seconds": time.time() - t0, "calib_gate": gate}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"odom scale {summary['odom_scale']:.4f}; fisheye corrections (deg) "
          f"{ {n: round(c['rot_deg'], 2) for n, c in fe_corr.items()} }; {summary['seconds']:.0f} s -> {out}")


if __name__ == "__main__":
    main()
