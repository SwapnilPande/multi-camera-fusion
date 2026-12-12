#!/usr/bin/env python3
"""Approach T: triangulate feature matches into sparse metric points per view, then densify the mono depth.

  python scripts/run_t.py CLIP --model M [--perturbed] [--holdout scene_camera] [--densify lin field ...]
                          [--calib rot|none] [--mounts-from METHOD] [--no-temporal] [--oak-dense 8] [--reuse-sparse]
                          [--stereo NAME [--stereo-step 8] [--stereo-sig 0.05] [--stereo-rescale]
                           [--stereo-direct [--stereo-fine 8]]]

Fisheye mounts: --calib rot (default) re-fits each fisheye's rotation from same-frame cross-fisheye and fisheye<->OAK
matches; --mounts-from takes another method's view_T. Calibration error vs the true mounts is logged when the clip
has them (report only). Tags: _nocal, _m<METHOD minus model>, _notemp, _no-<oak>, _od<step>,
_st<NAME>[r]<step>[s<sig>] (r: per-pair rescaled; dense stereo depth CLIP/stereo/NAME from scripts/run_stereo.py as anchor points on a grid),
_sd[f<sigma>] (--stereo-direct: output the stereo depth itself where confident, the densified field elsewhere,
optionally bent toward the stereo depth first with --stereo-fine).

Needs CLIP/pred/<model>/ (scripts/predict_clip.py) and CLIP/matches/matches.npz (scripts/match_clip.py).
Sparse points (mcf/tri.py) -> CLIP/sparse/T<tags>.npz (k = frame, c = view index, u, v, z view z-depth, sig log-depth
sigma, src 0 cross / 1 oak / 2 temporal, n merged observations, Tcam the cameras used) + T<tags>.json (counts,
calibration, odometry scale vs PnP; accuracy vs GT on sim).
Densifiers (each -> CLIP/out/T_<variant>_<model><tags>/<i>.npz in the shared format):
  lin    per view log-scale a + b x + c y fitted to the sparse points (ridge prior toward the frame's scale)
  quad   same with quadratic terms
  field  lin + kernel-regressed residual field
Sparse-to-dense with MapAnything (sparse points as per-view sensor depth): scripts/run_bm.py CLIP --t-sparse
CLIP/sparse/T<tags>.npz (approach BM's runner) reads the sparse file directly.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import view_gt  # noqa: E402
from run_stereo import load_stereo  # noqa: E402

from mcf.dataset import FISHEYES, OAKS, Clip  # noqa: E402
from mcf.tri import (SRC, Gates, apply_view, build_sparse, calib_rows, calibrate_rig, fit_view, kvec,  # noqa: E402
                     merge, oak_grid_points, residual_field, spread_to_siblings)
from mcf.stereo import fine_field  # noqa: E402
from mcf.views import clip_views, posed  # noqa: E402


def odom_of(rec):
    return np.array(rec.get("odom_noisy") or rec["odom_from_base"])


def chair_masks(root, flat, oaks, dilate=9):
    md = Path(root) / "chair_mask"
    if not md.is_dir():
        return None
    k = np.ones((dilate, dilate), np.uint8)
    raw = {p.stem: cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) > 0 for p in md.glob("*.png")}
    out = []
    for n, v in flat:
        m = v.sample(raw[n].astype(np.uint8), cv2.INTER_NEAREST) if n in raw else np.zeros(v.valid.shape, np.uint8)
        out.append(cv2.dilate(m, k) > 0)
    for o in oaks:
        out.append(cv2.dilate(raw[o].astype(np.uint8), k) > 0 if o in raw else None)
    return out


def mount_errors(root, f, fes, Cfe):
    """Report only (never fed back): fisheye mount rotation error (deg) and translation error (cm) vs the true mounts
    (frames.jsonl), as recorded and after self-calibration; 'rel' = after removing the rig's mean rotation."""
    truth = Clip(root)[f.i]
    from scipy.spatial.transform import Rotation
    out = {}
    for tag, C in (("recorded", np.tile(np.eye(4), (len(fes), 1, 1))), ("calibrated", Cfe)):
        Ts = [C[j] @ f.cams[n].base_from_optical for j, n in enumerate(fes)]
        rv = np.array([Rotation.from_matrix(T[:3, :3] @ truth.cams[n].base_from_optical[:3, :3].T).as_rotvec()
                       for T, n in zip(Ts, fes)])
        out[tag] = {"rot_deg": np.degrees(np.linalg.norm(rv, axis=1)).round(3).tolist(),
                    "rot_rel_deg": np.degrees(np.linalg.norm(rv - rv.mean(0), axis=1)).round(3).tolist(),
                    "trans_cm": [round(100 * float(np.linalg.norm(T[:3, 3] - truth.cams[n].base_from_optical[:3, 3])), 2)
                                 for T, n in zip(Ts, fes)]}
    return out


def load_matches(root, names, frames, chair, sizes):
    m = np.load(Path(root) / "matches" / "matches.npz")
    cmap = np.array([names.index(str(n)) if str(n) in names else -1 for n in m["cams"]])
    fmap = {i: k for k, i in enumerate(frames)}
    out = {"fa": np.array([fmap.get(int(i), -1) for i in m["fa"]]), "fb": np.array([fmap.get(int(i), -1) for i in m["fb"]]),
           "ca": cmap[m["ca"]], "cb": cmap[m["cb"]], "uva": m["uva"], "uvb": m["uvb"], "conf": m["conf"]}
    keep = (out["fa"] >= 0) & (out["fb"] >= 0) & (out["ca"] >= 0) & (out["cb"] >= 0)
    n0 = int(keep.sum())
    if chair is not None:
        for c_, uv in (("ca", "uva"), ("cb", "uvb")):
            for c in np.unique(out[c_][keep]):
                if chair[c] is None:
                    continue
                s = keep & (out[c_] == c)
                w, h = sizes[c]
                u = np.clip(np.round(out[uv][s, 0]).astype(int), 0, w - 1)
                v = np.clip(np.round(out[uv][s, 1]).astype(int), 0, h - 1)
                keep[np.nonzero(s)[0][chair[c][v, u]]] = False
    print(f"matches: {len(m['fa'])} stored, {n0} usable cameras/frames, {int(keep.sum())} off the chair")
    return {k: v[keep] for k, v in out.items()}


def gt_accuracy(root, frames, flat, sp):
    """Sparse points vs ground truth z in their view (sim): counts per frame, |rel err| by source and range."""
    truth = Clip(root)
    err, zs, src = [], [], []
    per_frame = {}
    for k, i in enumerate(frames):
        f = truth[i]
        sel = sp["k"] == k
        per_frame[int(i)] = int(sel.sum())
        if not all(f.gt(n) is not None for n in {n for n, _ in flat}):
            continue
        gts = {}
        for c in np.unique(sp["c"][sel]):
            n, v = flat[c]
            if n not in gts:
                gts[n] = f.gt(n)
            g = view_gt(v, gts[n])
            s = sel & (sp["c"] == c)
            u = np.clip(np.round(sp["u"][s]).astype(int), 0, g.shape[1] - 1)
            vv = np.clip(np.round(sp["v"][s]).astype(int), 0, g.shape[0] - 1)
            zg = g[vv, u]
            ok = zg > 0.05
            err.append(sp["z"][s][ok] / zg[ok] - 1)
            zs.append(zg[ok])
            src.append(sp["src"][s][ok])
    res = {"points_per_frame": per_frame,
           "points_per_frame_mean": float(np.mean(list(per_frame.values()))) if per_frame else 0}
    if not err:
        return res
    err, zs, src = np.abs(np.concatenate(err)), np.concatenate(zs), np.concatenate(src)

    def summ(e):
        return {"n": int(len(e)), "med_abs_rel": float(np.median(e)) if len(e) else None,
                "p90_abs_rel": float(np.quantile(e, 0.9)) if len(e) else None,
                "within5": float(np.mean(e < 0.05)) if len(e) else None,
                "within10": float(np.mean(e < 0.10)) if len(e) else None}
    res["gt_frames"] = "fisheye GT frames only"
    res["all"] = summ(err)
    res["by_src"] = {s: summ(err[src == v]) for s, v in SRC.items()}
    edges = [0, 1, 2, 4, 8, 100]
    res["by_range"] = {f"{a}-{b}m": summ(err[(zs >= a) & (zs < b)]) for a, b in zip(edges[:-1], edges[1:])}
    return res


def densify_fit(pred, valid, sp, k, variant, prev_a0, **kw):
    V = len(pred)
    sel = sp["k"] == k
    # frame-pooled log scale (weighted median over all views) = prior centre
    lr, wt = [], []
    for c in range(V):
        s = sel & (sp["c"] == c)
        if not s.any():
            continue
        h, w = pred[c].shape
        u = np.clip(np.round(sp["u"][s]).astype(int), 0, w - 1)
        v = np.clip(np.round(sp["v"][s]).astype(int), 0, h - 1)
        d = pred[c][v, u]
        ok = valid[c][v, u] & (d > 0.05)
        lr.append(np.log(sp["z"][s][ok] / d[ok]))
        wt.append(1 / sp["sig"][s][ok] ** 2)
    if lr:
        lr, wt = np.concatenate(lr), np.concatenate(wt)
        o = np.argsort(lr)
        cw = np.cumsum(wt[o])
        a0 = float(lr[o][np.searchsorted(cw, cw[-1] / 2)])
    else:
        a0 = prev_a0
    out, params = [], []
    for c in range(V):
        s = sel & (sp["c"] == c)
        p, (u, v, r, w) = fit_view(pred[c], valid[c], sp["u"][s], sp["v"][s], sp["z"][s], sp["sig"][s], a0,
                                   quad=variant == "quad", **kw)
        keep = w > 0
        field = residual_field(pred[c].shape, u[keep], v[keep], r[keep], w[keep]) if variant == "field" and keep.any() else None
        d = apply_view(pred[c], p, field)
        d[~valid[c]] = 0
        out.append(d)
        params.append(p[:3])
    return out, np.array(params), a0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--model", required=True, help="mono depth under CLIP/pred (fit densifiers)")
    ap.add_argument("--perturbed", action="store_true", help="sim: frames_wobble.jsonl (perturbed poses)")
    ap.add_argument("--holdout", action="append", default=[], help="OAK not used (for scoring)")
    ap.add_argument("--densify", nargs="*", default=["lin", "field"], choices=["lin", "quad", "field"])
    ap.add_argument("--no-temporal", action="store_true")
    ap.add_argument("--calib", default="rot", choices=["none", "rot", "full"],
                    help="self-calibrate fisheye mounts from matches: rotations (default), or rotations + translations "
                         "(not recommended: two-view rows cannot see baseline lengths)")
    ap.add_argument("--mounts-from", default=None,
                    help="start from another method's refined fisheye mounts: its CLIP/out/<METHOD>/<frame>.npz view_T")
    ap.add_argument("--oak-dense", type=int, default=0, metavar="STEP",
                    help="also use the anchor OAKs' sensor depth on a STEP px grid as sparse points (not just at matches)")
    ap.add_argument("--stereo", default=None, metavar="NAME",
                    help="dense stereo depth CLIP/stereo/NAME (scripts/run_stereo.py) as anchor points")
    ap.add_argument("--stereo-step", type=int, default=8, help="grid step (px) of the stereo anchors (0: none, for --stereo-direct alone)")
    ap.add_argument("--stereo-sig", type=float, default=0.05, help="max log-depth sigma of a stereo pixel to use")
    ap.add_argument("--stereo-rescale", action="store_true",
                    help="apply the stereo's per fisheye-pair scales (run_stereo.py --scales -> scales.json)")
    ap.add_argument("--stereo-direct", action="store_true",
                    help="output stereo depth where confident (sigma < --stereo-sig), the densified field elsewhere")
    ap.add_argument("--stereo-fine", type=float, default=0, metavar="SIGMA",
                    help="with --stereo-direct: first bend the field toward nearby stereo depth (normalized Gaussian "
                         "convolution of the log residual, SIGMA px), so it meets the stereo pixels without a step")
    ap.add_argument("--frames", default=None, help="slice a:b:c")
    ap.add_argument("--reuse-sparse", action="store_true", help="load CLIP/sparse/T<tags>.npz instead of rebuilding")
    a = ap.parse_args()
    root = Path(a.clip)
    clip = Clip(root, "frames_wobble.jsonl" if a.perturbed else "frames.jsonl")
    frames = sorted(int(p.stem) for p in (root / "pred" / a.model).glob("*.npz"))
    if a.frames:
        frames = frames[slice(*[int(x) if x else None for x in a.frames.split(":")])]
    f0 = clip[frames[0]]
    views = clip_views(clip)
    fes = [n for n in FISHEYES if n in views]
    flat = [(n, v) for n in fes for v in views[n]]
    oaks = [o for o in OAKS if o in f0.cams and o not in a.holdout]
    names = [v.name for _, v in flat] + oaks
    V, C, F = len(flat), len(names), len(frames)
    Kcam = np.stack([kvec(v) for _, v in flat] + [kvec(f0.cams[o]) for o in oaks])
    sizes = [(v.width, v.height) for _, v in flat] + [(f0.cams[o].width, f0.cams[o].height) for o in oaks]
    is_view = np.r_[np.ones(V, bool), np.zeros(len(oaks), bool)]
    fe_of = np.r_[[fes.index(n) for n, _ in flat], -np.ones(len(oaks), int)]
    R_fv = np.stack([v.optical_from_view[:3, :3] for _, v in flat])
    chair = chair_masks(root, flat, oaks)
    valid = [v.valid & (~chair[c] if chair is not None else True) for c, (_, v) in enumerate(flat)]

    recs = [clip[i] for i in frames]
    Tcam = np.zeros((F, C, 4, 4))
    oak_depth = {}
    for k, f in enumerate(recs):
        for c, (n, v) in enumerate(flat):
            Tcam[k, c] = posed(v, f.cams[n].base_from_optical).base_from_optical
        for j, o in enumerate(oaks):
            Tcam[k, V + j] = f.cams[o].base_from_optical
            z = f.depth(o)
            if z is not None:
                if chair is not None and chair[V + j] is not None:
                    z = np.where(chair[V + j], 0, z)
                oak_depth[k, V + j] = z
    odom = np.stack([odom_of(clip.records[i]) for i in frames])

    tags = "".join(["_pert" if a.perturbed else "", {"none": "_nocal", "rot": "", "full": "_calt"}[a.calib],
                    f"_m{a.mounts_from.replace(a.model + '_', '')}" if a.mounts_from else "", "_notemp" if a.no_temporal else "",
                    "".join(f"_no-{h.split('_')[0]}" for h in a.holdout)])
    sp_file = root / "sparse" / f"T{tags}.npz"
    if a.reuse_sparse and sp_file.exists():
        z = np.load(sp_file)
        assert list(z["frames"]) == list(frames), "sparse file was built on other frames"
        Tcam = z["Tcam"]
        sp = {k: z[k] for k in ("k", "c", "u", "v", "z", "sig", "src", "n")}
        print(f"reusing {sp_file}: {len(sp['z'])} points")
    else:
        m = load_matches(root, names, frames, chair, sizes)
        g = Gates()
        calib = None
        if a.mounts_from:
            Tfe = np.stack([recs[0].cams[n].base_from_optical for n in fes])
            vt = np.load(root / "out" / a.mounts_from / f"{frames[0]:06d}.npz")["view_T"]
            first = [fe_of[:V].tolist().index(j) for j in range(len(fes))]
            Cm = np.stack([vt[c] @ np.linalg.inv(flat[c][1].optical_from_view) @ np.linalg.inv(Tfe[j])
                           for j, c in enumerate(first)])
            Tcam[:, :V] = Cm[fe_of[:V]][None] @ Tcam[:, :V]
            print("mounts from", a.mounts_from, json.dumps(mount_errors(root, recs[0], fes, Cm)))
        if a.calib != "none":
            Tfe = np.stack([Tcam[0, fe_of[:V].tolist().index(j)] @ np.linalg.inv(flat[fe_of[:V].tolist().index(j)][1].optical_from_view)
                            for j in range(len(fes))])
            Ofv = np.stack([v.optical_from_view for _, v in flat])
            cross, oakr = calib_rows(m, Tcam, Kcam, is_view, fe_of, oak_depth, g)
            Cfe, calib = calibrate_rig(Tfe, Ofv, Kcam[:V], fe_of[:V], cross, oakr, trans=a.calib == "full")
            Tcam[:, :V] = Cfe[fe_of[:V]][None] @ Tcam[:, :V]
            calib["vs_truth"] = mount_errors(root, recs[0], fes, Cfe @ Tfe @ np.linalg.inv(
                np.stack([recs[0].cams[n].base_from_optical for n in fes])))
            print("calib:", json.dumps(calib))
        obs, Tcam, stats = build_sparse(m, frames, Tcam, Kcam, is_view, fe_of, oak_depth, odom, g,
                                        temporal=not a.no_temporal)
        obs.pop("rel")
        merged, n_conflict = merge(obs, g.merge_tol)
        stats["merged_keypoints"], stats["conflicting_dropped"] = int(len(merged["z"])), n_conflict
        sp = spread_to_siblings(merged, Kcam, R_fv, fe_of, valid, is_view)
        stats["after_siblings"] = int(len(sp["z"]))
        stats["calib"] = calib
        print(json.dumps(stats))

        (root / "sparse").mkdir(exist_ok=True)
        np.savez_compressed(sp_file, frames=np.array(frames), names=np.array(names), Tcam=Tcam,
                            **{k: sp[k].astype(t) for k, t in (("k", np.int32), ("c", np.int16), ("u", np.float32),
                               ("v", np.float32), ("z", np.float32), ("sig", np.float32), ("src", np.int8), ("n", np.int16))})
        acc = gt_accuracy(root, frames, flat, sp)
        acc["build"] = stats
        (root / "sparse" / f"T{tags}.json").write_text(json.dumps(acc, indent=1))
        print(json.dumps({k: acc[k] for k in ("all", "by_src", "by_range") if k in acc}, indent=1))

    if a.oak_dense:
        add = []
        for k in range(F):
            o = oak_grid_points(Tcam[k], Kcam, V, {c: z for (kk, c), z in oak_depth.items() if kk == k}, valid, a.oak_dense)
            add.append({**o, "k": np.full(len(o["z"]), k), "src": np.full(len(o["z"]), SRC["oak"]), "n": np.ones(len(o["z"]), int)})
        sp = {key: np.concatenate([sp[key]] + [x[key] for x in add]) for key in sp}
        print(f"oak-dense: +{sum(len(x['z']) for x in add)} points")
        tags += f"_od{a.oak_dense}"

    scales = (np.array(json.loads((root / "stereo" / a.stereo / "scales.json").read_text())["scales"])
              if a.stereo and a.stereo_rescale else None)

    def stereo_of(i):
        Z, S, _ = load_stereo(root / "stereo" / a.stereo, i, scales)
        return Z, S, [(Z[c] > 0) & (S[c] < a.stereo_sig) & valid[c] for c in range(V)]

    if a.stereo:
        add = []
        st = a.stereo_step
        for k, i in enumerate(frames if st else []):
            Z, S, ok = stereo_of(i)
            for c in range(V):
                g = np.zeros_like(ok[c])
                g[st // 2::st, st // 2::st] = True
                vv, uu = np.nonzero(ok[c] & g)
                add.append({"k": np.full(len(vv), k), "c": np.full(len(vv), c), "u": uu.astype(float), "v": vv.astype(float),
                            "z": Z[c][vv, uu], "sig": np.maximum(S[c][vv, uu], 0.005), "src": np.full(len(vv), SRC["stereo"]),
                            "n": np.ones(len(vv), int)})
        sp = {key: np.concatenate([sp[key]] + [x[key] for x in add]) for key in sp} if add else sp
        print(f"stereo: +{sum(len(x['z']) for x in add)} points")
        tags += f"_st{a.stereo}{'r' if a.stereo_rescale else ''}{st}" + (f"s{a.stereo_sig:g}" if a.stereo_sig != 0.05 else "") + ("_sd" if a.stereo_direct else "")
        tags += f"f{a.stereo_fine:g}" if a.stereo_direct and a.stereo_fine else ""

    for variant in a.densify:
        out = root / "out" / f"T_{variant}_{a.model}{tags}"
        out.mkdir(parents=True, exist_ok=True)
        a0 = 0.0
        for k, i in enumerate(frames):
            pred = np.load(root / "pred" / a.model / f"{i:06d}.npz")["views"].astype(np.float32)
            D, params, a0 = densify_fit(pred, [vl & (pred[c] > 0) for c, vl in enumerate(valid)], sp, k, variant, a0)
            if a.stereo_direct:
                Z, _, ok = stereo_of(i)
                if a.stereo_fine:
                    D = [D[c] * np.exp(fine_field(np.where(ok[c], np.log(np.maximum(Z[c], 1e-3) / np.maximum(D[c], 1e-3)), 0),
                                                  ok[c].astype(np.float32), a.stereo_fine, 0.05)) for c in range(V)]
                D = [np.where(ok[c], Z[c], D[c]) for c in range(V)]
            # chair pixels: the view's scale, so the cloud still shows the chair
            D = [np.where(valid[c], D[c], np.where(v.valid, pred[c] * np.exp(params[c, 0]), 0))
                 for c, (_, v) in enumerate(flat)]
            np.savez_compressed(out / f"{i:06d}.npz", views=np.stack(D).astype(np.float16), view_T=Tcam[k, :V], params=params,
                     **{f"oak_T_{o}": Tcam[k, V + j] for j, o in enumerate(oaks)})
            print(f"{out.name} frame {i}: {int((sp['k'] == k).sum())} sparse, scale {np.exp(params[:, 0]).min():.2f}-"
                  f"{np.exp(params[:, 0]).max():.2f}", flush=True)


if __name__ == "__main__":
    main()
