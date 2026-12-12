#!/usr/bin/env python3
"""Dense cross-fisheye stereo depth for the rig views (mcf/stereo.py).

  python scripts/run_stereo.py CLIP [--perturbed] [--mounts-from METHOD] [--matcher sgbm|fs] [--partners 2]
                               [--frames a:b:c] [--name NAME]
  python scripts/run_stereo.py CLIP --scales NAME                       (per fisheye-pair depth scale -> scales.json)
  python scripts/run_stereo.py CLIP --eval NAME [--rescale] [--compare METHOD]   (sim: accuracy vs GT where stereo has depth)

Each rig view is paired with up to --partners other fisheyes that see most of it (geometry only: rays at 3 m inside
the partner's 85 deg cone, off the baseline, off the partner's chair mask). Per pair: rectify both fisheyes straight
into a common pinhole frame, match both ways, keep left-right consistent pixels, carry z into the view, then merge
the partners (lowest sigma, drop where they disagree).
Mounts: --mounts-from takes another method's frame-0 view_T as mount corrections (as run_t.py does).
Output: CLIP/stereo/<NAME>/<i>.npz  z (V,H,W) float16 view z-depth (0 = none), sig (V,H,W) float16 log-depth sigma
(sig_disp / disparity), n (V,H,W) uint8 agreeing estimates, pair (V,H,W) uint8 fisheye pair the pixel came from
(index into PAIRS = sorted fisheye index pairs i < j, 255 = none); meta.json (pairs, settings).
Default NAME: <matcher>[_pert][_m<METHOD>].
--scales: a pair's depth scale goes with its baseline length, which the mount calibration gets wrong by a few % on
the short (11-14 cm) pairs. Stereo pixels of different pairs that land on the same surface in other views
(mcf.stereo.consistency) give the scale differences; pair_scales solves them with a prior that trusts long baselines.
Consumers apply z * exp(s[pair]) (run_t.py --stereo-rescale, --eval --rescale).
Matchers: sgbm (OpenCV, CPU); fs = FoundationStereo (GPU; --fs-code repo dir, --fs-ckpt model .pth).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mcf.dataset import FISHEYES, Clip  # noqa: E402
from mcf.stereo import PAIRS, consistency, lr_check, pair_scales, match_both, merge_estimates, rect_images, rect_pair, sgbm_matcher, view_depth  # noqa: E402
from mcf.views import clip_views, posed  # noqa: E402


def load_chair(root):
    md = Path(root) / "chair_mask"
    return {p.stem: cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) > 0 for p in md.glob("*.png")} if md.is_dir() else {}


def mounts(clip, rec, fes, flat, mounts_from, root):
    """base_from_optical per fisheye for one frame record: recorded, or corrected by another method's frame-0 view_T."""
    T = {n: rec.cams[n].base_from_optical for n in fes}
    if mounts_from:
        f0 = sorted((root / "out" / mounts_from).glob("[0-9]*.npz"))[0]
        vt = np.load(f0)["view_T"]
        rec0 = clip[int(f0.stem)]
        for n in fes:
            c = next(i for i, (m, _) in enumerate(flat) if m == n)
            C = vt[c] @ np.linalg.inv(flat[c][1].optical_from_view) @ np.linalg.inv(rec0.cams[n].base_from_optical)
            T[n] = C @ T[n]
    return T


def partner_scores(flat, cams, chair, min_sep_deg=30.0, depth=3.0):
    """(V, n_fe) share of each view's pixels a partner fisheye sees usefully (geometry only)."""
    S = np.zeros((len(flat), len(FISHEYES)))
    for c, (n, v) in enumerate(flat):
        vv, uu = np.nonzero(v.valid[::10, ::10])
        r = v.rays(np.stack([uu * 10, vv * 10], 1))
        r /= np.linalg.norm(r, axis=1, keepdims=True)
        rb = r @ v.base_from_optical[:3, :3].T
        P = v.base_from_optical[:3, 3] + depth * rb
        for j, m in enumerate(FISHEYES):
            if m == n or m not in cams:
                continue
            cam = cams[m]
            b = cam.base_from_optical[:3, 3] - v.base_from_optical[:3, 3]
            off = np.degrees(np.arccos(np.abs(rb @ b) / np.linalg.norm(b))) > min_sep_deg
            q = (P - cam.base_from_optical[:3, 3]) @ cam.base_from_optical[:3, :3]
            uv, th = cam.project(q)
            ok = off & (th < np.radians(85)) & (uv[:, 0] >= 0) & (uv[:, 0] < cam.width) & (uv[:, 1] >= 0) & (uv[:, 1] < cam.height)
            if m in chair:
                ok[ok] = ~chair[m][uv[ok, 1].astype(int), uv[ok, 0].astype(int)]
            S[c, j] = ok.mean()
    return S


def fs_matcher(code, ckpt, iters=32):
    """FoundationStereo (NVlabs) from a local checkout; disparity of the left image. Offline: DINOv2 comes from the
    checkout's bundled hub dir and EdgeNeXt is built without its ImageNet weights (the checkpoint holds all weights);
    of its Utils.py only the two helpers the model uses are loaded. ckpt: the released .pth or a stripped
    state dict (cfg.yaml next to it)."""
    import ast
    import types
    # Utils.py imports open3d, trimesh, pandas, ...: load only the two helpers the model uses
    src = ast.parse((Path(code) / "Utils.py").read_text())
    utils = types.ModuleType("Utils")
    utils.np = np
    exec(compile(ast.Module([n for n in src.body if isinstance(n, ast.FunctionDef) and n.name in
                             ("freeze_model", "get_resize_keep_aspect_ratio")], []), "Utils.py", "exec"), utils.__dict__)
    sys.modules["Utils"] = utils
    sys.path.insert(0, str(code))
    import timm
    import torch
    from omegaconf import OmegaConf
    create, hub_load = timm.create_model, torch.hub.load
    timm.create_model = lambda name, pretrained=False, **kw: create(name, pretrained=False, **kw)
    torch.hub.load = lambda repo, model, *ar, **kw: hub_load(str(Path(code) / "dinov2"), model, source="local", pretrained=False)
    from core.foundation_stereo import FoundationStereo
    from core.utils.utils import InputPadder
    cfg = OmegaConf.load(Path(ckpt).parent / "cfg.yaml")
    if "vit_size" not in cfg:
        cfg.vit_size = "vitl"
    cfg.valid_iters = iters
    model = FoundationStereo(cfg)
    timm.create_model, torch.hub.load = create, hub_load
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict({k: v.float() for k, v in sd.get("model", sd).items()})
    model = model.cuda().eval()

    @torch.no_grad()
    def match(lefts, rights):
        out = []
        for left, right in zip(lefts, rights):  # one pair at a time: keeps VRAM low on a shared GPU
            L = torch.as_tensor(left[..., ::-1].copy()).cuda().float().permute(2, 0, 1)[None]  # BGR -> RGB
            R = torch.as_tensor(right[..., ::-1].copy()).cuda().float().permute(2, 0, 1)[None]
            pad = InputPadder(L.shape, divis_by=32, force_square=False)
            L, R = pad.pad(L, R)
            with torch.autocast("cuda", dtype=torch.float16):
                d = model.forward(L, R, iters=iters, test_mode=True)
            out.append(np.maximum(pad.unpad(d.float()).cpu().numpy()[0, 0], 0))
        match.peak_gb = max(match.peak_gb, torch.cuda.max_memory_allocated() / 1e9)
        return np.stack(out).astype(np.float32)
    match.peak_gb = 0.0
    return match


def load_stereo(src, i, scales=None):
    """z, sig, pair of a stereo frame; z rescaled per pair when scales (from scales.json) are given."""
    r = np.load(Path(src) / f"{i:06d}.npz")
    z, sig, pr = r["z"].astype(np.float32), r["sig"].astype(np.float32), r["pair"]
    if scales is not None:
        z = z * np.exp(np.r_[scales, np.zeros(256 - len(scales))][pr])
    return z, sig, pr


def solve_scales(root, name, every=5, iters=3):
    src = root / "stereo" / name
    args = json.loads((src / "meta.json").read_text())["args"]
    clip = Clip(root, "frames_wobble.jsonl" if args["perturbed"] else "frames.jsonl")
    views = clip_views(clip)
    fes = [n for n in FISHEYES if n in views]
    flat = [(n, v) for n in fes for v in views[n]]
    frames = [int(p.stem) for p in sorted(src.glob("[0-9]*.npz"))][::every]
    T = mounts(clip, clip[frames[0]], fes, flat, args["mounts_from"], root)
    B = np.array([np.linalg.norm(T[FISHEYES[i]][:3, 3] - T[FISHEYES[j]][:3, 3]) for i, j in PAIRS])
    data = [(load_stereo(src, i), [posed(v, mounts(clip, clip[i], fes, flat, args["mounts_from"], root)[n]) for n, v in flat])
            for i in frames]
    used = np.zeros(len(PAIRS), bool)
    for (z, _, pr), _ in data:
        used[np.unique(pr[pr < 255])] = True
    Bu = np.where(used, B, np.nan)
    s = np.zeros(len(PAIRS))
    for it in range(iters):  # carried depths are only ~scaled with the source pair: re-linearize
        rows = {}
        for (z, _, pr), cams in data:
            zs = z * np.exp(np.r_[s, np.zeros(256 - len(s))][pr])
            for k, r in consistency(zs, pr, cams).items():
                rows.setdefault(k, []).append(r)
        rows = {k: np.concatenate(v) for k, v in rows.items()}
        ds = pair_scales({k: r + s[k[0]] - s[k[1]] for k, r in rows.items()}, Bu) - s
        s = s + ds
        print(f"iter {it}: max |step| {np.abs(ds).max():.4f}")
    names = [f"{FISHEYES[i][8:]}-{FISHEYES[j][8:]}" for i, j in PAIRS]
    res = {"every": every, "pairs": names, "baseline_m": [round(float(b), 4) for b in B], "used": used.tolist(),
           "scales": s.tolist(), "rows": {f"{names[p]}|{names[q]}": [int(len(r)), float(np.median(r))] for (p, q), r in rows.items()}}
    (src / "scales.json").write_text(json.dumps(res, indent=1))
    for n_, b, u, x in zip(names, B, used, s):
        if u:
            print(f"  {n_:24s} B {b:.3f} m  scale {np.exp(x) - 1:+.2%}")


def evaluate(root, name, compare=None, every=1, rescale=False):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from evaluate import view_gt
    clip = Clip(root)
    views = clip_views(clip)
    flat = [(n, v) for n in FISHEYES if n in views for v in views[n]]
    chair = load_chair(root)
    keep = [v.valid & ~(v.sample(chair[n].astype(np.uint8), cv2.INTER_NEAREST) > 0 if n in chair else False) for n, v in flat]
    src = root / "stereo" / name
    frames = [int(p.stem) for p in sorted(src.glob("[0-9]*.npz"))]
    frames = [i for i in frames if clip[i].gt(FISHEYES[0]) is not None][::every]
    scales = np.array(json.loads((src / "scales.json").read_text())["scales"]) if rescale else None
    E, S, G, Bc, rng_, cam_ = [], [], [], [], [], []
    tot = 0
    for i in frames:
        f = clip[i]
        Z, SG, _ = load_stereo(src, i, scales)
        Db = np.load(root / "out" / compare / f"{i:06d}.npz")["views"].astype(np.float32) if compare else None
        for c, (n, v) in enumerate(flat):
            g = view_gt(v, f.gt(n))
            ok = keep[c] & (g > 0.1) & (g < 8)
            tot += ok.sum()
            m = ok & (Z[c] > 0)
            E.append(np.abs(np.log(Z[c][m] / g[m])))
            S.append(SG[c][m])
            G.append(g[m])
            cam_.append(np.full(m.sum(), c))
            if Db is not None:
                Bc.append(np.abs(np.log(np.maximum(Db[c][m], 1e-3) / g[m])))
    E, S, G, cam_ = map(np.concatenate, (E, S, G, cam_))
    Bc = np.concatenate(Bc) if Bc else None
    res = {"frames": len(frames), "rows": []}
    print(f"{name}: {len(frames)} GT frames; coverage of valid non-chair view px (GT < 8 m)")
    print(f"  {'sig <':>7} {'cover':>6} {'abs_rel':>8} {'med':>6} {'d05':>6} {'>10%':>6}" + ("   baseline on same px: abs_rel med d05" if Bc is not None else ""))
    for thr in (0.01, 0.02, 0.03, 0.05, 0.1, np.inf):
        m = S < thr
        rel = np.exp(E[m]) - 1
        row = {"sig_max": float(thr), "coverage": float(m.sum() / tot), "abs_rel": float(np.mean(rel)),
               "median": float(np.median(rel)), "d05": float(np.mean(rel < 0.05)), "out10": float(np.mean(rel > 0.1))}
        line = f"  {thr:7.2f} {row['coverage']:6.1%} {row['abs_rel']:8.4f} {row['median']:6.3f} {row['d05']:6.3f} {row['out10']:6.3f}"
        if Bc is not None:
            rb = np.exp(Bc[m]) - 1
            row["baseline"] = {"abs_rel": float(np.mean(rb)), "median": float(np.median(rb)), "d05": float(np.mean(rb < 0.05))}
            line += f"   {row['baseline']['abs_rel']:.4f} {row['baseline']['median']:.3f} {row['baseline']['d05']:.3f}"
        print(line)
        res["rows"].append(row)
    print("  by GT range (all stereo px): cover / abs_rel / med")
    res["by_range"] = {}
    for lo, hi in ((0, 1), (1, 2), (2, 4), (4, 8)):
        m = (G >= lo) & (G < hi)
        rel = np.exp(E[m]) - 1
        res["by_range"][f"{lo}-{hi}m"] = {"n": int(m.sum()), "abs_rel": float(np.mean(rel)) if m.any() else None,
                                          "median": float(np.median(rel)) if m.any() else None}
        print(f"    {lo}-{hi} m: n {m.sum():9d}  abs_rel {np.mean(rel):.4f}  med {np.median(rel):.4f}")
    (src / ("eval_rescaled.json" if rescale else "eval.json")).write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--perturbed", action="store_true", help="sim: frames_wobble.jsonl (perturbed poses)")
    ap.add_argument("--mounts-from", default=None, help="mount corrections from CLIP/out/<METHOD> frame-0 view_T")
    ap.add_argument("--matcher", default="sgbm", choices=["sgbm", "fs"])
    ap.add_argument("--fs-code", default=None)
    ap.add_argument("--fs-ckpt", default=None)
    ap.add_argument("--fs-iters", type=int, default=32)
    ap.add_argument("--partners", type=int, default=2)
    ap.add_argument("--min-score", type=float, default=0.25, help="min share of a view a partner must see")
    ap.add_argument("--f-scale", type=float, default=1.5, help="rectified focal vs the view's (capped by --max-disp)")
    ap.add_argument("--max-disp", type=float, default=256)
    ap.add_argument("--z-min", type=float, default=0.6, help="nearest depth the disparity range must hold (m)")
    ap.add_argument("--pad", type=float, default=1.0,
                    help="widen each rectified pair by this fraction of its max disparity (near points stay in B's image)")
    ap.add_argument("--sig-disp", type=float, default=0.5, help="disparity noise (px) -> log-depth sigma")
    ap.add_argument("--lr-tol", type=float, default=1.0)
    ap.add_argument("--frames", default=None, help="slice a:b:c")
    ap.add_argument("--name", default=None)
    ap.add_argument("--save-rect", type=int, default=-1, help="write rectified pairs + disparity of this frame (debug)")
    ap.add_argument("--eval", default=None, metavar="NAME", help="score CLIP/stereo/NAME vs GT and exit")
    ap.add_argument("--compare", default=None, help="with --eval: a method under CLIP/out scored on the same pixels")
    ap.add_argument("--rescale", action="store_true", help="with --eval: apply the per-pair scales (scales.json)")
    ap.add_argument("--scales", default=None, metavar="NAME", help="solve per-pair scales of CLIP/stereo/NAME and exit")
    a = ap.parse_args()
    root = Path(a.clip)
    if a.scales:
        return solve_scales(root, a.scales)
    if a.eval:
        return evaluate(root, a.eval, a.compare, rescale=a.rescale)
    clip = Clip(root, "frames_wobble.jsonl" if a.perturbed else "frames.jsonl")
    views = clip_views(clip)
    fes = [n for n in FISHEYES if n in views]
    flat = [(n, v) for n in fes for v in views[n]]
    chair = load_chair(root)
    frames = list(range(len(clip)))
    if a.frames:
        frames = frames[slice(*[int(x) if x else None for x in a.frames.split(":")])]
    name = a.name or a.matcher + ("_pert" if a.perturbed else "") + (f"_m{a.mounts_from.split('_')[0]}" if a.mounts_from else "")
    out = root / "stereo" / name
    out.mkdir(parents=True, exist_ok=True)
    matcher = sgbm_matcher(a.max_disp) if a.matcher == "sgbm" else fs_matcher(a.fs_code, a.fs_ckpt, a.fs_iters)

    cache = {}
    t0 = time.time()
    for i in frames:
        rec = clip[i]
        T = mounts(clip, rec, fes, flat, a.mounts_from, root)
        cams = {n: rec.cams[n] for n in fes}
        for n in fes:
            cams[n].base_from_optical = T[n]
        key = tuple(np.round(np.concatenate([T[n].ravel() for n in fes]), 9))
        if key not in cache:
            pv = [posed(v, T[n]) for n, v in flat]
            S = partner_scores([(n, p) for (n, _), p in zip(flat, pv)], cams, chair)
            pairs = []
            for c in range(len(flat)):
                for j in np.argsort(-S[c])[:a.partners]:
                    if S[c, j] >= a.min_score:
                        B = np.linalg.norm(T[FISHEYES[j]][:3, 3] - T[flat[c][0]][:3, 3])
                        f = min(a.f_scale * pv[c].K[0, 0], a.max_disp * a.z_min / B)
                        rp = rect_pair(cams[flat[c][0]], cams[FISHEYES[j]], pv[c], f, pad=a.pad * f * B / a.z_min)
                        if rp is not None:
                            pairs.append((c, FISHEYES[j], rp, float(S[c, j])))
            cache = {key: (pv, pairs)}
            (out / "meta.json").write_text(json.dumps({
                "args": vars(a), "pairs": [{"view": flat[c][1].name, "partner": m, "score": round(s, 3), "f": round(rp.f, 1),
                                            "size": [rp.w, rp.h], "B": round(rp.B, 3)} for c, m, rp, s in pairs]}, indent=1))
            print(f"{len(pairs)} rectified pairs for {len(flat)} views")
        pv, pairs = cache[key]
        imgs = {n: rec.image(n) for n in fes}
        est = {c: ([], [], []) for c in range(len(flat))}
        for c, m, rp, _ in pairs:
            left, right, vl, vr = rect_images(rp, imgs[flat[c][0]], imgs[m])
            dl, dr = match_both(matcher, left, right)
            dl[~vl], dr[~vr] = 0, 0
            if rp.a_left:
                d_a, ok = dl, lr_check(dl, dr, True, a.lr_tol, vr)
            else:
                d_a, ok = dr, lr_check(dr, dl, False, a.lr_tol, vl)
            z, s = view_depth(rp, pv[c], d_a, ok, a.sig_disp)
            est[c][0].append(z)
            est[c][1].append(s)
            est[c][2].append(PAIRS.index(tuple(sorted((FISHEYES.index(flat[c][0]), FISHEYES.index(m))))))
            if i == a.save_rect:
                dbg = out / "debug"
                dbg.mkdir(exist_ok=True)
                tag = f"{flat[c][1].name.replace('/', '-')}_{m.replace('fisheye_', '')}"
                sc = 255.0 / max(float(d_a.max()), 1.0)
                vis = cv2.applyColorMap(np.clip(np.hstack([d_a * ok, d_a]) * sc, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
                cv2.imwrite(str(dbg / f"{tag}.jpg"), np.vstack([np.hstack([left, right]), vis]))
        Z, SG, N, PR = [], [], [], []
        for c, (n, v) in enumerate(flat):
            if est[c][0]:
                z, s, k, b = merge_estimates(est[c][0], est[c][1])
                pr = np.where(b >= 0, np.array(est[c][2] + [255])[b], 255)
            else:
                z = s = np.zeros(v.valid.shape, np.float32)
                k = np.zeros(v.valid.shape, np.uint8)
                pr = np.full(v.valid.shape, 255)
            Z.append(z)
            SG.append(s)
            N.append(k)
            PR.append(pr.astype(np.uint8))
        np.savez_compressed(out / f"{i:06d}.npz", z=np.stack(Z).astype(np.float16), sig=np.stack(SG).astype(np.float16),
                            n=np.stack(N), pair=np.stack(PR))
        cov = np.mean([(z > 0).sum() / max(v.valid.sum(), 1) for z, (_, v) in zip(Z, flat)])
        print(f"{name} frame {i}: coverage {cov:.2f}  ({time.time() - t0:.0f} s"
              + (f", GPU peak {matcher.peak_gb:.1f} GB)" if hasattr(matcher, "peak_gb") else ")"), flush=True)


if __name__ == "__main__":
    main()
