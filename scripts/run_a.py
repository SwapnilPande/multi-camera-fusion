#!/usr/bin/env python3
"""Approach A: single-view metric depth per view -> per-view smooth scale fix (OAK anchors, cross-camera overlap,
floor; chair pixels from CLIP/chair_mask dropped) -> per-frame OAK re-registration (wobble) -> re-solve.
Optionally refines the fisheye mounts over the clip.

  python scripts/run_a.py CLIP --model M [--holdout scene_camera] [--refine-fisheyes] [--wobble]

Reads CLIP/pred/<model>/; writes CLIP/out/A_<model>[_tags]/<i>.npz with `views` (V,H,W) float16 corrected
z-depth, `view_T` (V,4,4) base_from_optical, `oak_T_<oak>` corrected OAK poses, `params` (V,3); plus
fisheye_T.json if the mounts were refined.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcf.align import Item, apply_scales, fit_floor, solve_scales  # noqa: E402
from mcf.dataset import FISHEYES, OAKS, Clip  # noqa: E402
from mcf.register import register  # noqa: E402
from mcf.views import depth_to_points, posed, clip_views  # noqa: E402


def chair_masks(clip_root):
    """{camera name: bool mask of the chair body (+ rider/arm)} from CLIP/chair_mask/<cam>.png; {} if none."""
    md = Path(clip_root) / "chair_mask"
    return {p.stem: cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) > 0 for p in md.glob("*.png")} if md.is_dir() else {}


def load_frame(clip, i, pred_dir, views, fisheye_T, chair={}):
    f = clip[i]
    pr = np.load(pred_dir / f"{i:06d}.npz")
    items, k = [], 0
    for n in FISHEYES:
        if n not in views:
            continue
        T = fisheye_T.get(n, f.cams[n].base_from_optical) if n in f.cams else None
        for v in views[n]:
            d = pr["views"][k].astype(np.float32)
            k += 1
            if T is None:
                continue
            off = ~(v.sample(chair[n].astype(np.uint8), cv2.INTER_NEAREST) > 0) if n in chair else True
            items.append(Item(posed(v, T), d, v.valid & (d > 0) & off, n))
    return f, items


def clip_floor(clip, frames, oak_names):
    """The floor in base_link is fixed (the chair is rigid on it): median of per-frame OAK plane fits, so a
    wobbling OAK averages out."""
    fits = []
    for i in frames:
        f = clip[i]
        pts = [depth_to_points(f.cams[o], f.depth(o), stride=4) for o in oak_names
               if o in f.cams and f.depth(o) is not None]
        fl = fit_floor(np.concatenate(pts)) if pts else None
        if fl is not None:
            fits.append(np.r_[fl[0], fl[1]])
    if len(fits) < 3:
        return None
    m = np.median(fits, 0)
    n = m[:3] / np.linalg.norm(m[:3])
    return n, m[3]


def solve_frame(f, items, oak_names, prev_p, floor, wobble, chair={}):
    depths = {o: f.depth(o) for o in oak_names if o in f.cams}
    depths = {o: np.where(chair[o], 0, z) if z is not None and o in chair else z for o, z in depths.items()}
    names = [o for o, z in depths.items() if z is not None]
    anchors_nom = [(f.cams[o], depths[o]) for o in names]
    corr = {o: np.eye(4) for o in names}
    anchors = anchors_nom
    if wobble and anchors_nom:
        # fisheye-only geometry (floor + overlaps), then put each OAK onto it, then solve with all anchors
        p_fe = solve_scales(items, [], floor=floor, prior=prev_p)
        cloud = np.concatenate([depth_to_points(it.cam, d, it.valid, stride=3)
                                for it, d in zip(items, apply_scales(items, p_fe))])
        anchors = []
        for (cam, z), o in zip(anchors_nom, names):
            C, fit, rmse = register(depth_to_points(cam, z, stride=4), cloud, pivot=cam.base_from_optical[:3, 3])
            print(f"  {o}: fitness {fit:.2f} rmse {rmse:.3f} rot {np.degrees(np.arccos(np.clip((np.trace(C[:3, :3]) - 1) / 2, -1, 1))):.2f} deg")
            corr[o] = C
            anchors.append((type(cam)(cam.name, cam.width, cam.height, cam.K, C @ cam.base_from_optical), z))
    p = solve_scales(items, anchors, floor=floor, prior=prev_p)
    return p, corr


def refine_fisheyes(clip, pred_dir, views, frames, oak_names, floor, chair={}):
    """One rigid correction per fisheye: median over frames of ICP(its corrected points -> everything else)."""
    from scipy.spatial.transform import Rotation
    corrs = {n: [] for n in views}
    for i in frames:
        f, items = load_frame(clip, i, pred_dir, views, {}, chair)
        p, oak_corr = solve_frame(f, items, oak_names, None, floor, wobble=True, chair=chair)
        fixed = apply_scales(items, p)
        per = {n: [] for n in views}
        for it, d in zip(items, fixed):
            per[it.group].append(depth_to_points(it.cam, d, it.valid, stride=3))
        oak_pts = [depth_to_points(type(f.cams[o])(o, f.cams[o].width, f.cams[o].height, f.cams[o].K,
                                                   oak_corr[o] @ f.cams[o].base_from_optical), f.depth(o), stride=3)
                   for o in oak_names if o in f.cams and f.depth(o) is not None]
        for n in views:
            if not per[n]:
                continue
            others = [np.concatenate(per[m]) for m in views if m != n and per[m]] + oak_pts
            C, fit, _ = register(np.concatenate(per[n]), np.concatenate(others), rotation_only=False,
                                 max_rot_deg=4, max_trans=0.3)
            if fit > 0.3 and not np.allclose(C, np.eye(4)):
                corrs[n].append(C)
    out = {}
    for n, Cs in corrs.items():
        if len(Cs) < 3:
            continue
        rv = np.median([Rotation.from_matrix(C[:3, :3]).as_rotvec() for C in Cs], 0)
        t = np.median([C[:3, 3] for C in Cs], 0)
        C = np.eye(4)
        C[:3, :3] = Rotation.from_rotvec(rv).as_matrix()
        C[:3, 3] = t
        out[n] = C
        print(f"  {n}: {len(Cs)} frames, rot {np.degrees(np.linalg.norm(rv)):.2f} deg, trans {t.round(3)} m")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--model", required=True)
    ap.add_argument("--holdout", action="append", default=[], help="OAK not used as an anchor (for scoring)")
    ap.add_argument("--wobble", action="store_true", help="re-register OAKs per frame")
    ap.add_argument("--refine-fisheyes", action="store_true")
    ap.add_argument("--frames", default=None, help="slice a:b:c")
    ap.add_argument("--perturbed", action="store_true", help="sim: use frames_wobble.jsonl (perturbed poses)")
    a = ap.parse_args()
    clip = Clip(a.clip, "frames_wobble.jsonl" if a.perturbed else "frames.jsonl")
    pred_dir = Path(a.clip) / "pred" / a.model
    frames = sorted(int(p.stem) for p in pred_dir.glob("*.npz"))
    if a.frames:
        frames = frames[slice(*[int(x) if x else None for x in a.frames.split(":")])]
    tags = "".join(["_pert" if a.perturbed else "", "_wob" if a.wobble else "", "_fe" if a.refine_fisheyes else "",
                    "".join(f"_no-{h.split('_')[0]}" for h in a.holdout)])
    out = Path(a.clip) / "out" / f"A_{a.model}{tags}"
    out.mkdir(parents=True, exist_ok=True)
    oak_names = [o for o in OAKS if o not in a.holdout]
    f0 = clip[frames[0]]
    views = clip_views(clip)
    chair = chair_masks(a.clip)

    floor = clip_floor(clip, frames[::max(1, len(frames) // 30)], oak_names)
    print("floor:", None if floor is None else (floor[0].round(3), round(float(floor[1]), 3)))
    fisheye_T = {}
    if a.refine_fisheyes:
        C = refine_fisheyes(clip, pred_dir, views, frames[::max(1, len(frames) // 15)], oak_names, floor, chair)
        fisheye_T = {n: C[n] @ f0.cams[n].base_from_optical for n in C}
        (out / "fisheye_T.json").write_text(json.dumps({n: T.tolist() for n, T in fisheye_T.items()}))

    prev_p = None
    for i in frames:
        f, items = load_frame(clip, i, pred_dir, views, fisheye_T, chair)
        p, corr = solve_frame(f, items, oak_names, prev_p, floor, a.wobble, chair)
        prev_p = p
        fixed = apply_scales(items, p)
        np.savez_compressed(out / f"{i:06d}.npz", views=np.stack(fixed).astype(np.float16),
                 view_T=np.stack([it.cam.base_from_optical for it in items]), params=p,
                 **{f"oak_T_{o}": corr[o] @ f.cams[o].base_from_optical for o in corr})
        print(f"frame {i}: scale range {np.exp(p[:, 0]).min():.2f}-{np.exp(p[:, 0]).max():.2f}", flush=True)


if __name__ == "__main__":
    main()
