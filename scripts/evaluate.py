#!/usr/bin/env python3
"""Score a method's per-view depths on a clip.

  python scripts/evaluate.py CLIP METHOD [--raw]     METHOD = dir under CLIP/out, or a model under CLIP/pred with --raw

Reported, averaged over frames:
  views_gt     fisheye views vs ground truth (sim clips: GT fisheye range resampled into the view)
  oak:<name>   all views' points rendered into an OAK vs its depth (GT if present, else sensor depth;
               only meaningful for an OAK the method did not use as an anchor)
  seam         median |log ratio| where views of different fisheyes overlap (no GT needed)
Chair pixels (CLIP/chair_mask/<cam>.png, sim clips) are dropped everywhere by default; --no-mask-chair keeps them.
Writes CLIP/out/<METHOD>/metrics.json.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcf.align import Item, _bilinear, _project, _sample  # noqa: E402
from mcf.dataset import FISHEYES, OAKS, Clip  # noqa: E402
from mcf.metrics import depth_errors, mean_metrics, score_points  # noqa: E402
from mcf.views import depth_to_points, posed, rig_views  # noqa: E402


def view_gt(v, gt_range):
    r = cv2.remap(gt_range, v.map_x, v.map_y, cv2.INTER_NEAREST, borderValue=0)
    h, w = r.shape
    yy, xx = np.mgrid[0:h, 0:w]
    norm = np.linalg.norm(v.rays(np.stack([xx.ravel(), yy.ravel()], 1)), axis=1).reshape(h, w)
    z = r / norm
    z[~v.valid] = 0
    return z


def seam(items):
    errs = []
    for i, it in enumerate(items):
        u, v = _sample(it, 800)
        d = it.depth[v, u]
        P = it.cam.rays(np.stack([u, v], 1)) * d[:, None]
        T = it.cam.base_from_optical
        P = P @ T[:3, :3].T + T[:3, 3]
        for jt in items:
            if jt.group == it.group:
                continue
            uv, zj, inside = _project(jt.cam, P)
            if inside.sum() < 30:
                continue
            dj, uj, vj = _bilinear(jt.depth, uv[inside])
            ok = jt.valid[vj, uj] & (dj > 0.05)
            if ok.sum() >= 30:
                errs.append(np.abs(np.log(zj[inside][ok] / dj[ok])))
    return float(np.median(np.concatenate(errs))) if errs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("method")
    ap.add_argument("--raw", action="store_true", help="METHOD is a model under pred/ (no correction)")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--no-mask-chair", action="store_true", help="keep chair pixels (CLIP/chair_mask) in the scores")
    a = ap.parse_args()
    clip = Clip(a.clip)
    src = Path(a.clip) / ("pred" if a.raw else "out") / a.method
    frames = sorted(int(p.stem) for p in src.glob("[0-9]*.npz"))[::a.every]
    f0 = clip[frames[0]]
    views = rig_views({n: f0.cams[n] for n in FISHEYES if n in f0.cams})
    flat = [(n, v) for n in FISHEYES if n in views for v in views[n]]
    md = Path(a.clip) / "chair_mask"
    chair = {} if a.no_mask_chair or not md.is_dir() else {
        p.stem: cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) > 0 for p in md.glob("*.png")}
    keep = [~(v.sample(chair[n].astype(np.uint8), cv2.INTER_NEAREST) > 0) if n in chair else np.ones_like(v.valid)
            for n, v in flat]
    rows = {"views_gt": [], "seam": [], **{f"oak:{o}": [] for o in OAKS}}
    for i in frames:
        f = clip[i]
        r = np.load(src / f"{i:06d}.npz")
        D = r["views"].astype(np.float32)
        Ts = r["view_T"] if "view_T" in r else [posed(v, f.cams[n].base_from_optical).base_from_optical for n, v in flat]
        items = []
        for (n, v), d, T, kp in zip(flat, D, Ts, keep):
            pv = posed(v, f.cams[n].base_from_optical)
            pv.base_from_optical = T
            items.append(Item(pv, d, v.valid & (d > 0) & kp, n))
        # vs ground truth per view, evaluated with the TRUE pose (GT is in the camera's own frame)
        g = [view_gt(v, f.gt(n)) for n, v in flat] if all(f.gt(n) is not None for n in views) else None
        if g is not None:
            pred = np.concatenate([d[it.valid].ravel() for d, it in zip(D, items)])
            ref = np.concatenate([z[it.valid].ravel() for z, it in zip(g, items)])
            rows["views_gt"].append(depth_errors(pred, ref))
        rows["seam"].append({"seam": seam(items)})
        cloud = np.concatenate([depth_to_points(it.cam, d, it.valid, stride=2) for it, d in zip(items, D)])
        for o in OAKS:
            if o not in f.cams:
                continue
            ref = f.gt(o)
            ref = f.depth(o) if ref is None else ref
            if ref is not None and o in chair:
                ref = np.where(chair[o], 0, ref)
            if ref is not None:
                rows[f"oak:{o}"].append(score_points(cloud, f.cams[o], ref, max_depth=6.0))
    res = {k: mean_metrics(v) for k, v in rows.items() if v}
    res["seam"] = {"seam": float(np.nanmean([x["seam"] for x in rows["seam"]]))}
    out = Path(a.clip) / "out" / (("raw_" + a.method) if a.raw else a.method)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
