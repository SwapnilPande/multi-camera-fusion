#!/usr/bin/env python3
"""Accuracy of BM's sparse depth points vs ground truth (sim/synth clips).

  python scripts/bm_sparse_check.py CLIP [--sparse tri,oak | --t-sparse CLIP/sparse/T_pert.npz] [--perturbed]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import view_gt  # noqa: E402
from run_bm import Sparse, make_cam_T, make_world_T, masks_for  # noqa: E402

from mcf.dataset import FISHEYES, Clip  # noqa: E402
from mcf.views import clip_views  # noqa: E402


def report(sp, true, flat):
    gt = {}
    err = np.full(len(sp.z), np.nan)
    for i in np.unique(sp.f):
        f = true[int(i)]
        for c in np.unique(sp.c[sp.f == i]):
            n, v = flat[c]
            if (i, n) not in gt:
                gt[i, n] = f.gt(n)
            g = view_gt(v, gt[i, n])
            s = (sp.f == i) & (sp.c == c)
            u = np.clip(np.round(sp.u[s]).astype(int), 0, v.width - 1)
            w = np.clip(np.round(sp.v[s]).astype(int), 0, v.height - 1)
            zg = g[w, u]
            err[s] = np.where(zg > 0.1, np.log(sp.z[s] / np.maximum(zg, 1e-3)), np.nan)
    nf = len(np.unique(sp.f))
    for name, m in (("all", np.ones(len(err), bool)), ("tri", sp.src == 0), ("oak", sp.src == 1)):
        e = err[m & np.isfinite(err)]
        if len(e):
            print(f"{name:4s} {m.sum() / nf:7.0f}/frame  median log err {np.median(e):+.3f}  |log| med {np.median(np.abs(e)):.3f}"
                  f"  <5% {np.mean(np.abs(e) < 0.05):.2f}  <10% {np.mean(np.abs(e) < 0.1):.2f}  >25% {np.mean(np.abs(e) > 0.25):.2f}")
    return err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--sparse", default="tri,oak")
    ap.add_argument("--t-sparse", default=None)
    ap.add_argument("--perturbed", action="store_true")
    ap.add_argument("--min-conf", type=float, default=0.5)
    ap.add_argument("--min-angle", type=float, default=2.0)
    ap.add_argument("--max-gap", type=float, default=0.03)
    ap.add_argument("--no-temporal", action="store_true")
    ap.add_argument("--poses-from", default=None, help="method under CLIP/out whose view_T / oak_T_* place the cameras")
    ap.add_argument("--gate-ref", default=None, help="method under CLIP/out: drop points off its depth by > --gate")
    ap.add_argument("--gate", type=float, default=0.15)
    a = ap.parse_args()
    clip = Clip(a.clip, "frames_wobble.jsonl" if a.perturbed else "frames.jsonl")
    true = Clip(a.clip)
    views = clip_views(clip)
    flat = [(n, v) for n in FISHEYES if n in views for v in views[n]]
    sp = Sparse.from_t(a.t_sparse) if a.t_sparse else Sparse(
        clip, flat, a.sparse.split(","), [], masks_for(a.clip, flat),
        make_cam_T(clip, flat, Path(a.clip) / "out" / a.poses_from if a.poses_from else None),
        make_world_T(clip, Path(a.clip) / "out" / a.poses_from if a.poses_from else None), min_conf=a.min_conf, min_angle=a.min_angle, max_gap=a.max_gap,
        temporal=not a.no_temporal)
    report(sp, true, flat)
    if a.gate_ref:
        for i in np.unique(sp.f):
            ref = np.load(Path(a.clip) / "out" / a.gate_ref / f"{i:06d}.npz")["views"].astype(np.float32)
            for c in np.unique(sp.c[sp.f == i]):
                sp.gate(i, c, ref[c], a.gate)
        print(f"gated by {a.gate_ref} at {a.gate}:")
        report(sp, true, flat)


if __name__ == "__main__":
    main()
