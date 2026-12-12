#!/usr/bin/env python3
"""Approach B: one multi-view network call per frame over all fisheye views + both OAKs, with known intrinsics,
fisheye poses, and OAK sensor depth as inputs. OAK poses are given or left for the model to estimate (wobble).
Optionally adds the previous frames' views (odometry-placed) for motion parallax.

  envs/<env>/bin/python scripts/run_b.py CLIP --model mapanything [--oak-pose free|given] [--past 0] [--perturbed]

Writes CLIP/out/B_<model>[_tags]/<i>.npz in approach A's format (`views`, `view_T`, `oak_T_<oak>`).
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcf.dataset import FISHEYES, OAKS, Clip  # noqa: E402
from mcf.views import posed, rig_views  # noqa: E402


def frame_views(f, views, world_from_base, holdout):
    """[(key, image, K, world_from_cam, sensor_depth|None, is_oak)] for one frame."""
    out = []
    for n in FISHEYES:
        if n not in f.cams or n not in views:
            continue
        img = f.image(n)
        for k, v in enumerate(views[n]):
            im = v.sample(img)
            im[~v.valid] = 0
            out.append((f"{n}/{k}", im, v.K, world_from_base @ posed(v, f.cams[n].base_from_optical).base_from_optical,
                        None, False))
    for o in OAKS:
        if o in f.cams:
            d = None if o in holdout else f.depth(o)
            out.append((o, f.image(o), f.cams[o].K, world_from_base @ f.cams[o].base_from_optical, d, True))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--model", default="mapanything")
    ap.add_argument("--oak-pose", choices=["free", "given"], default="free")
    ap.add_argument("--past", type=int, default=0, help="also feed the fisheye views of N earlier frames")
    ap.add_argument("--stride", type=int, default=2, help="frame gap between past frames")
    ap.add_argument("--holdout", action="append", default=[], help="OAK whose depth is not fed in (for scoring)")
    ap.add_argument("--perturbed", action="store_true")
    ap.add_argument("--every", type=int, default=1)
    a = ap.parse_args()
    clip = Clip(a.clip, "frames_wobble.jsonl" if a.perturbed else "frames.jsonl")
    tags = "".join([f"_oak{a.oak_pose}", f"_past{a.past}" if a.past else "", "_pert" if a.perturbed else "",
                    "".join(f"_no-{h.split('_')[0]}" for h in a.holdout)])
    out = Path(a.clip) / "out" / f"B_{a.model}{tags}"
    out.mkdir(parents=True, exist_ok=True)
    f0 = clip[0]
    views = rig_views({n: f0.cams[n] for n in FISHEYES if n in f0.cams})
    pd = Path(__file__).with_name("predict_depth.py")
    for i in range(0, len(clip), a.every):
        if (out / f"{i:06d}.npz").exists():
            continue
        f = clip[i]
        base = np.linalg.inv(f.odom_from_base)  # world = this frame's base_link
        items = frame_views(f, views, np.eye(4), a.holdout)
        for k in range(1, a.past + 1):
            j = i - k * a.stride
            if j < 0:
                break
            fj = clip[j]
            items += [(f"past{k}:{x[0]}", *x[1:]) for x in frame_views(fj, views, base @ fj.odom_from_base, ["all"])
                      if not x[5]]
        H, W = items[0][1].shape[:2]
        sd = np.stack([np.zeros((H, W), np.float32) if x[4] is None else x[4] for x in items])
        known = np.array([not (x[5] and a.oak_pose == "free") for x in items])
        with tempfile.TemporaryDirectory() as td:
            src, dst = Path(td) / "in.npz", Path(td) / "out.npz"
            np.savez(src, images=np.stack([x[1] for x in items]), K=np.stack([x[2] for x in items]),
                     world_from_cam=np.stack([x[3] for x in items]), pose_known=known, sensor_depth=sd)
            subprocess.run([sys.executable, str(pd), "--model", a.model, "--views", str(src), "--out", str(dst)],
                           check=True)
            r = dict(np.load(dst))
        n_views = sum(len(views[n]) for n in FISHEYES if n in views and n in f.cams)
        oak_T = {}
        for idx, x in enumerate(items):
            if x[5] and not x[0].startswith("past"):
                T = r["world_from_cam_pred"][idx] if (a.oak_pose == "free" and "world_from_cam_pred" in r) else x[3]
                oak_T[f"oak_T_{x[0]}"] = T
        np.savez(out / f"{i:06d}.npz", views=r["depth"][:n_views].astype(np.float16),
                 view_T=np.stack([x[3] for x in items[:n_views]]), **oak_T)
        print(f"frame {i}: {len(items)} images", flush=True)


if __name__ == "__main__":
    main()
