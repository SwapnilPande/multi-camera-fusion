#!/usr/bin/env python3
"""Run a depth model over a whole clip: every fisheye view + both OAK colour images, single-view.

  envs/<env>/bin/python scripts/predict_clip.py CLIP --model M [--every 1] [--chunk 4]

Writes CLIP/pred/<model>/<i>.npz: `views` (V,H,W) float16 z-depth for the rig views (mcf.views.LAYOUT
order, fisheyes in mcf.dataset.FISHEYES order), `views_conf`, and `<oak>` (H,W) float16 for each OAK.
Calls scripts/predict_depth.py (same interpreter) on chunks of frames.
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcf.dataset import FISHEYES, OAKS, Clip  # noqa: E402
from mcf.views import rig_views  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--model", required=True)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=4, help="frames per predict_depth call")
    a = ap.parse_args()
    clip = Clip(a.clip)
    out = Path(a.clip) / "pred" / a.model
    out.mkdir(parents=True, exist_ok=True)
    f0 = clip[0]
    views = rig_views({n: f0.cams[n] for n in FISHEYES if n in f0.cams})
    todo = [i for i in range(0, len(clip), a.every) if not (out / f"{i:06d}.npz").exists()]
    pd = Path(__file__).with_name("predict_depth.py")
    for c in range(0, len(todo), a.chunk):
        idx = todo[c:c + a.chunk]
        groups = {}  # image size -> list of (frame, key, image, K)
        for i in idx:
            f = clip[i]
            for n in FISHEYES:
                if n not in f.cams:
                    continue
                img = f.image(n)
                for k, v in enumerate(views[n]):
                    im = v.sample(img)
                    im[~v.valid] = 0
                    groups.setdefault(im.shape, []).append((i, f"{n}/{k}", im, v.K))
            for o in OAKS:
                if o in f.cams:
                    groups.setdefault(f.image(o).shape, []).append((i, o, f.image(o), f.cams[o].K))
        res = {i: {} for i in idx}
        with tempfile.TemporaryDirectory() as td:
            for g, items in enumerate(groups.values()):
                src, dst = Path(td) / f"in{g}.npz", Path(td) / f"out{g}.npz"
                np.savez(src, images=np.stack([x[2] for x in items]), K=np.stack([x[3] for x in items]))
                subprocess.run([sys.executable, str(pd), "--model", a.model, "--views", str(src), "--out", str(dst)],
                               check=True)
                r = np.load(dst)
                for (i, key, _, _), d, cf in zip(items, r["depth"], r["conf"]):
                    res[i][key] = (d, cf)
        for i in idx:
            keys = [f"{n}/{k}" for n in FISHEYES if n in views for k in range(len(views[n]))]
            np.savez(out / f"{i:06d}.npz",
                     views=np.stack([res[i][k][0] for k in keys]).astype(np.float16),
                     views_conf=np.stack([res[i][k][1] for k in keys]).astype(np.float16),
                     **{o: res[i][o][0].astype(np.float16) for o in OAKS if o in res[i]})
        print(f"{a.model}: {min(c + a.chunk, len(todo))}/{len(todo)} frames", flush=True)


if __name__ == "__main__":
    main()
