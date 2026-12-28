#!/usr/bin/env python3
"""Depth Pro 2 over a whole clip: CLIP/pred/<name>/<i>.npz, the same format as scripts/predict_clip.py.

  PYTHONPATH=<ml-depth-pro-2>/src:... python scripts/predict_dp2.py CLIP [--model depthpro2-h] [--single]

Each rig view (mcf.views layout) is fixed to the chair, so its frames form a video: by default every view and
each OAK colour stream runs as its own video (Depth Pro 2 buffered mode, --window/--overlap), which keeps the
depth steady from frame to frame. --single predicts every image on its own instead. The focal length is
always given (the views are ideal pinholes, f from K; OAKs from camera_info), never estimated.
Writes `views` (V,H,W) float16 z-depth, `views_conf` (ones: Depth Pro 2 has no confidence) and `<oak>`.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcf.dataset import FISHEYES, OAKS, Clip  # noqa: E402
from mcf.views import clip_views  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--model", default="depthpro2-h")
    ap.add_argument("--single", action="store_true", help="each image on its own, not as a video")
    ap.add_argument("--window", type=int, default=16)
    ap.add_argument("--overlap", type=int, default=4)
    a = ap.parse_args()
    from depth_pro_2 import create_model_and_transforms

    clip = Clip(a.clip)
    name = a.model.replace("depthpro2-", "dp2-") + ("-single" if a.single else "")
    out = Path(a.clip) / "pred" / name
    out.mkdir(parents=True, exist_ok=True)
    views = clip_views(clip)
    F = len(clip)
    frames = [clip[i] for i in range(F)]
    keys = [(n, k) for n in FISHEYES if n in views for k in range(len(views[n]))]
    oaks = [o for o in OAKS if all(o in f.cams for f in frames)]
    model, tf = create_model_and_transforms(a.model)
    t0 = time.time()

    def run(images, f_px):
        """list of BGR uint8 images (one stream) -> (T,H,W) float16 depth."""
        x = [tf(np.ascontiguousarray(im[..., ::-1])) for im in images]
        if a.single:
            d = [model.infer(xi.to(model_device), f_px=f_px)["depth"] for xi in x]
        else:
            d = [p["depth"] for p in model.infer_video((xi.to(model_device) for xi in x), window=a.window,
                                                     overlap=a.overlap, f_px=f_px)]
        d = torch.stack(d).float()
        d = torch.nan_to_num(d, posinf=0.0, neginf=0.0).clamp(0, 1000)  # sky / infinitely far -> invalid
        return d.cpu().numpy().astype(np.float16)

    model_device = next(model.parameters()).device
    fisheye_imgs = {n: [f.image(n) for f in frames] for n in views}
    res = []
    for j, (n, k) in enumerate(keys):
        v = views[n][k]
        ims = []
        for img in fisheye_imgs[n]:
            im = v.sample(img)
            im[~v.valid] = 0
            ims.append(im)
        res.append(run(ims, float(v.K[0, 0])))
        print(f"{name}: view {n}/{k} ({j + 1}/{len(keys)}) {time.time() - t0:.0f} s, "
              f"median {np.median(res[-1][res[-1] > 0]):.2f} m", flush=True)
    oak_res = {}
    for o in oaks:
        cam = frames[0].cams[o]
        oak_res[o] = run([f.image(o) for f in frames], float(cam.K[0, 0]))
        print(f"{name}: {o} {time.time() - t0:.0f} s", flush=True)
    V = np.stack(res)  # (V,F,H,W)
    for i in range(F):
        np.savez_compressed(out / f"{i:06d}.npz", views=V[:, i], views_conf=np.ones_like(V[:, i]),
                            **{o: oak_res[o][i] for o in oaks})
    print(f"{name}: wrote {F} frames to {out} in {time.time() - t0:.0f} s; "
          f"GPU peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(4)
    main()
