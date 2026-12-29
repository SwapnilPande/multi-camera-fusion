#!/usr/bin/env python3
"""The live loop's fixed calibration from an offline run: calibrated fisheye mounts (a run_c / run_t output) and the floor
plane in base_link (from the wrist OAK over the clip).

  live_calib.py CLIP OUT_DIR CALIB.npz     OUT_DIR: e.g. CLIP/out/C_dp2-h_..._raw, any output with `view_T`
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcf.dataset import FISHEYES, Clip  # noqa: E402
from mcf.views import clip_views  # noqa: E402
from run_a import clip_floor  # noqa: E402

clip_dir, out_dir, dst = sys.argv[1:]
perturbed = Path(clip_dir) / "frames_wobble.jsonl"
clip = Clip(clip_dir, perturbed.name if perturbed.exists() else "frames.jsonl")
views = clip_views(clip)
view_T = np.load(sorted(Path(out_dir).glob("[0-9]*.npz"))[0])["view_T"]
first = np.cumsum([0] + [len(views[n]) for n in FISHEYES])
T = np.stack([view_T[k] @ np.linalg.inv(views[n][0].optical_from_view) for n, k in zip(FISHEYES, first)])
floor = clip_floor(clip, range(0, len(clip), 5), ["wrist_camera"])
np.savez(dst, fisheye_T=T, floor_n=floor[0], floor_d=floor[1])
print("floor", floor[0].round(3), round(float(floor[1]), 3))
