#!/usr/bin/env python3
"""The live loop on the Jetson, fed from a clip: JPEGs -> 18 small views on the GPU -> Depth Pro 2 (TensorRT, one batch)
-> scale + tilt per view from the wrist OAK, the floor and the view overlaps (mcf.live). Prints the time of each stage.

  live_replay.py CLIP ENGINE CALIB [--frames 40:56:2] [--out DIR]

CALIB: npz with fisheye_T (6,4,4) base_from_optical in FISHEYES order, floor_n, floor_d (scripts/live_calib.py).
The chair's arm moves the wrist camera, so its pose is read every frame. --out saves <i>.npz: corrected `views` (18,H,W), `rgb`, `view_T`, `odom_T`, `K`.
"""

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import tensorrt as trt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcf.dataset import FISHEYES, Clip  # noqa: E402
from mcf.live import LiveSolver  # noqa: E402
from mcf.views import clip_views, posed  # noqa: E402

SIZE, HFOV, LAYOUT = (448, 288), 110.0, [(-45, 5), (45, 5), (0, 50)]
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class Engine:
    def __init__(self, path, shape_out):
        self.engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(Path(path).read_bytes())
        self.ctx = self.engine.create_execution_context()
        self.y = torch.empty(shape_out, device="cuda", dtype=torch.float32)
        assert self.engine.get_tensor_dtype("inv") == trt.DataType.FLOAT, "engine output must be float32"

    def __call__(self, x):
        x = x.contiguous()
        self.ctx.set_tensor_address("x", x.data_ptr())
        self.ctx.set_tensor_address("inv", self.y.data_ptr())
        assert self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        return self.y


class Views:
    """The rig's views sampled from half-size fisheye images on the GPU."""

    def __init__(self, views, cams):
        flat = [v for n in FISHEYES for v in views[n]]
        g = [np.stack([(v.map_x + 0.5) / cams[v.camera].width, (v.map_y + 0.5) / cams[v.camera].height], -1) * 2 - 1 for v in flat]
        self.n = len(views[FISHEYES[0]])
        self.grid = torch.from_numpy(np.stack(g)).float().cuda()
        self.valid = torch.from_numpy(np.stack([v.valid for v in flat])).cuda()[:, None]
        self.mean, self.std = (torch.tensor(a, device="cuda").view(1, 3, 1, 1) for a in (MEAN, STD))

    def __call__(self, images):
        """images: 6 BGR uint8. Returns the normalised network input (18,3,H,W), RGB."""
        x = torch.from_numpy(np.stack(images)).cuda().permute(0, 3, 1, 2).flip(1).float() / 255
        out = [torch.nn.functional.grid_sample(x[k:k + 1].expand(self.n, -1, -1, -1), self.grid[k * self.n:(k + 1) * self.n],
                                               align_corners=False) for k in range(len(x))]
        return (torch.cat(out) * self.valid - self.mean) / self.std


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("engine")
    ap.add_argument("calib")
    ap.add_argument("--frames", default="40:56:2")
    ap.add_argument("--iters", type=int, default=4)
    ap.add_argument("--perturbed", action="store_true", help="sim: use frames_wobble.jsonl (perturbed poses)")
    ap.add_argument("--out")
    a = ap.parse_args()
    clip = Clip(a.clip, "frames_wobble.jsonl" if a.perturbed else "frames.jsonl")
    cal = np.load(a.calib)
    views = clip_views(clip, size=SIZE, hfov=HFOV, layout=LAYOUT)
    flat = [posed(v, cal["fisheye_T"][k]) for k, n in enumerate(FISHEYES) for v in views[n]]
    chair = {p.stem: cv2.imread(str(p), 0) > 0 for p in (Path(a.clip) / "chair_mask").glob("*.png")}
    valid = [v.valid & ~(v.sample(chair[v.camera].astype(np.uint8), cv2.INTER_NEAREST) > 0) if v.camera in chair else v.valid for v in flat]
    k4 = lambda K: [K[0, 0], K[1, 1], K[0, 2], K[1, 2]]
    T = np.stack([v.base_from_optical for v in flat])
    wrist = clip.camera("wrist_camera")
    solver = LiveSolver(np.array([k4(v.K) for v in flat]), T, np.stack(valid), np.repeat(range(6), len(LAYOUT)),
                        np.array([k4(wrist.K)]), wrist.base_from_optical[None], (cal["floor_n"], cal["floor_d"]))
    sample, net = Views(views, {n: clip.camera(n) for n in FISHEYES}), Engine(a.engine, (len(flat), SIZE[1], SIZE[0]))
    fx, pool = float(flat[0].K[0, 0]), ThreadPoolExecutor(7)
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
    p, times = None, []
    for i in range(*[int(s) for s in a.frames.split(":")]):
        rec = clip.records[i]["cams"]
        marks = [time.perf_counter()]
        mark = lambda: (torch.cuda.synchronize(), marks.append(time.perf_counter()))
        files = [str(clip.root / rec[n]["image"]) for n in FISHEYES]
        z = pool.submit(cv2.imread, str(clip.root / rec["wrist_camera"]["depth"]), cv2.IMREAD_UNCHANGED)
        images = list(pool.map(lambda f: cv2.imread(f, cv2.IMREAD_REDUCED_COLOR_2), files))
        z = z.result().astype(np.float32) / 1000
        if "wrist_camera" in chair:
            z[chair["wrist_camera"]] = 0
        mark()
        x = sample(images)
        mark()
        inv = net(x)
        depth = torch.nan_to_num(fx / (SIZE[0] * inv), posinf=0.0, neginf=0.0).clamp(0, 1000)
        mark()
        solver.oak_T = torch.tensor(rec["wrist_camera"]["base_from_optical"], dtype=torch.float32, device="cuda")[None]
        p = solver.solve(depth, [torch.from_numpy(z).cuda()], p, iters=a.iters if p is not None else 12)
        depth = solver.apply(depth, p) * solver.valid  # no chair pixels in the map
        mark()
        times.append(np.diff(marks) * 1e3)
        if a.out:
            np.savez(Path(a.out) / f"{i:06d}.npz", views=(depth * (depth < 60)).cpu().numpy().astype(np.float16), view_T=T, params=p.cpu().numpy(),
                     rgb=((x * sample.std + sample.mean) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy(),
                     odom_T=np.array(clip.records[i]["odom_from_base"]), K=flat[0].K)
    t = np.median(times[1:], 0)
    print("LIVE", Path(a.engine).stem, " ".join(f"{n} {v:.0f}" for n, v in zip(("decode", "views", "depth", "correct"), t)),
          f"total {t.sum():.0f} ms = {1e3 / t.sum():.1f} Hz, peak torch {torch.cuda.max_memory_allocated() >> 20} MB")


if __name__ == "__main__":
    main()
