#!/usr/bin/env python3
"""The live loop on the Jetson, fed from a clip: JPEGs -> 18 small views on the GPU -> Depth Pro 2 (TensorRT, one batch)
-> scale + tilt per view from the OAKs, the floor and the view overlaps (mcf.live). Prints the time of each stage.

  live_replay.py CLIP ENGINE CALIB [--frames 40:56:2] [--hz 3.9] [--holdout scene_camera] [--out DIR]

CALIB: npz with fisheye_T (6,4,4) base_from_optical in FISHEYES order, floor_n, floor_d (scripts/live_calib.py).
The chair's arm moves the wrist camera, so the OAK poses are read every frame. --out saves <i>.npz: corrected `views`
(18,H,W), `rgb`, `view_T`, `odom_T`, `K`, and the OAKs' `oak_depth`, `oak_rgb`, `oak_T`, `oak_K`.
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
from mcf.dataset import FISHEYES, OAKS, Clip  # noqa: E402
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


def fill_colour(rgb, depth):
    """Pixels without depth (chair, outside the lens) take the nearest valid pixel's colour: nvblox colours its surface from
    the whole image, so the chair would be painted onto the floor."""
    if not (depth > 0).any():
        return rgb
    hole = (depth <= 0).astype(np.uint8)
    _, near = cv2.distanceTransformWithLabels(hole, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    of = np.zeros(near.max() + 1, int)
    of[near[hole == 0]] = np.flatnonzero(hole == 0)
    return rgb.reshape(-1, 3)[of[near]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("engine")
    ap.add_argument("calib")
    ap.add_argument("--frames", default="40:56:2")
    ap.add_argument("--hz", type=float, help="only the frames a loop this fast would catch")
    ap.add_argument("--holdout", action="append", default=[], help="OAK left out (for scoring)")
    ap.add_argument("--chair-box", type=float, nargs=6, metavar=("X0", "X1", "Y0", "Y1", "Z0", "Z1"),
                    help="drop depth inside this base-frame box (chair + rider), e.g. -0.55 0.7 -0.4 0.4 0.04 1.6")
    ap.add_argument("--colors", help="scripts/color_gains.py output: one fixed gain per camera (its median) on the saved rgb")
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
    oaks = [o for o in OAKS if o not in a.holdout]
    cams = [clip.camera(o) for o in oaks]
    oak_K = np.array([k4(c.K) for c in cams])
    solver = LiveSolver(np.array([k4(v.K) for v in flat]), T, np.stack(valid), np.repeat(range(6), len(LAYOUT)),
                        oak_K, np.stack([c.base_from_optical for c in cams]), (cal["floor_n"], cal["floor_d"]))
    gain = {n: np.ones(3, np.float32) for n in FISHEYES + OAKS}  # BGR
    if a.colors:
        g = np.load(a.colors)
        gain.update({str(n): np.exp(np.median(g["log_gain"][:, k], 0)).astype(np.float32) for k, n in enumerate(g["cams"])})
    view_gain = np.repeat([gain[n][::-1] for n in FISHEYES], len(LAYOUT), 0)[:, None, None]

    def outside(depth, K, T):
        """depth (N,h,w) with the chair box removed."""
        if a.chair_box is None:
            return depth
        v, u = torch.meshgrid(*(torch.arange(n, device="cuda") for n in depth.shape[1:]), indexing="ij")
        k, lo, hi = K[:, :, None, None], *torch.tensor(a.chair_box, device="cuda").view(3, 2).T
        P = torch.stack([(u - k[:, 2]) / k[:, 0] * depth, (v - k[:, 3]) / k[:, 1] * depth, depth], -1).flatten(1, 2)
        P = P @ T[:, :3, :3].mT + T[:, None, :3, 3]
        return depth * ~((P > lo) & (P < hi)).all(-1).view_as(depth)

    sample, net = Views(views, {n: clip.camera(n) for n in FISHEYES}), Engine(a.engine, (len(flat), SIZE[1], SIZE[0]))
    fx, pool = float(flat[0].K[0, 0]), ThreadPoolExecutor(7)
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
    p, times, frames = None, [], list(range(*[int(s) for s in a.frames.split(":")]))
    if a.hz:
        t = np.array([clip.records[i]["t"] for i in frames])
        frames = [frames[k] for k in np.unique(np.searchsorted(t, np.arange(t[0], t[-1], 1 / a.hz) + 1e-3, "right") - 1)]
    for i in frames:
        rec = clip.records[i]["cams"]
        marks = [time.perf_counter()]
        mark = lambda: (torch.cuda.synchronize(), marks.append(time.perf_counter()))
        files = [str(clip.root / rec[n]["image"]) for n in FISHEYES]
        z = [pool.submit(cv2.imread, str(clip.root / rec[o]["depth"]), cv2.IMREAD_UNCHANGED) for o in oaks]
        images = list(pool.map(lambda f: cv2.imread(f, cv2.IMREAD_REDUCED_COLOR_2), files))
        z = [d.result().astype(np.float32) / 1000 for d in z]
        for o, d in zip(oaks, z):
            if o in chair:
                d[chair[o]] = 0
        mark()
        x = sample(images)
        mark()
        inv = net(x)
        depth = torch.nan_to_num(fx / (SIZE[0] * inv), posinf=0.0, neginf=0.0).clamp(0, 1000)
        mark()
        solver.oak_T = torch.tensor([rec[o]["base_from_optical"] for o in oaks], dtype=torch.float32, device="cuda")
        oak = outside(torch.from_numpy(np.stack(z)).cuda(), solver.oak_K, solver.oak_T)
        p = solver.solve(depth, oak, p, iters=a.iters if p is not None else 12)
        depth = outside(solver.apply(depth, p) * solver.valid, solver.K, solver.T)  # no chair pixels in the map
        mark()
        times.append(np.diff(marks) * 1e3)
        if a.out:
            z = (depth * (depth < 60)).cpu().numpy()
            rgb = (((x * sample.std + sample.mean) * 255).permute(0, 2, 3, 1).cpu().numpy() * view_gain).round().clip(0, 255)
            oak = oak.cpu().numpy()
            oak_rgb = [(cv2.imread(str(clip.root / rec[o]["image"])) * gain[o])[..., ::-1].round().clip(0, 255) for o in oaks]
            rgb, oak_rgb = (np.stack([fill_colour(c, d) for c, d in zip(*it)]).astype(np.uint8) for it in ((rgb, z), (oak_rgb, oak)))
            np.savez(Path(a.out) / f"{i:06d}.npz", views=z.astype(np.float16), view_T=T,
                     params=p.cpu().numpy(), rgb=rgb, K=flat[0].K,
                     odom_T=np.array(clip.records[i]["odom_from_base"]), oak_depth=oak.astype(np.float16),
                     oak_rgb=oak_rgb,
                     oak_T=solver.oak_T.cpu().numpy().astype(float), oak_K=np.stack([c.K for c in cams]))
    t = np.median(times[1:], 0)
    print("LIVE", Path(a.engine).stem, " ".join(f"{n} {v:.0f}" for n, v in zip(("decode", "views", "depth", "correct"), t)),
          f"total {t.sum():.0f} ms = {1e3 / t.sum():.1f} Hz, peak torch {torch.cuda.max_memory_allocated() >> 20} MB")


if __name__ == "__main__":
    main()
