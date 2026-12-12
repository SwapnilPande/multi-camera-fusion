#!/usr/bin/env python3
"""360 degree coloured point cloud around the chair from a method's per-view depths (or the clip's GT), as PLY,
plus preview images rendered by a software point splat (no GPU renderer).

  python scripts/pointcloud.py CLIP SOURCE OUT_PREFIX [--frame N | --all [--fps 5]] [--raw | --gt] [--stride 2]

SOURCE: a dir under CLIP/out (method) or a model under CLIP/pred (--raw); ignored with --gt.
Points are in base_link (x forward, y left, z up). Writes OUT_PREFIX.ply and OUT_PREFIX_{chase,orbit,top}.png;
with --all, every frame: OUT_PREFIX/<shot>/<i>.png and OUT_PREFIX_<shot>.mp4 (PLY per frame only with --ply).
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcf.camera import Pinhole, se3  # noqa: E402
from mcf.dataset import FISHEYES, Clip  # noqa: E402
from mcf.views import posed, rig_views  # noqa: E402


def collect(clip, frame, source, raw, gt, stride, max_range=8.0):
    f = clip[frame]
    fes = [n for n in FISHEYES if n in f.cams]
    Ps, Cs = [], []
    if gt:
        for n in fes:
            cam, rng, img = f.cams[n], f.gt(n), f.image(n)
            yy, xx = np.mgrid[0:cam.height:stride, 0:cam.width:stride]
            r = rng[yy, xx].ravel()
            ok = (r > 0.05) & (r < max_range)
            uv = np.stack([xx.ravel()[ok], yy.ravel()[ok]], 1).astype(float)
            P = cam.unproject(uv) * r[ok][:, None]
            T = cam.base_from_optical
            Ps.append(P @ T[:3, :3].T + T[:3, 3])
            Cs.append(img[yy.ravel()[ok], xx.ravel()[ok]])
        return np.concatenate(Ps), np.concatenate(Cs)
    r = np.load(Path(clip.root) / ("pred" if raw else "out") / source / f"{frame:06d}.npz")
    views = rig_views({n: f.cams[n] for n in fes})
    k = 0
    for n in fes:
        img = f.image(n)
        for v in views[n]:
            pv = posed(v, f.cams[n].base_from_optical)
            if "view_T" in r:
                pv.base_from_optical = r["view_T"][k]
            z = r["views"][k].astype(np.float32)[::stride, ::stride]
            col = v.sample(img)[::stride, ::stride]
            valid = v.valid[::stride, ::stride] & (z > 0.05) & np.isfinite(z)
            yy, xx = np.nonzero(valid)
            P = pv.rays(np.stack([xx * stride, yy * stride], 1)) * z[yy, xx][:, None]
            keep = np.linalg.norm(P, axis=1) < max_range
            T = pv.base_from_optical
            Ps.append((P @ T[:3, :3].T + T[:3, 3])[keep])
            Cs.append(col[yy, xx][keep])
            k += 1
    return np.concatenate(Ps), np.concatenate(Cs)


def look_at(eye, target, up=(0, 0, 1)):
    z = np.asarray(target, float) - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(z, (1, 0, 0))
    x /= np.linalg.norm(x)
    return se3(np.stack([x, np.cross(z, x), z], 1), eye)  # base_from_optical


def splat(P, C, cam, size=2, bg=(23, 18, 15)):
    T = np.linalg.inv(cam.base_from_optical)
    q = P @ T[:3, :3].T + T[:3, 3]
    uv, ok = cam.project(q)
    u, v, d, c = uv[ok, 0].astype(int), uv[ok, 1].astype(int), q[ok, 2], C[ok]
    order = np.argsort(-d)  # far first, near overwrites
    img = np.empty((cam.height, cam.width, 3), np.uint8)
    img[:] = bg
    for du in range(size):
        for dv in range(size):
            uu, vv = np.clip(u[order] + du, 0, cam.width - 1), np.clip(v[order] + dv, 0, cam.height - 1)
            img[vv, uu] = c[order]
    return img


def chair_outline(img, cam, colour=(90, 200, 255)):
    """The chair's footprint (0.75 x 0.62 m box, 0.9 m tall) as lines, for scale."""
    x0, x1, y0, y1 = -0.45, 0.30, -0.31, 0.31
    corners = np.array([[x, y, z] for z in (0.0, 0.9) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))])
    T = np.linalg.inv(cam.base_from_optical)
    q = corners @ T[:3, :3].T + T[:3, 3]
    uv, ok = cam.project(q)
    edges = [(i, (i + 1) % 4) for i in range(4)] + [(i + 4, (i + 1) % 4 + 4) for i in range(4)] + [(i, i + 4) for i in range(4)]
    for a, b in edges:
        if q[a, 2] > 0.05 and q[b, 2] > 0.05:
            cv2.line(img, tuple(np.round(uv[a]).astype(int)), tuple(np.round(uv[b]).astype(int)), colour, 1, cv2.LINE_AA)
    return img


def write_ply(path, P, C):
    with open(path, "wb") as fh:  # binary PLY, colours as uchar RGB
        fh.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(P)}\nproperty float x\nproperty float y\n"
                  "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
        rec = np.empty(len(P), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
        rec["p"], rec["c"] = P, C[:, ::-1]
        fh.write(rec.tobytes())


W, H = 1280, 800
K = np.array([[W / 2 / np.tan(np.radians(35)), 0, W / 2], [0, W / 2 / np.tan(np.radians(35)), H / 2], [0, 0, 1.0]])
SHOTS = {"chase": ([-2.8, 0, 2.3], [1.0, 0, 0.4]), "orbit": ([-2.6, 3.0, 3.4], [0.3, 0, 0.3]),
         "top": ([0.0, 0, 9.0], [0.01, 0, 0])}


def render_shots(P, C):
    out = {}
    for name, (eye, tgt) in SHOTS.items():
        cam = Pinhole(name, W, H, K, look_at(np.array(eye, float), tgt, (1, 0, 0) if name == "top" else (0, 0, 1)))
        out[name] = chair_outline(splat(P, C, cam), cam)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("source")
    ap.add_argument("out")
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--all", action="store_true", help="every frame with a result, as videos")
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--ply", action="store_true", help="with --all, also a PLY per frame")
    ap.add_argument("--raw", action="store_true")
    ap.add_argument("--gt", action="store_true")
    ap.add_argument("--stride", type=int, default=2)
    a = ap.parse_args()
    clip = Clip(a.clip)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not a.all:
        P, C = collect(clip, a.frame, a.source, a.raw, a.gt, a.stride)
        write_ply(out.with_suffix(".ply"), P, C)
        for name, img in render_shots(P, C).items():
            cv2.imwrite(str(out.parent / f"{out.name}_{name}.png"), img)
        print(f"{out.with_suffix('.ply')}: {len(P):,} points")
        return
    if a.gt:
        frames = list(range(len(clip)))
    else:
        frames = sorted(int(p.stem) for p in (Path(a.clip) / ("pred" if a.raw else "out") / a.source).glob("[0-9]*.npz"))
    for i in frames:
        P, C = collect(clip, i, a.source, a.raw, a.gt, a.stride)
        if a.ply:
            (out / "ply").mkdir(parents=True, exist_ok=True)
            write_ply(out / "ply" / f"{i:06d}.ply", P, C)
        for name, img in render_shots(P, C).items():
            (out / name).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out / name / f"{i:06d}.png"), img)
        print(f"frame {i}: {len(P):,} points", flush=True)
    import subprocess
    for name in SHOTS:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-pattern_type", "glob",
                        "-i", str(out / name / "*.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                        str(out.parent / f"{out.name}_{name}.mp4")], check=True)
    print("videos:", [str(out.parent / f"{out.name}_{n}.mp4") for n in SHOTS])


if __name__ == "__main__":
    main()
