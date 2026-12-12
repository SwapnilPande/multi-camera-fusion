#!/usr/bin/env python3
"""Videos of a method's fused depth, each with the camera feeds above it:
  splat  - the point-cloud splat of pointcloud.py (chase / orbit / top)
  pgm    - the same shots meshed like RammpUI's Projective Grid Mapping (Shaders/Private/RammsPGM.ush):
           one grid mesh per view, a vertex per depth texel, a vertex is dropped when its depth is outside
           [min, max] or when a nearer 6-neighbour is more than edge_cm * step away in 3D (far side of a jump);
           every triangle touching a dropped vertex goes. Rasterised with OpenGL (EGL; Mesa llvmpipe works).
  The wheelchair + rider (CLIP/chair_mask) are masked out unless --keep-chair.
  The OAKs' sensor depth goes in too (placed by the method's corrected OAK pose, else the wobbly TF pose).
  bev    - top-down orthographic map, coloured by horizontal distance to the chair footprint
           (floor points dimmed, highest point wins).

  python scripts/render_videos.py CLIP SOURCE OUT_PREFIX [--frame N] [--max-depth 8] [--fps 5]

Writes OUT_PREFIX_{splat,pgm}_{chase,orbit,top}.mp4 and OUT_PREFIX_bev.mp4; with --frame, PNGs of that frame.
"""

import argparse
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import moderngl
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcf.camera import Pinhole  # noqa: E402
from mcf.dataset import FISHEYES, OAKS, Clip  # noqa: E402
from mcf.views import clip_views, posed  # noqa: E402
from pointcloud import H, K, SHOTS, W, chair_outline, look_at, splat  # noqa: E402

CHAIR = (-0.45, 0.30, -0.31, 0.31)  # footprint x0, x1, y0, y1 in base_link (as chair_outline)
TILE = (320, 200)
BG = (23, 18, 15)  # splat's background


def shot_cams():
    return {n: Pinhole(n, W, H, K, look_at(np.array(e, float), t, (1, 0, 0) if n == "top" else (0, 0, 1)))
            for n, (e, t) in SHOTS.items()}


def label(img, text, org=(10, 24), scale=0.6):
    (w, h), b = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    cv2.rectangle(img, (org[0] - 3, org[1] - h - 3), (org[0] + w + 3, org[1] + b), (0, 0, 0), -1)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return img


class Colors:
    """Exposure / white balance from scripts/color_gains.py: image * exp(gain[frame, cam] + fisheye falloff(theta))."""

    def __init__(self, path, clip):
        g = np.load(path)
        self.cams, self.g, self.fall = list(g["cams"]), g["log_gain"], g["falloff"]
        self.th = {}
        for n in self.cams[:len(self.fall)]:
            cam = clip.camera(n)
            yy, xx = np.mgrid[0:cam.height, 0:cam.width]
            ray = cam.unproject(np.stack([xx.ravel(), yy.ravel()], 1).astype(float))
            th = np.arccos(np.clip(ray[:, 2], -1, 1)).reshape(cam.height, cam.width)
            self.th[n] = th

    def __call__(self, img, n, i):
        if n not in self.cams:
            return img
        c = self.cams.index(n)
        lg = self.g[min(i, len(self.g) - 1), c][None, None, :].astype(np.float32)
        if n in self.th and img.shape[:2] == self.th[n].shape:
            t2 = self.th[n] ** 2
            lg = lg + (self.fall[c, 0] * t2 + self.fall[c, 1] * t2 * t2)[..., None]
        return np.clip(img.astype(np.float32) * np.exp(lg), 0, 255).astype(np.uint8)


def feeds(frame, colors=None):
    """2x4 strip of the raw feeds; fisheyes are mounted upside down, so turned upright."""
    tiles = []
    for n in FISHEYES + OAKS:
        t = np.zeros((TILE[1], TILE[0], 3), np.uint8)
        if n in frame.cams:
            img = frame.image(n)
            img = cv2.resize(colors(img, n, frame.i) if colors else img, TILE, interpolation=cv2.INTER_AREA)
            t = cv2.rotate(img, cv2.ROTATE_180) if n in FISHEYES else img
        tiles.append(label(t, n.replace("fisheye_", "").replace("_camera", " oak"), (6, 18), 0.5))
    return np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])])


def frame_views(clip, tf, views, i, out_dir, chair, colors=None, box=None):
    """Per view: (z-depth HxW, posed pinhole, BGR HxWx3): the method's fisheye views, then the OAKs' sensor depth."""
    f = clip[i]
    r = np.load(out_dir / f"{i:06d}.npz")
    out, k = [], 0
    for n in FISHEYES:
        if n not in views:
            continue
        img = f.image(n)
        img = colors(img, n, i) if colors else img
        for v in views[n]:
            pv = posed(v, f.cams[n].base_from_optical)
            if "view_T" in r:
                pv.base_from_optical = r["view_T"][k]
            z = r["views"][k].astype(np.float32)
            z[~v.valid | ~np.isfinite(z)] = 0
            if n in chair:
                z[v.sample(chair[n], cv2.INTER_NEAREST) > 0] = 0
            out.append((z, pv, v.sample(img)))
            k += 1
    for o in OAKS:  # sensor depth, at the method's corrected pose, else the (wobbly) TF pose
        if o in f.cams and (d := f.depth(o)) is not None:
            cam = replace(f.cams[o])
            cam.base_from_optical = r[f"oak_T_{o}"] if f"oak_T_{o}" in r else tf[i].cams[o].base_from_optical
            d = np.where(chair[o] > 0, 0, d) if o in chair else d
            img = f.image(o)
            out.append((np.nan_to_num(d), cam, colors(img, o, i) if colors else img))
    if box is not None:  # drop depth inside a box around the chair + rider (base frame)
        for z, pv, _ in out:
            P = to_base(z, pv)
            z[(P[..., 0] > box[0]) & (P[..., 0] < box[1]) & (P[..., 1] > box[2]) & (P[..., 1] < box[3])
              & (P[..., 2] > box[4]) & (P[..., 2] < box[5])] = 0
    return f, out


def to_base(z, pv):
    h, w = z.shape
    yy, xx = np.mgrid[0:h, 0:w]
    P = pv.rays(np.stack([xx.ravel(), yy.ravel()], 1)) * z.ravel()[:, None]
    T = pv.base_from_optical
    return (P @ T[:3, :3].T + T[:3, 3]).reshape(h, w, 3).astype(np.float32)


def pgm_mask(z, P, step, edge_cm, min_d, max_d, edge_rel=0.0, floor_h=0.0):
    """RammsPGM_WorldPositionOffset's vertex keep test on the decimated grid. edge_rel > 0 (not in the UI) raises the
    limit to edge_rel x depth per grid step, so slanted surfaces far away (floor) don't tear, only real depth jumps.
    floor_h > 0 (not in the UI): never tear between two points within floor_h of the floor (base z = 0)."""
    z, P = z[::step, ::step], P[::step, ::step]
    ok = (z >= min_d) & (z <= max_d)
    keep = ok.copy()
    h, w = z.shape
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)):
        ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
        xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
        nz, nok = z[yd, xd], ok[yd, xd]  # neighbour of each (ys, xs) texel
        lim = np.maximum(edge_cm / 100, edge_rel * z[ys, xs]) * step
        far = np.linalg.norm(P[ys, xs] - P[yd, xd], axis=-1) > lim
        if floor_h:
            far &= ~((np.abs(P[ys, xs, 2]) < floor_h) & (np.abs(P[yd, xd, 2]) < floor_h))
        keep[ys, xs] &= ~(nok & (nz < z[ys, xs]) & far)
    return keep


def grid_tris(h, w):
    ys, xs = np.mgrid[0:h - 1, 0:w - 1]
    i0 = (ys * w + xs).ravel()
    i1, i2 = i0 + 1, i0 + w
    i3 = i2 + 1
    return np.concatenate([np.stack([i0, i2, i1], 1), np.stack([i1, i2, i3], 1)]).astype(np.int32)  # BuildPGMGrid


class PGM:
    def __init__(self):
        self.ctx = moderngl.create_standalone_context(backend="egl")
        self.prog = self.ctx.program(vertex_shader="""#version 330
            in vec3 p; in vec3 c; out vec3 vc; uniform mat4 M;
            void main() { gl_Position = M * vec4(p, 1.0); vc = c; }""", fragment_shader="""#version 330
            in vec3 vc; out vec4 o; void main() { o = vec4(vc, 1.0); }""")
        self.fbo = self.ctx.simple_framebuffer((W, H))
        self.tris = {}

    def render(self, views, cams, step, edge_cm, min_d, max_d, edge_rel=0.0, floor_h=0.0):
        V, T, base = [], [], 0
        for z, pv, col in views:
            P = to_base(z, pv)
            keep = pgm_mask(z, P, step, edge_cm, min_d, max_d, edge_rel, floor_h)
            h, w = keep.shape
            if (h, w) not in self.tris:
                self.tris[(h, w)] = grid_tris(h, w)
            tri = self.tris[(h, w)]
            tri = tri[keep.ravel()[tri].all(1)]
            V.append(np.hstack([P[::step, ::step].reshape(-1, 3), col[::step, ::step].reshape(-1, 3) / 255.0]))
            T.append(tri + base)
            base += h * w
        vbo = self.ctx.buffer(np.concatenate(V).astype("f4").tobytes())
        ibo = self.ctx.buffer(np.concatenate(T).tobytes())
        vao = self.ctx.vertex_array(self.prog, [(vbo, "3f 3f", "p", "c")], ibo)
        self.fbo.use()
        self.ctx.enable(moderngl.DEPTH_TEST)
        out = {}
        for name, cam in cams.items():
            self.prog["M"].write(gl_matrix(cam).T.astype("f4").tobytes())
            self.fbo.clear(*(np.array(BG) / 255.0))
            vao.render()
            img = np.frombuffer(self.fbo.read(), np.uint8).reshape(H, W, 3).copy()  # row 0 = image row 0 (see gl_matrix)
            out[name] = chair_outline(img, cam)
        vao.release(), vbo.release(), ibo.release()
        return out


def gl_matrix(cam, near=0.05, far=60.0):
    """Clip from base: pinhole K into NDC with y_ndc = 2v/H - 1, so glReadPixels rows come out top-first."""
    (fx, _, cx), (_, fy, cy) = cam.K[:2]
    P = np.array([[2 * fx / W, 0, (2 * cx + 1) / W - 1, 0], [0, 2 * fy / H, (2 * cy + 1) / H - 1, 0],
                  [0, 0, (far + near) / (far - near), -2 * far * near / (far - near)], [0, 0, 1, 0]])
    return P @ np.linalg.inv(cam.base_from_optical)


BEV_PX_PER_M, BEV_CENTRE, BEV_MAX = 80.0, (W // 2, H // 2 + 60), 4.0  # forward = image up


def chair_distance(x, y):
    x0, x1, y0, y1 = CHAIR
    return np.hypot(np.maximum(np.maximum(x0 - x, x - x1), 0), np.maximum(np.maximum(y0 - y, y - y1), 0))


def bev_static():
    """Background with distance rings every metre, the chair footprint and a colour bar."""
    v, u = np.mgrid[0:H, 0:W]
    x, y = (BEV_CENTRE[1] - v) / BEV_PX_PER_M, (BEV_CENTRE[0] - u) / BEV_PX_PER_M
    d = chair_distance(x, y)
    img = np.empty((H, W, 3), np.uint8)
    img[:] = BG
    rings = (np.abs(d - np.round(d)) < 0.6 / BEV_PX_PER_M) & (np.round(d) > 0)
    return img, rings


def render_bev(views, static, stride=1, max_z=1.8):
    bg, rings = static
    P = np.concatenate([to_base(z, pv)[::stride, ::stride][z[::stride, ::stride] > 0.05] for z, pv, _ in views])
    P = P[P[:, 2] < max_z]
    P = P[np.argsort(P[:, 2])]  # highest written last
    u = np.round(BEV_CENTRE[0] - P[:, 1] * BEV_PX_PER_M).astype(int)
    v = np.round(BEV_CENTRE[1] - P[:, 0] * BEV_PX_PER_M).astype(int)
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    d = chair_distance(P[ok, 0], P[ok, 1])
    col = cv2.applyColorMap(np.clip(d / BEV_MAX * 255, 0, 255).astype(np.uint8)[:, None], cv2.COLORMAP_TURBO)[:, 0]
    col = np.where((P[ok, 2] < 0.12)[:, None], (col * 0.4).astype(np.uint8), col)  # floor dimmed
    img = bg.copy()
    img[v[ok], u[ok]] = col
    img[rings] = (img[rings] * 0.5 + 110).astype(np.uint8)
    x0, x1, y0, y1 = CHAIR
    cv2.rectangle(img, (int(BEV_CENTRE[0] - y1 * BEV_PX_PER_M), int(BEV_CENTRE[1] - x1 * BEV_PX_PER_M)),
                  (int(BEV_CENTRE[0] - y0 * BEV_PX_PER_M), int(BEV_CENTRE[1] - x0 * BEV_PX_PER_M)), (90, 200, 255), 2)
    cv2.arrowedLine(img, BEV_CENTRE, (BEV_CENTRE[0], BEV_CENTRE[1] - 45), (90, 200, 255), 2, tipLength=0.3)
    bar = cv2.applyColorMap(np.linspace(255, 0, 300).astype(np.uint8)[:, None].repeat(18, 1), cv2.COLORMAP_TURBO)
    img[H - 340:H - 40, W - 110:W - 92] = bar
    for m in range(int(BEV_MAX) + 1):
        label(img, f"{m} m" if m < BEV_MAX else f">={m} m", (W - 84, H - 40 - int(300 * m / BEV_MAX) + 5), 0.45)
    label(img, "distance to chair (rings every 1 m; floor dimmed)", (W - 430, H - 12), 0.5)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("source")
    ap.add_argument("out")
    ap.add_argument("--frame", type=int, default=None, help="one frame as PNGs instead of videos")
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--stride", type=int, default=2, help="splat point stride")
    ap.add_argument("--max-depth", type=float, default=8.0, help="m; RammpUI default is 3")
    ap.add_argument("--min-depth", type=float, default=0.05)
    ap.add_argument("--edge-cm", type=float, default=3.0, help="PGMMaxEdgeStretchCM (cm per grid step)")
    ap.add_argument("--edge-rel", type=float, default=0.0,
                    help="not in RammpUI: also allow edge_rel x depth per grid step (e.g. 0.05); stops far floors tearing")
    ap.add_argument("--floor-h", type=float, default=0.0,
                    help="not in RammpUI: no edge cut between two points within this many m of the floor (e.g. 0.05)")
    ap.add_argument("--decimation", type=int, default=1, help="PGMDecimation")
    ap.add_argument("--colors", help="exposure / white balance gains (scripts/color_gains.py), e.g. CLIP/color/gains.npz")
    ap.add_argument("--chair-box", type=float, nargs=6, metavar=("X0", "X1", "Y0", "Y1", "Z0", "Z1"),
                    help="also drop depth inside this base-frame box (chair + rider), e.g. -0.55 0.7 -0.4 0.4 0.04 1.6")
    ap.add_argument("--keep-chair", action="store_true", help="don't mask the wheelchair + rider (CLIP/chair_mask)")
    a = ap.parse_args()
    clip, out = Clip(a.clip), Path(a.out)
    wob = Path(a.clip) / "frames_wobble.jsonl"
    tf = Clip(a.clip, wob.name) if wob.exists() else clip
    out.parent.mkdir(parents=True, exist_ok=True)
    src = Path(a.clip) / "out" / a.source
    frames = [a.frame] if a.frame is not None else sorted(int(p.stem) for p in src.glob("[0-9]*.npz"))
    views, cams, pgm, static = clip_views(clip), shot_cams(), PGM(), bev_static()
    md = Path(a.clip) / "chair_mask"
    chair = {} if a.keep_chair or not md.is_dir() else {p.stem: cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in md.glob("*.png")}
    colors = Colors(a.colors, clip) if a.colors else None
    title = f"{Path(a.clip).name} / {a.source}"
    pipes = {}
    for i in frames:
        f, vd = frame_views(clip, tf, views, i, src, chair, colors, a.chair_box)
        strip = feeds(f, colors)
        pts = [(to_base(z, pv)[::a.stride, ::a.stride], col[::a.stride, ::a.stride], z[::a.stride, ::a.stride]) for z, pv, col in vd]
        keep = [(zz > a.min_depth) & (zz < a.max_depth) for _, _, zz in pts]
        P = np.concatenate([p[k] for (p, _, _), k in zip(pts, keep)])
        C = np.concatenate([c[k] for (_, c, _), k in zip(pts, keep)])
        frames_out = {f"splat_{n}": chair_outline(splat(P, C, cam), cam) for n, cam in cams.items()}
        frames_out.update({f"pgm_{n}": img for n, img in
                           pgm.render(vd, cams, a.decimation, a.edge_cm, a.min_depth, a.max_depth, a.edge_rel, a.floor_h).items()})
        frames_out["bev"] = render_bev(vd, static)
        for name, img in frames_out.items():
            label(img, f"{title}  [{name.replace('_', ' ')}]  frame {i}")
            full = np.vstack([strip, img])
            if a.frame is not None:
                cv2.imwrite(str(out.parent / f"{out.name}_{name}.png"), full)
                continue
            if name not in pipes:
                pipes[name] = subprocess.Popen(
                    ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{full.shape[0]}",
                     "-r", str(a.fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
                     str(out.parent / f"{out.name}_{name}.mp4")], stdin=subprocess.PIPE)
            pipes[name].stdin.write(full.tobytes())
        print(f"frame {i}: {len(P):,} splat points", flush=True)
    for p in pipes.values():
        p.stdin.close()
        p.wait()
    print("wrote", sorted(f"{out}_{n}" for n in (pipes or frames_out)))


if __name__ == "__main__":
    main()
