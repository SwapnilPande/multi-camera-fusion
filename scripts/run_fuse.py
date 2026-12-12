#!/usr/bin/env python3
"""TSDF fusion of a method's per-view depths (+ OAK sensor depth), rendered back into every view.

Overlapping views that disagree are averaged and points another view looks through are carved away, so the
output has no doubled surfaces or floaters and its seams agree by construction. Only surface seen by >= 2 views
(an OAK counts --oak-weight times) is kept: accuracy over coverage (holes where one view alone sees, e.g. the
floor right at the chair). Same output format as the
input method, so evaluate.py / render_videos.py / export_ui_bag.py work on it unchanged.

  python scripts/run_fuse.py CLIP METHOD [--voxel 0.03] [--trunc 4] [--oak-weight 3] [--weight-min 1] [--fill none|all|agreed]
      [--stereo NAME [--stereo-weight 3]]
      [--window W --poses-from C_METHOD]

OAKs: only those the method used (it has oak_T_<oak>), so a held-out OAK stays held out; --all-oaks adds the
rest at their TF pose (frames_wobble.jsonl on sim clips, never the true pose). Chair pixels (CLIP/chair_mask) are not integrated.
--window integrates neighbouring frames too, placed by world_from_base of --poses-from (offline: uses future frames).
Writes CLIP/out/<METHOD>_F<tags>/<i>.npz.
"""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import open3d.core as o3c

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcf.clean import free_space  # noqa: E402
from mcf.dataset import FISHEYES, OAKS, Clip  # noqa: E402
from mcf.views import clip_views  # noqa: E402

CPU = o3c.Device("CPU:0")


def tensor(a, dtype=o3c.float64):
    return o3c.Tensor(np.ascontiguousarray(a), dtype)


def fuse(images, voxel, trunc, max_depth):
    """images: [(z-depth HxW float32, K 3x3, base_from_optical 4x4, repeats)] -> VoxelBlockGrid."""
    vbg = o3d.t.geometry.VoxelBlockGrid(("tsdf", "weight"), (o3c.float32, o3c.float32), ((1), (1)),
                                        voxel, 16, 60000, CPU)
    for z, K, T, reps in images:
        zs = z[::4, ::4]  # compute_unique_block_coordinates samples every 4th pixel (stride=4)
        if not ((zs > 0) & (zs < max_depth)).any():  # Open3D aborts on an image that touches no block
            continue
        depth = o3d.t.geometry.Image(tensor(z.astype(np.float32), o3c.float32))
        Kt, Et = tensor(K), tensor(np.linalg.inv(T))
        blocks = vbg.compute_unique_block_coordinates(depth, Kt, Et, 1.0, max_depth, trunc)
        for _ in range(reps):
            vbg.integrate(blocks, depth, Kt, Et, 1.0, max_depth, trunc)
    return vbg


def surface(vbg, weight_min):
    """The fused surface as an Embree scene (Open3D's TSDF ray_cast can hang on large grids)."""
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(vbg.extract_triangle_mesh(weight_threshold=weight_min))
    return scene


def render(scene, cam_rays, T, max_depth):
    """z-depth of the surface along a view's z=1 rays (t_hit is then z itself)."""
    o = np.broadcast_to(T[:3, 3], cam_rays.shape)
    d = cam_rays @ T[:3, :3].T
    t = scene.cast_rays(o3c.Tensor(np.concatenate([o, d], -1).astype(np.float32)))["t_hit"].numpy()
    return np.where(np.isfinite(t) & (t < max_depth), t, 0)


def close_holes(z, valid, max_px):
    """Fill hole components of <= max_px pixels with the mean depth around them (growing window)."""
    hole = ((z == 0) & valid).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(hole, connectivity=8)
    small = np.isin(lab, np.nonzero(stats[:, cv2.CC_STAT_AREA] <= max_px)[0]) & (hole > 0)
    if not small.any():
        return z
    zf = z.astype(np.float32)
    filled = zf.copy()
    for r in (1, 2, 3, 5):  # grow the window until the small holes are covered
        k = 2 * r + 1
        num = cv2.blur(zf, (k, k))
        den = cv2.blur((zf > 0).astype(np.float32), (k, k))
        avg = np.where(den > 0.3, num / np.maximum(den, 1e-6), 0)
        todo = small & (filled == 0)
        filled[todo] = avg[todo]
    return filled


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("method")
    ap.add_argument("--voxel", type=float, default=0.03)
    ap.add_argument("--trunc", type=float, default=4.0, help="truncation in voxels")
    ap.add_argument("--oak-weight", type=int, default=3, help="OAK depth integrated this many times")
    ap.add_argument("--weight-min", type=float, default=1.0,
                    help="keep surface where weight > this; one view adds 1, so the default 1 = seen by >= 2 views "
                         "(a consensus filter: 0.5 keeps single-view surface, +13 pts coverage but abs_rel 0.052 -> 0.074)")
    ap.add_argument("--max-depth", type=float, default=8.0)
    ap.add_argument("--all-oaks", action="store_true")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--coarse", type=float, default=0.0,
                    help="also fuse at this voxel size (m) and use it where the fine surface has a hole: views that "
                         "disagree by more than the fine truncation (far range) still meet the >= 2-view rule there")
    ap.add_argument("--close", type=int, default=0, help="fill holes of at most this many px from their neighbours")
    ap.add_argument("--min-island", type=int, default=0,
                    help="drop surface fragments of at most this many px per view (half are >10%% off; they read as speckle)")
    ap.add_argument("--stereo", metavar="NAME", help="also integrate dense stereo depth CLIP/stereo/NAME (scripts/run_stereo.py) "
                    "where its sigma < --stereo-sig, --stereo-weight times; only frames that have it are processed")
    ap.add_argument("--stereo-weight", type=int, default=3)
    ap.add_argument("--stereo-sig", type=float, default=0.05)
    ap.add_argument("--window", type=int, default=0, help="also integrate frames i-W..i+W (needs --poses-from)")
    ap.add_argument("--poses-from", help="method dir whose npz carry world_from_base (e.g. a C run)")
    ap.add_argument("--fill", choices=("none", "all", "agreed"), default="none",
                    help="where the fused surface has a hole keep the input depth: everywhere, or only where another "
                         "view agrees with it (mcf.clean.free_space support)")
    a = ap.parse_args()
    if a.window and not a.poses_from:
        ap.error("--window needs --poses-from")
    wob = Path(a.clip) / "frames_wobble.jsonl"  # sim: the poses the robot would report; frames.jsonl there is truth
    clip = Clip(a.clip, wob.name) if wob.exists() else Clip(a.clip)
    src = Path(a.clip) / "out" / a.method
    tag = f"_F{a.voxel * 100:g}cm_t{a.trunc:g}_o{a.oak_weight}" + ("_allo" if a.all_oaks else "") + ("" if a.fill == "none" else f"_fill{a.fill}") + \
        (f"_st{a.stereo}w{a.stereo_weight}" if a.stereo else "") + \
        (f"_w{a.window}" if a.window else "") + (f"_c{a.coarse * 100:g}" if a.coarse else "") + \
        (f"_cl{a.close}" if a.close else "") + (f"_mi{a.min_island}" if a.min_island else "")
    dst = Path(a.clip) / "out" / (a.method + tag)
    dst.mkdir(parents=True, exist_ok=True)
    views = clip_views(clip)
    flat = [(n, v) for n in FISHEYES if n in views for v in views[n]]
    md = Path(a.clip) / "chair_mask"
    chair = {p.stem: cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) > 0 for p in md.glob("*.png")} if md.is_dir() else {}
    vchair = [v.sample(chair[n].astype(np.uint8), cv2.INTER_NEAREST) > 0 if n in chair else np.zeros_like(v.valid)
              for n, v in flat]
    yy, xx = np.mgrid[0:flat[0][1].height, 0:flat[0][1].width]
    rays = [v.rays(np.stack([xx.ravel(), yy.ravel()], 1)).reshape(v.height, v.width, 3) for _, v in flat]
    have = sorted(int(p.stem) for p in src.glob("[0-9]*.npz"))
    poses = Path(a.clip) / "out" / a.poses_from if a.poses_from else None

    def world(j):
        return np.load(poses / f"{j:06d}.npz")["world_from_base"] if poses else np.eye(4)

    def images(j):
        """Frame j's views + OAKs as (z, K, world_from_optical, repeats)."""
        f, r, W = clip[j], np.load(src / f"{j:06d}.npz"), world(j)
        out = [(np.where(v.valid & ~ch & np.isfinite(d) & (d > 0.05), d, 0), v.K, W @ T, 1)
               for (n, v), d, T, ch in zip(flat, r["views"].astype(np.float32), r["view_T"], vchair)]
        for o in OAKS:
            if o in f.cams and (f"oak_T_{o}" in r or a.all_oaks) and (d := f.depth(o)) is not None:
                T = r[f"oak_T_{o}"] if f"oak_T_{o}" in r else f.cams[o].base_from_optical
                d = np.where(chair[o], 0, d) if o in chair else d
                out.append((np.nan_to_num(d).astype(np.float32), f.cams[o].K, W @ T, a.oak_weight))
        if a.stereo:
            st = np.load(Path(a.clip) / "stereo" / a.stereo / f"{j:06d}.npz")
            for (n, v), z, sg, T, ch in zip(flat, st["z"].astype(np.float32), st["sig"].astype(np.float32), r["view_T"], vchair):
                ok = v.valid & ~ch & np.isfinite(z) & (z > 0.05) & (sg < a.stereo_sig)
                out.append((np.where(ok, z, 0).astype(np.float32), v.K, W @ T, a.stereo_weight))
        return out

    if a.stereo:
        have = [i for i in have if (Path(a.clip) / "stereo" / a.stereo / f"{i:06d}.npz").exists()]
    for i in have[::a.every]:
        r = dict(np.load(src / f"{i:06d}.npz"))
        D = r["views"].astype(np.float32)
        cur = images(i)
        imgs = cur + [im for j in have if 0 < abs(j - i) <= a.window for im in images(j)]
        vbg = fuse(imgs, a.voxel, a.trunc, a.max_depth)
        scene = surface(vbg, a.weight_min)
        # a window can carve thin near obstacles (most views miss them, poses are off by ~a voxel): never let it
        # remove what the current frame alone sees clearly nearer
        near = surface(fuse(cur, a.voxel, a.trunc, a.max_depth), a.weight_min) if a.window else None
        coarse = surface(fuse(imgs, a.coarse, a.trunc, a.max_depth), a.weight_min) if a.coarse else None
        if a.fill == "agreed" or a.window:
            cams = []
            for (n, v), T in zip(flat, r["view_T"]):
                c = replace(v)
                c.base_from_optical = T
                cams.append(c)
            agreed = [S > 0 for S, _ in free_space(D, cams, [v.valid & (d > 0.05) & ~ch for (_, v), d, ch in zip(flat, D, vchair)])]
        out = np.zeros_like(D)
        Wi = world(i)
        for k, ((n, v), T) in enumerate(zip(flat, r["view_T"])):
            z = np.where(v.valid, render(scene, rays[k], Wi @ T, a.max_depth), 0)
            if near is not None:
                zn = np.where(v.valid, render(near, rays[k], Wi @ T, a.max_depth), 0)
                z = np.where((zn > 0) & ((z == 0) | (zn < z * 0.9)), zn, z)
                z = np.where(agreed[k] & (D[k] > 0.05) & ((z == 0) | (D[k] < z * 0.9)), D[k], z)  # seen by 2 views
            if coarse is not None:
                z = np.where(z == 0, np.where(v.valid, render(coarse, rays[k], Wi @ T, a.max_depth), 0), z)
            if a.close:
                z = close_holes(z, v.valid, a.close)
            if a.min_island:
                _, lab, st, _ = cv2.connectedComponentsWithStats((z > 0).astype(np.uint8), connectivity=4)
                z = np.where(st[:, cv2.CC_STAT_AREA][lab] <= a.min_island, 0, z)
            hole = z == 0
            if a.fill == "agreed":
                hole &= agreed[k]
            out[k] = np.where(hole & (a.fill != "none"), D[k], z)
        r["views"] = out.astype(np.float16)
        np.savez_compressed(dst / f"{i:06d}.npz", **r)
        print(f"frame {i}: {vbg.hashmap().size()} blocks, kept {np.mean(out > 0):.1%} of view pixels", flush=True)
    print(dst)


if __name__ == "__main__":
    main()
