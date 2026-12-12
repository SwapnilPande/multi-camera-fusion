#!/usr/bin/env python3
"""Approach BM: approach B (one MapAnything call per frame over all fisheye views + both OAKs, known intrinsics and
fisheye poses, OAK sensor depth) plus sparse metric depth for the fisheye views from feature matches
(CLIP/matches/matches.npz, scripts/match_clip.py):
  tri  cross-camera / cross-frame matches between fisheye views, triangulated with the recorded mounts + odometry
  oak  fisheye<->OAK matches: OAK sensor depth at the OAK pixel, moved onto the fisheye view's ray
Each sparse point is written as `sensor_depth` (2x2 splat, survives the model's nearest resize) into its view.

  envs/mapanything/bin/python scripts/run_bm.py CLIP [--sparse tri,oak] [--oak-pose free|given] [--past N]
      [--perturbed] [--holdout scene_camera] [--past-layout 0,1,2] [--long 518]

Loads the model once. Writes CLIP/out/BM_mapanything[_tags]/<i>.npz (`views`, `view_T`, `oak_T_<oak>`, plus the
model's OAK depth `oak_depth_<oak>`) and summary.json (seconds / peak VRAM per frame, sparse point counts).
"""

import argparse
import functools
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_b import frame_views  # noqa: E402

from mcf.dataset import FISHEYES, OAKS, Clip  # noqa: E402
from mcf.views import clip_views, posed  # noqa: E402


def unit_rays(K, uv):
    r = np.stack([(uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(uv))], 1)
    return r  # z = 1: a point at z-depth d is C + R @ r * d


def triangulate(Ca, Ra, ra, Cb, Rb, rb):
    """Midpoint of two rays (z=1 directions in each camera). Returns z-depths in a, b and the gap (m)."""
    da, db = ra @ Ra.T, rb @ Rb.T  # world directions
    w = Ca - Cb
    aa, bb, ab = (da * da).sum(1), (db * db).sum(1), (da * db).sum(1)
    aw, bw = (da * w).sum(1), (db * w).sum(1)
    den = aa * bb - ab * ab
    za = (ab * bw - bb * aw) / np.maximum(den, 1e-12)
    zb = (aa * bw - ab * aw) / np.maximum(den, 1e-12)
    gap = np.linalg.norm((Ca + da * za[:, None]) - (Cb + db * zb[:, None]), axis=1)
    cosang = ab / np.sqrt(aa * bb)
    return za, zb, gap, np.degrees(np.arccos(np.clip(cosang, -1, 1)))


class Sparse:
    """Sparse metric z-depth points on the fisheye views from the clip's matches: arrays f, c, u, v, z, src
    (src 0 = triangulated, 1 = OAK depth transfer)."""

    def __init__(self, clip, flat, kinds, holdout, masks, cam_T=None, world_T=None, min_conf=0.5, min_angle=2.0,
                 max_gap=0.03, max_z=8.0, temporal=True):
        """cam_T(frame, cam index, name) -> base_from_optical, world_T(frame) -> world_from_base (default: the
        clip's recorded poses and odometry)."""
        cam_T = cam_T or recorded_T(clip, flat)
        world_T = world_T or (lambda j: odom(clip, j))
        z = np.load(Path(clip.root) / "matches" / "matches.npz")
        names = list(z["cams"])
        V = len(flat)
        assert names[:V] == [v.name for _, v in flat], "matches.npz view order differs from the rig layout"
        keep = (z["conf"] >= min_conf) & (temporal | (z["fa"] == z["fb"]))
        fa, ca, fb, cb, uva, uvb = (z[k][keep] for k in ("fa", "ca", "fb", "cb", "uva", "uvb"))
        rows = []
        pose = {}  # (frame, cam index) -> odom_from_cam

        def T(f, c):
            if (f, c) not in pose:
                pose[f, c] = world_T(f) @ cam_T(f, c, names[c])
            return pose[f, c]

        f0 = clip[int(fa.min())]
        Ks = [v.K for _, v in flat] + [f0.cams[n].K if n in f0.cams else None for n in names[V:]]
        fish = np.array([FISHEYES.index(n) for n, _ in flat])
        if "tri" in kinds:  # fe-fe same frame (different fisheyes) and temporal view-view
            m = (ca < V) & (cb < V) & ~((fa == fb) & (fish[np.minimum(ca, V - 1)] == fish[np.minimum(cb, V - 1)]))
            for key, s in groups(m, fa, ca, fb, cb):
                Ta, Tb = T(key[0], key[1]), T(key[2], key[3])
                ra, rb = unit_rays(Ks[key[1]], uva[s]), unit_rays(Ks[key[3]], uvb[s])
                za, zb, gap, ang = triangulate(Ta[:3, 3], Ta[:3, :3], ra, Tb[:3, 3], Tb[:3, :3], rb)
                ok = (ang > min_angle) & (za > 0.2) & (zb > 0.2) & (za < max_z) & (zb < max_z) & (gap < max_gap)
                rows += [(key[0], key[1], uva[s][ok], za[ok], 0), (key[2], key[3], uvb[s][ok], zb[ok], 0)]
        if "oak" in kinds:  # OAK pixel x sensor depth, onto the matched view pixel's ray
            oak_c = [c for c in range(V, len(names)) if names[c] not in holdout]
            for a_is_oak in (True, False):
                co, cf = (ca, cb) if a_is_oak else (cb, ca)
                fo, ff = (fa, fb) if a_is_oak else (fb, fa)
                uo, uf = (uva, uvb) if a_is_oak else (uvb, uva)
                m = np.isin(co, oak_c) & (cf < V)
                for key, s in groups(m, fo, co, ff, cf):
                    D = clip[key[0]].depth(names[key[1]])
                    if D is None:
                        continue
                    if names[key[1]] in masks:
                        D = np.where(masks[names[key[1]]], 0, D)
                    d = robust_depth(D, uo[s])
                    ok = d > 0
                    To, Tf = T(key[0], key[1]), T(key[2], key[3])
                    P = (unit_rays(Ks[key[1]], uo[s][ok]) * d[ok, None]) @ To[:3, :3].T + To[:3, 3]
                    q = (P - Tf[:3, 3]) @ Tf[:3, :3]  # in the fisheye view's optical frame
                    rf = unit_rays(Ks[key[3]], uf[s][ok])
                    zf = (rf * q).sum(1) / (rf * rf).sum(1)  # closest point on the view ray
                    off = np.linalg.norm(q - rf * zf[:, None], axis=1)
                    good = (zf > 0.2) & (zf < max_z) & (off < 0.03 + 0.05 * zf)
                    rows.append((key[2], key[3], uf[s][ok][good], zf[good], 1))
        rows = [r for r in rows if len(r[3])]
        cat = lambda x: np.concatenate(x) if x else np.zeros(0)  # noqa: E731
        self.f = cat([np.full(len(r[3]), r[0]) for r in rows]).astype(int)
        self.c = cat([np.full(len(r[3]), r[1]) for r in rows]).astype(int)
        uv = np.concatenate([r[2] for r in rows]) if rows else np.zeros((0, 2))
        self.u, self.v = uv[:, 0], uv[:, 1]
        self.z = cat([r[3] for r in rows])
        self.src = cat([np.full(len(r[3]), r[4]) for r in rows]).astype(int)
        if masks:  # drop points on chair / rider pixels of the views
            m = np.array([masks.get(v.name, np.zeros(v.valid.shape, bool)) for _, v in flat])
            on = m[self.c, np.clip(np.round(self.v).astype(int), 0, m.shape[1] - 1),
                   np.clip(np.round(self.u).astype(int), 0, m.shape[2] - 1)]
            self.select(~on)

    @classmethod
    def from_t(cls, path):
        """Approach T's sparse points (CLIP/sparse/T<tags>.npz: k = index into its frames, c, u, v, z, src)."""
        z = np.load(path)
        self = cls.__new__(cls)
        self.f = z["frames"][z["k"].astype(int)]
        self.c, self.u, self.v, self.z = z["c"].astype(int), z["u"], z["v"], z["z"]
        self.src = (z["src"] == 1).astype(int)  # T: 0 cross / 1 oak / 2 temporal
        return self

    def counts(self):
        return {"tri": int((self.src == 0).sum()), "oak": int((self.src == 1).sum())}

    def gate(self, f, c, ref, tol, min_pts=20):
        """Drop frame f / view c points whose log depth ratio to the reference (H,W) depth is more than tol from the
        view's offset: the offset in [-0.4, 0.4] with the most points within tol, ties to 0 (the reference's scale may
        be off, its shape is trusted; a median offset follows aliased matches on repetitive texture)."""
        s = np.nonzero((self.f == f) & (self.c == c))[0]
        u = np.clip(np.round(self.u[s]).astype(int), 0, ref.shape[1] - 1)
        v = np.clip(np.round(self.v[s]).astype(int), 0, ref.shape[0] - 1)
        r = ref[v, u]
        lr = np.log(self.z[s] / np.maximum(r, 1e-6))
        off = 0.0
        if (r > 0).sum() >= min_pts:
            grid = np.round(np.arange(-0.4, 0.401, 0.02), 2)
            n = [(np.abs(lr[r > 0] - o) < tol).sum() for o in grid]
            off = grid[np.lexsort((np.abs(grid), -np.array(n)))[0]]
        bad = s[~((r > 0) & (np.abs(lr - off) < tol))]
        self.select(np.isin(np.arange(len(self.z)), bad, invert=True))
        return len(s) - len(bad)

    def scale(self, f, c, depth, min_pts=20):
        """exp(median log(z / depth)) at frame f / view c's points, 1 if fewer than min_pts land on depth > 0."""
        s = (self.f == f) & (self.c == c)
        u = np.clip(np.round(self.u[s]).astype(int), 0, depth.shape[1] - 1)
        v = np.clip(np.round(self.v[s]).astype(int), 0, depth.shape[0] - 1)
        d = depth[v, u].astype(np.float64)
        ok = d > 0
        return float(np.exp(np.median(np.log(self.z[s][ok] / d[ok])))) if ok.sum() >= min_pts else 1.0

    def select(self, keep):
        for k in ("f", "c", "u", "v", "z", "src"):
            setattr(self, k, getattr(self, k)[keep])

    def depth(self, f, c, H, W, spread=0.1):
        """(H,W) z-depth, 0 = none: 2x2 splat, log-mean of the points on a pixel, dropped if they disagree."""
        s = (self.f == f) & (self.c == c)
        out, cnt = np.zeros((H, W)), np.zeros((H, W))
        lo, hi = np.full((H, W), np.inf), np.full((H, W), -np.inf)
        lz = np.log(self.z[s])
        for dy in (0, 1):
            for dx in (0, 1):
                u = np.clip(np.floor(self.u[s]).astype(int) + dx, 0, W - 1)
                v = np.clip(np.floor(self.v[s]).astype(int) + dy, 0, H - 1)
                np.add.at(out, (v, u), lz)
                np.add.at(cnt, (v, u), 1)
                np.minimum.at(lo, (v, u), lz)
                np.maximum.at(hi, (v, u), lz)
        ok = (cnt > 0) & (hi - lo < spread)
        return np.where(ok, np.exp(out / np.maximum(cnt, 1)), 0).astype(np.float32)


def recorded_T(clip, flat):
    def T(j, c, name):
        fr = clip[j]
        if c < len(flat):
            n, v = flat[c]
            return posed(v, fr.cams[n].base_from_optical).base_from_optical
        return fr.cams[name].base_from_optical
    return T


def method_poses(pose_src):
    @functools.lru_cache(maxsize=8)
    def poses_of(j):
        r = np.load(pose_src / f"{j:06d}.npz")
        return {k: r[k] for k in r.files if k in ("view_T", "world_from_base") or k.startswith("oak_T_")}
    return poses_of


def make_world_T(clip, pose_src=None):
    """world_T(j): world_from_base of frame j, from pose_src's world_from_base if it has one, else odometry."""
    poses_of = method_poses(pose_src) if pose_src is not None else None
    if poses_of is not None and "world_from_base" in poses_of(0):
        return lambda j: poses_of(j)["world_from_base"]
    return lambda j: odom(clip, j)


def make_cam_T(clip, flat, pose_src=None, mounts=None):
    """cam_T(j, c, name): base_from_optical of view c (< V) / OAK `name` at frame j, from the method dir pose_src
    (view_T, oak_T_<oak>) if given, else from `mounts` {fisheye: base_from_optical}, else as recorded."""
    V, rec, mounts = len(flat), recorded_T(clip, flat), {} if mounts is None else mounts

    poses_of = method_poses(pose_src)

    def cam_T(j, c, name):
        if pose_src is not None:
            r = poses_of(j)
            if c < V:
                return r["view_T"][c]
            if f"oak_T_{name}" in r:
                return r[f"oak_T_{name}"]
        if c < V and flat[c][0] in mounts:
            return mounts[flat[c][0]] @ flat[c][1].optical_from_view
        return rec(j, c, name)
    return cam_T


def odom(clip, i):
    """odom_from_base as the robot reports it (sim clips carry a noisy copy)."""
    r = clip.records[i]
    return np.array(r.get("odom_noisy") or r["odom_from_base"])


def groups(m, *cols):
    """(key tuple, index array) per distinct key among rows where m."""
    idx = np.nonzero(m)[0]
    if not len(idx):
        return
    keys, inv = np.unique(np.stack([c[idx] for c in cols], 1), axis=0, return_inverse=True)
    order = np.argsort(inv.ravel(), kind="stable")
    for g, part in enumerate(np.split(idx[order], np.cumsum(np.bincount(inv.ravel(), minlength=len(keys)))[:-1])):
        yield tuple(int(x) for x in keys[g]), part


def robust_depth(D, uv, rel=0.05):
    """Sensor depth at pixels, 0 where the 3x3 neighbourhood is invalid or spans an edge."""
    H, W = D.shape
    u = np.clip(np.round(uv[:, 0]).astype(int), 1, W - 2)
    v = np.clip(np.round(uv[:, 1]).astype(int), 1, H - 2)
    nb = np.stack([D[v + dy, u + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)], 1)
    lo, hi = nb.min(1), nb.max(1)
    return np.where((lo > 0.1) & (hi < lo * (1 + rel)), np.median(nb, 1), 0.0)


def masks_for(clip_root, flat, dilate=9):
    """Dilated chair / rider masks {view name | OAK name: bool image} from CLIP/chair_mask ({} if none)."""
    md = Path(clip_root) / "chair_mask"
    raw = {p.stem: cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) > 0 for p in md.glob("*.png")} if md.is_dir() else {}
    k = np.ones((dilate, dilate), np.uint8)
    out = {v.name: cv2.dilate(v.sample(raw[n].astype(np.uint8), cv2.INTER_NEAREST), k) > 0
           for n, v in flat if n in raw}
    out.update({o: cv2.dilate(m.astype(np.uint8), k) > 0 for o, m in raw.items() if o not in FISHEYES})
    return out


def to_size(x, W, H):
    """An OAK item resampled to W x H (the model call needs one image size): image, K, sensor depth."""
    h, w = x[1].shape[:2]
    if (w, h) == (W, H):
        return x
    sx, sy = W / w, H / h
    K = x[2].copy()
    K[0, 0], K[1, 1], K[0, 2], K[1, 2] = K[0, 0] * sx, K[1, 1] * sy, (K[0, 2] + 0.5) * sx - 0.5, (K[1, 2] + 0.5) * sy - 0.5
    d = None if x[4] is None else cv2.resize(x[4], (W, H), interpolation=cv2.INTER_NEAREST)
    return (x[0], cv2.resize(x[1], (W, H), interpolation=cv2.INTER_LINEAR), K, x[3], d, x[5])


def infer(model, items, sd, known, a):
    """One MapAnything call (known: per item, pose given). Returns [(depth, conf)], world_from_cam_pred | None,
    seconds, peak GB."""
    import predict_depth as PD
    import torch
    rgbs = [cv2.cvtColor(x[1], cv2.COLOR_BGR2RGB) for x, _, _ in items]
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.time()
    with torch.inference_mode():
        res, c2w = PD.mapanything(model, rgbs, np.stack([x[2] for x, _, _ in items]),
                                  np.stack([x[3] for x, _, _ in items]), known, sd, a.long, a.minibatch)
    torch.cuda.synchronize()
    return res, c2w, time.time() - t0, torch.cuda.max_memory_allocated() / 2**30


def calibrate(model, frame_items, flat, V, recorded, a):
    """Fisheye mount rotations from MapAnything: on each frame only the first fisheye's views have a given pose (the
    OAKs are free; their sensor depth sets the scale); every other view's predicted pose gives its fisheye's mount.
    Robust mean over views and frames; translations stay as recorded (MapAnything's are off by ~8 cm on synth60).
    Returns {fisheye: base_from_optical}, per-fisheye spread (deg)."""
    from scipy.spatial.transform import Rotation
    anchor = flat[0][0]
    est = {}
    for items in frame_items:
        known = np.array([not x[5] and k < V and flat[k][0] == anchor for x, _, k in items])
        H, W = items[0][0][1].shape[:2]
        sd = np.stack([x[4] if (x[5] and x[4] is not None) else np.zeros((H, W), np.float32) for x, _, _ in items])
        _, c2w, _, _ = infer(model, items, sd, known, a)
        for (x, _, k), T in zip(items, c2w):
            if not x[5] and flat[k][0] != anchor:
                est.setdefault(flat[k][0], []).append(T @ np.linalg.inv(flat[k][1].optical_from_view))
    mounts, spread = {}, {}
    for n, Ts in est.items():
        Ts = np.stack(Ts)
        R = Rotation.from_matrix(Ts[:, :3, :3])
        dev = (R * R.mean().inv()).magnitude()
        ok = dev <= max(3 * np.median(dev), np.radians(0.5))
        M = np.eye(4)
        M[:3, :3] = R[ok].mean().as_matrix()
        M[:3, 3] = recorded[n][:3, 3]
        mounts[n], spread[n] = M, float(np.degrees(np.median(dev)))
    return mounts, spread


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--sparse", default="tri,oak", help="comma list of tri, oak; 'none' = plain B")
    ap.add_argument("--t-sparse", default=None, help="use approach T's sparse points (CLIP/sparse/T<tags>.npz) instead")
    ap.add_argument("--gate", type=float, default=0.0,
                    help="two passes: drop sparse points off the no-sparse pass by more than this |log| (0 = off)")
    ap.add_argument("--calib", type=int, default=0, help="estimate fisheye mounts with MapAnything on N frames first")
    ap.add_argument("--no-temporal", action="store_true", help="no cross-frame triangulation")
    ap.add_argument("--post-scale", action="store_true",
                    help="rescale each output view by the median ratio of its sparse points to it")
    ap.add_argument("--poses-from", default=None, help="method under CLIP/out whose view_T / oak_T_* are the given poses")
    ap.add_argument("--oak-pose", choices=["free", "given"], default="given")
    ap.add_argument("--view-pose", choices=["given", "pred"], default="given",
                    help="view_T written out: the input poses, or MapAnything's own estimate of them")
    ap.add_argument("--free-oak", action="append", default=[], help="this OAK's pose is free (others as --oak-pose)")
    ap.add_argument("--past", type=int, default=0, help="also feed the fisheye views of N earlier frames")
    ap.add_argument("--stride", type=int, default=2, help="frame gap between past frames")
    ap.add_argument("--past-layout", default="0,1,2", help="view indices (mcf.views.LAYOUT) used for past frames")
    ap.add_argument("--long", type=int, default=518, help="model input long side (multiple of 14)")
    ap.add_argument("--minibatch", type=int, default=4)
    ap.add_argument("--holdout", action="append", default=[], help="OAK whose depth is not fed in (for scoring)")
    ap.add_argument("--perturbed", action="store_true")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--frames", default=None, help="slice a:b:c")
    a = ap.parse_args()
    kinds = [] if a.sparse == "none" or a.t_sparse else a.sparse.split(",")
    clip = Clip(a.clip, "frames_wobble.jsonl" if a.perturbed else "frames.jsonl")
    play = [int(x) for x in a.past_layout.split(",")]
    src = "T" if a.t_sparse else ("+".join(kinds) if kinds else "nosparse")
    free = set(OAKS) if a.oak_pose == "free" else set(a.free_oak)
    tags = "".join(["_" + src, f"_g{a.gate:g}" if a.gate else "", f"_oak{a.oak_pose}",
                    "".join(f"_free-{o.split('_')[0]}" for o in a.free_oak if a.oak_pose == "given"),
                    f"_past{a.past}" if a.past else "", "" if a.long == 518 else f"_L{a.long}",
                    f"_P-{a.poses_from}" if a.poses_from else "", f"_cal{a.calib}" if a.calib else "",
                    "_ps" if a.post_scale else "", "_notemp" if a.no_temporal else "",
                    "_vpred" if a.view_pose == "pred" else "", "_pert" if a.perturbed else "",
                    "".join(f"_no-{h.split('_')[0]}" for h in a.holdout)])
    out = Path(a.clip) / "out" / f"BM_mapanything{tags}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"out: {out.name}", flush=True)
    views = clip_views(clip)
    flat = [(n, v) for n in FISHEYES if n in views for v in views[n]]
    nv, V = (len(views[flat[0][0]]) if flat else 1), len(flat)
    masks = masks_for(a.clip, flat)
    mounts = {}  # fisheye -> base_from_optical from --calib (filled in below)
    pose_src = Path(a.clip) / "out" / a.poses_from if a.poses_from else None
    cam_T, world_T = make_cam_T(clip, flat, pose_src, mounts), make_world_T(clip, pose_src)

    def views_of(j, world_from_base, holdout):
        """frame_views of frame j (OAK inputs masked and at the view size), placed by cam_T."""
        xs = frame_views(clip[j], views, world_from_base, holdout)
        xs = [(x[0], x[1], x[2], world_from_base @ cam_T(j, k, x[0]), x[4], x[5]) for k, x in enumerate(xs)]
        H, W = xs[0][1].shape[:2]
        xs = [(*x[:4], np.where(masks[x[0]], 0, x[4]), x[5]) if (x[5] and x[4] is not None and x[0] in masks) else x
              for x in xs]  # no OAK depth on the chair / rider
        return [to_size(x, W, H) for x in xs]

    import predict_depth as PD
    model = PD.load_mapanything()
    if a.calib:
        cal = np.linspace(0, len(clip) - 1, a.calib).round().astype(int)
        cal_mounts, spread = calibrate(model, [[(x, j, k) for k, x in enumerate(views_of(j, np.eye(4), a.holdout))]
                                           for j in cal], flat, V,
                                  {n: clip[0].cams[n].base_from_optical for n in views}, a)
        mounts.update(cal_mounts)  # cam_T reads this dict
        (out / "mounts.json").write_text(json.dumps({"frames": cal.tolist(), "spread_deg": spread,
                                                      "mounts": {n: M.tolist() for n, M in cal_mounts.items()}}, indent=1))
        print("calibrated mounts, spread deg:", {n[8:]: round(x, 2) for n, x in spread.items()}, flush=True)
    sp = (Sparse.from_t(a.t_sparse) if a.t_sparse else
          Sparse(clip, flat, kinds, a.holdout, masks, cam_T, world_T, temporal=not a.no_temporal) if kinds else None)
    if sp:
        print(f"sparse points: {sp.counts()}", flush=True)
    frames = range(len(clip))[slice(*[int(x) if x else None for x in a.frames.split(":")])] if a.frames else range(len(clip))
    summ = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else {"frames": {}}
    for i in list(frames)[::a.every]:
        if (out / f"{i:06d}.npz").exists():
            continue
        world = np.linalg.inv(world_T(i))  # world = this frame's base_link
        cur = views_of(i, np.eye(4), a.holdout)
        H, W = cur[0][1].shape[:2]
        items = [(x, i, k) for k, x in enumerate(cur)]  # (item, frame, index in frame_views)
        for p in range(1, a.past + 1):
            j = i - p * a.stride
            if j < 0:
                break
            items += [(x, j, k) for k, x in enumerate(views_of(j, world @ world_T(j), ["all"]))
                      if not x[5] and k % nv in play]
        zero = np.zeros((H, W), np.float32)
        known = np.array([not (x[5] and x[0] in free) for x, _, _ in items])
        oak_sd = [(zero if x[4] is None else x[4]) if x[5] else zero for x, _, _ in items]
        dt = vram = 0.0
        kept = None
        if sp is not None and a.gate:
            res, _, t, g = infer(model, items, np.stack(oak_sd), known, a)
            dt, vram = dt + t, max(vram, g)
            kept = sum(sp.gate(fr, k, d, a.gate) for (x, fr, k), (d, _) in zip(items, res) if not x[5])
        sd = np.stack([sp.depth(fr, k, H, W) if (sp is not None and not x[5]) else s
                       for (x, fr, k), s in zip(items, oak_sd)])
        res, c2w, t, g = infer(model, items, sd, known, a)
        dt, vram = dt + t, max(vram, g)
        depth = np.zeros((V, H, W), np.float16)
        oak_T = {}
        given = np.array([x[3] for x in cur[:V]]).reshape(V, 4, 4)
        pred = given if c2w is None else c2w[:V]
        for q, ((x, fr, k), (d, _)) in enumerate(zip(items, res)):
            if fr != i:
                continue
            if x[5]:
                oak_T[f"oak_T_{x[0]}"] = c2w[q] if (x[0] in free and c2w is not None) else x[3]
                oak_T[f"oak_depth_{x[0]}"] = np.nan_to_num(d, nan=0, posinf=0, neginf=0).astype(np.float16)
            else:
                d = np.nan_to_num(d, nan=0, posinf=0, neginf=0)
                depth[k] = d * (sp.scale(i, k, d) if (a.post_scale and sp is not None) else 1.0)
        np.savez_compressed(out / f"{i:06d}.npz", views=depth, view_T=pred if a.view_pose == "pred" else given,
                            view_T_pred=pred, **oak_T)
        nsp = int(sum((sd[q] > 0).sum() for q, (x, _, _) in enumerate(items) if not x[5]) / 4)
        summ["frames"][str(i)] = {"images": len(items), "s": round(dt, 2), "vram_gb": round(vram, 2), "sparse_px": nsp,
                                  "gate_kept": kept}
        print(f"frame {i}: {len(items)} images, {nsp} sparse px/4 (gate kept {kept}), {dt:.1f} s, {vram:.1f} GB",
              flush=True)
    fr = summ["frames"].values()
    summ.update(sparse=sp.counts() if sp else {}, s_per_frame=float(np.median([x["s"] for x in fr])),
                vram_gb=float(max(x["vram_gb"] for x in fr)), args=vars(a))
    (out / "summary.json").write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
