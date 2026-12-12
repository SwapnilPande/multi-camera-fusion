#!/usr/bin/env python3
"""Shared feature matches over a clip: fisheye rig views and OAK colour images, same frame and across frames.

  envs/match/bin/python scripts/match_clip.py CLIP --model M [--perturbed] [--matcher disk|loftr] [--window 3]

Images ("cams"): the rig views of mcf/views.py (FISHEYES x LAYOUT order, 640x400 pinhole, named `<fisheye>/<k>`,
the same order as `views` in CLIP/pred/<model>/<i>.npz), then the OAK colour images (`scene_camera`,
`wrist_camera`, native pixels).

Pairs (unordered, each considered once), kept when the predicted overlap is >= --min-overlap and then the
best --max-pairs per source image and kind:
  kind 0 fe-fe     same frame, views of two different fisheyes
  kind 1 fe-oak    same frame, a fisheye view and an OAK colour image
  kind 2 oak-oak   same frame, scene <-> wrist
  kind 3 temporal  frames fa < fb <= fa + --window, any two images (same view included)
Views of the same fisheye in the same frame are never paired (shared centre: no parallax, no information).
Overlap prediction: approach A's scaled depth if CLIP/out/A_<model>... exists, else the raw model; OAK sensor
depth; odometry poses and recorded mounts. It only selects pairs: matches themselves are image-only.
Chair masking: keypoints on the chair body are dropped: chair_mask/<cam>.png when the clip has it (sim; resampled
into the views, dilated), else view pixels whose mono depth is < 0.3 m and OAK pixels with 0 < sensor depth < 0.3 m.
View keypoints outside the fisheye's image circle (eroded) are dropped too.
Verification: per pair, a fundamental matrix by MAGSAC (--ransac-px); pairs with < --min-inliers inliers dropped.

Matchers: `disk` = kornia DISK (--max-kp per image) + LightGlue (default). `loftr` = kornia LoFTR indoor, detector-free
semi-dense (best --max-kp per pair by confidence; for low-texture scenes). Same output format either way.

Output CLIP/matches/matches.npz (CLIP/matches/matches_<matcher>.npz for non-default matchers), one row per match:
  cams (C,) str             image names, indices for ca / cb
  fa, fb (N,) int32         clip frame index (frames.jsonl line = pred file stem); kind 3 has fa < fb
  ca, cb (N,) int32         image index into cams
  uva, uvb (N,2) float32    pixel (x, y) in image a / b (view pixels for rig views, native for OAKs)
  conf (N,) float32         matcher score (LightGlue score / LoFTR confidence)
  kind (N,) uint8           pair kind (above); kinds (4,) str gives the names
  pair (N,) int32           row of pairs
  pairs (P,4) int32         fa ca fb cb per pair; pair_overlap (P,) float32 predicted overlap fraction
  info                      json str: matcher, arguments, frames file, seconds
Layout: views = mcf.views.clip_views(clip) (nominal meta.json mounts, whatever the frames file; = pred/ layout;
info["layout"] = "nominal"). To use: view k of fisheye n at frame i is posed(views[n][k],
clip[i].cams[n].base_from_optical) with clip opened on the frames file you trust (a Pinhole; .rays(uv)); OAKs are
clip[i].cams[oak]. Raw fisheye pixel of a view pixel: view.map_x/map_y[v, u].
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_c import init_state, load_pred, setup  # noqa: E402

from mcf.bundle import cam_T, grid, rays  # noqa: E402

KINDS = ["fe-fe", "fe-oak", "oak-oak", "temporal"]


def world_T(st, rig, k, c):
    R, t = cam_T(st, rig, np.array([k]), np.array([c]))
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R[0], t[0]
    return st.W[k] @ T


def pair_kind(ka, ca, kb, cb, V):
    if ka != kb:
        return 3
    return int(ca >= V) + int(cb >= V)


class Disk:
    def __init__(self, dev, max_kp):
        import kornia.feature as KF
        self.dev, self.max_kp = dev, max_kp
        self.disk = KF.DISK.from_pretrained("depth").to(dev).eval()
        self.lg = KF.LightGlue("disk").to(dev).eval()

    def features(self, img, mask):
        x = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)[None].float().div(255).to(self.dev)
        with torch.inference_mode():
            f = self.disk(x, n=self.max_kp, pad_if_not_divisible=True)[0]
        kp, desc = f.keypoints.cpu().numpy(), f.descriptors
        ki = np.clip(np.round(kp).astype(int), 0, [mask.shape[1] - 1, mask.shape[0] - 1])
        keep = mask[ki[:, 1], ki[:, 0]]
        return kp[keep], desc[torch.from_numpy(keep).to(self.dev)], img.shape[1::-1]

    def match(self, fa, fb):
        (k0, d0, s0), (k1, d1, s1) = fa, fb
        if len(k0) < 8 or len(k1) < 8:
            return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
        inp = {"image0": {"keypoints": torch.from_numpy(k0)[None].to(self.dev), "descriptors": d0[None],
                          "image_size": torch.tensor([s0], device=self.dev)},
               "image1": {"keypoints": torch.from_numpy(k1)[None].to(self.dev), "descriptors": d1[None],
                          "image_size": torch.tensor([s1], device=self.dev)}}
        with torch.inference_mode():
            r = self.lg(inp)
        mm, sc = r["matches"][0].cpu().numpy(), r["scores"][0].cpu().numpy()
        return k0[mm[:, 0]], k1[mm[:, 1]], sc


class Loftr:
    """kornia LoFTR (indoor weights): detector-free semi-dense matches, for low-texture scenes."""

    def __init__(self, dev, max_kp):
        import kornia.feature as KF
        self.dev, self.max_kp = dev, max_kp
        self.model = KF.LoFTR(pretrained="indoor_new").to(dev).eval()

    def features(self, img, mask):
        g = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)).float().div(255)[None, None].to(self.dev)
        return g, mask

    def match(self, fa, fb):
        (ga, ma), (gb, mb) = fa, fb
        with torch.inference_mode():
            r = self.model({"image0": ga, "image1": gb})
        ka, kb, c = (r[k].cpu().numpy() for k in ("keypoints0", "keypoints1", "confidence"))
        ia = np.clip(np.round(ka).astype(int), 0, [ma.shape[1] - 1, ma.shape[0] - 1])
        ib = np.clip(np.round(kb).astype(int), 0, [mb.shape[1] - 1, mb.shape[0] - 1])
        keep = ma[ia[:, 1], ia[:, 0]] & mb[ib[:, 1], ib[:, 0]]
        if keep.sum() > self.max_kp:
            keep[np.nonzero(keep)[0][np.argsort(-c[keep])[self.max_kp:]]] = False
        return ka[keep], kb[keep], c[keep]


def chair_masks(clip_root, flat, oaks):
    """{image index: bool mask of chair pixels} from chair_mask/<cam>.png, or {} when the clip has none."""
    d = Path(clip_root) / "chair_mask"
    if not d.exists():
        return {}
    k = np.ones((9, 9), np.uint8)
    raw = {p.stem: cv2.dilate(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE), k) > 0 for p in d.glob("*.png")}
    out = {c: v.sample(raw[n].astype(np.uint8), cv2.INTER_NEAREST) > 0 for c, (n, v) in enumerate(flat) if n in raw}
    out.update({len(flat) + j: raw[o] for j, o in enumerate(oaks) if o in raw})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--model", required=True, help="depth cache used to predict overlap (CLIP/pred/<model>)")
    ap.add_argument("--perturbed", action="store_true", help="predict overlap with frames_wobble.jsonl poses")
    ap.add_argument("--frames", default=None, help="slice a:b:c of the predicted frames")
    ap.add_argument("--matcher", choices=["disk", "loftr"], default="disk")
    ap.add_argument("--window", type=int, default=3, help="temporal pairs up to this many frames apart")
    ap.add_argument("--max-pairs", type=int, default=4, help="per source image and kind")
    ap.add_argument("--min-overlap", type=float, default=0.1)
    ap.add_argument("--max-kp", type=int, default=2048)
    ap.add_argument("--ransac-px", type=float, default=3.0)
    ap.add_argument("--min-inliers", type=int, default=12)
    a = ap.parse_args()
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clip, frames, flat, rig, oaks, fes, init = setup(a.clip, a.model, a.perturbed, (), a.frames)
    st, _ = init_state(clip, frames, flat, rig, oaks, fes, init, a.perturbed)
    V, C, F = rig.V, rig.V + len(oaks), len(frames)
    names = [v.name for _, v in flat] + oaks
    chair = chair_masks(clip.root, flat, oaks)
    print(f"{F} frames x {C} images; overlap from {init or 'raw ' + a.model}; chair mask: {bool(chair)}", flush=True)
    M = Disk(dev, a.max_kp) if a.matcher == "disk" else Loftr(dev, a.max_kp)

    feats, samples, depth = {}, {}, {}

    def load(k):
        """Features (masked), depth at 1/4 res and sample points (world) of every image of frame k."""
        fr = clip[frames[k]]
        pred = load_pred(clip, a.model, frames[k])
        h, w = pred.shape[1:]
        vv, uu = np.mgrid[0:h, 0:w]
        imgs = {n: fr.image(n) for n in fes}
        for c in range(C):
            if c < V:
                n, view = flat[c]
                s = st.s[k, c]
                d = pred[c] * np.exp(s[0] + s[1] * (2 * uu / (w - 1) - 1) + s[2] * (2 * vv / (h - 1) - 1))
                img = view.sample(imgs[n])
                mask = cv2.erode(view.valid.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
                mask &= ~chair[c] if c in chair else d > 0.3
                d[~view.valid] = 0
            else:
                d = fr.depth(oaks[c - V])
                img = fr.image(oaks[c - V])
                d = np.zeros(img.shape[:2], np.float32) if d is None else d
                mask = ~chair[c] if c in chair else ~((d > 0) & (d < 0.3))
            if c in chair:
                d = np.where(chair[c], 0, d)
            depth[k, c] = d[::4, ::4].astype(np.float16)
            u, v = grid(*d.shape, 24)
            ok = (d[v, u] > 0.3) & (d[v, u] < 8)
            T = world_T(st, rig, k, c)
            samples[k, c] = (rays(rig, np.full(ok.sum(), c), np.c_[u[ok], v[ok]]) * d[v[ok], u[ok], None]) @ T[:3, :3].T + T[:3, 3]
            feats[k, c] = M.features(img, mask)

    def overlap(ka, ca, kb, cb):
        """Fraction of image a's sample points seen by image b (in front, inside, not occluded by b's depth)."""
        P = samples[ka, ca]
        Tb = np.linalg.inv(world_T(st, rig, kb, cb))
        q = P @ Tb[:3, :3].T + Tb[:3, 3]
        z = np.maximum(q[:, 2], 1e-6)
        u = np.round((rig.K[cb, 0] * q[:, 0] / z + rig.K[cb, 2]) / 4).astype(int)
        v = np.round((rig.K[cb, 1] * q[:, 1] / z + rig.K[cb, 3]) / 4).astype(int)
        db = depth[kb, cb]
        ins = (q[:, 2] > 0.1) & (u >= 0) & (u < db.shape[1]) & (v >= 0) & (v < db.shape[0])
        dz = db[v[ins], u[ins]].astype(float)
        vis = (dz > 0) & (np.abs(np.log(np.maximum(dz, 1e-3) / z[ins])) < 0.25)
        return vis.sum() / max(1, len(P))

    out = {k: [] for k in ("fa", "ca", "fb", "cb", "uva", "uvb", "conf", "kind", "pair")}
    pairs, pair_ov = [], []
    n_cand = 0
    for ka in range(F):
        for k in range(ka, min(F, ka + a.window + 1)):
            if (k, 0) not in feats:
                load(k)
        for k in [k for k in {k for k, _ in feats} if k < ka]:  # stream: keep only the window in memory
            for c in range(C):
                for dct in (feats, samples, depth):
                    dct.pop((k, c), None)
        for ca in range(C):
            if len(samples[ka, ca]) < 20:
                continue
            cand = {kd: [] for kd in range(4)}
            for kb in range(ka, min(F, ka + a.window + 1)):
                for cb in range(C):
                    same_fe = ca < V and cb < V and rig.fe_of[ca] == rig.fe_of[cb]
                    if kb == ka and (cb <= ca or same_fe):
                        continue
                    ov = overlap(ka, ca, kb, cb)
                    if ov >= a.min_overlap:
                        cand[pair_kind(ka, ca, kb, cb, V)].append((ov, kb, cb))
            for kd, cs in cand.items():
                for ov, kb, cb in sorted(cs, reverse=True)[:a.max_pairs]:
                    n_cand += 1
                    ua, ub, sc = M.match(feats[ka, ca], feats[kb, cb])
                    if len(ua) < a.min_inliers:
                        continue
                    _, inl = cv2.findFundamentalMat(ua, ub, cv2.USAC_MAGSAC, a.ransac_px, 0.999, 10000)
                    if inl is None or inl.sum() < a.min_inliers:
                        continue
                    inl = inl.ravel().astype(bool)
                    n = int(inl.sum())
                    for key, val in (("fa", frames[ka]), ("ca", ca), ("fb", frames[kb]), ("cb", cb), ("kind", kd),
                                     ("pair", len(pairs))):
                        out[key].append(np.full(n, val))
                    out["uva"].append(ua[inl])
                    out["uvb"].append(ub[inl])
                    out["conf"].append(sc[inl])
                    pairs.append((frames[ka], ca, frames[kb], cb))
                    pair_ov.append(ov)
        print(f"frame {ka + 1}/{F}: {len(pairs)}/{n_cand} pairs kept, {sum(map(len, out['fa']))} matches, "
              f"{time.time() - t0:.0f} s", flush=True)

    dt = {"fa": np.int32, "ca": np.int32, "fb": np.int32, "cb": np.int32, "uva": np.float32, "uvb": np.float32,
          "conf": np.float32, "kind": np.uint8, "pair": np.int32}
    res = {k: (np.concatenate(v) if v else np.zeros((0, 2) if k in ("uva", "uvb") else 0)).astype(dt[k])
           for k, v in out.items()}
    info = {"matcher": a.matcher, "args": vars(a), "frames_file": "frames_wobble.jsonl" if a.perturbed else "frames.jsonl",
            "overlap_from": str(init) if init else f"pred/{a.model}", "chair_mask": bool(chair), "layout": "nominal",
            "seconds": round(time.time() - t0, 1)}
    p = Path(a.clip) / "matches"
    p.mkdir(exist_ok=True)
    fn = p / ("matches.npz" if a.matcher == "disk" else f"matches_{a.matcher}.npz")
    np.savez_compressed(fn, cams=np.array(names), kinds=np.array(KINDS), pairs=np.array(pairs, np.int32).reshape(-1, 4),
                        pair_overlap=np.array(pair_ov, np.float32), info=json.dumps(info), **res)
    print(f"{len(res['fa'])} matches in {len(pairs)} pairs, {time.time() - t0:.0f} s -> {fn}")
    for kd, nm in enumerate(KINDS):
        sel = res["kind"] == kd
        npair = len(np.unique(res["pair"][sel]))
        print(f"  {nm:9s} {npair:6d} pairs {sel.sum():9d} matches ({sel.sum() / max(1, npair):.0f} per pair)")


if __name__ == "__main__":
    main()
