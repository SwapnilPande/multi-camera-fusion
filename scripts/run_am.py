#!/usr/bin/env python3
"""Approach AM: approach A's per-view smooth log-scale solve plus same-frame sparse match constraints
(mcf/match_align.py) and OAK wobble from the matches.

  python scripts/run_am.py CLIP --model M [--perturbed] [--holdout scene_camera] [--ff] [--tri] [--om]
                           [--wobble none|icp|pnp|pnp3|pnpicp]

  --ff      fisheye<->fisheye range-ratio rows (law of sines with known mounts)
  --tri     fisheye<->fisheye triangulated absolute ranges (weighted by parallax)
  --om      fisheye<->OAK matches: OAK sensor depth at the OAK pixel as a metric anchor at the view's exact pixel
  --wobble  per-frame OAK pose: icp = approach A (rotation-only ICP onto the fisheye cloud), pnp = generalized
            PnP from the OAK<->fisheye matches (6-DoF, prior around TF), pnp3 = PnP rotation-only,
            pnpicp = PnP then ICP refinement from there
Reads CLIP/pred/<model>/, CLIP/matches/matches.npz; writes CLIP/out/AM_<model>[_tags]/<i>.npz (A's format:
`views`, `view_T`, `oak_T_<oak>`, `params`) and stats.jsonl (match/row counts, PnP inliers per frame).
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcf.align import apply_scales, solve_scales  # noqa: E402
from mcf.camera import Pinhole  # noqa: E402
from mcf.dataset import OAKS, Clip  # noqa: E402
from mcf.match_align import drop_masked, ff_rows, frame_matches, oak_corr, oak_pnp, oak_rows  # noqa: E402
from mcf.register import register  # noqa: E402
from mcf.views import clip_views, depth_to_points  # noqa: E402
from run_a import chair_masks, clip_floor, load_frame  # noqa: E402


def rot_deg(C):
    return float(np.degrees(np.arccos(np.clip((np.trace(C[:3, :3]) - 1) / 2, -1, 1))))


def match_masks(chair, views, dilate=9):
    """Image name -> dilated chair-body mask for dropping matches: views resampled from their fisheye, OAKs as is."""
    ker = np.ones((dilate, dilate), np.uint8)
    out = {}
    for n, m in chair.items():
        m = m.astype(np.uint8)
        for v in views.get(n, []):
            out[v.name] = cv2.dilate(v.sample(m, cv2.INTER_NEAREST), ker) > 0
        if n not in views:
            out[n] = cv2.dilate(m, ker) > 0
    return out


def solve_frame_am(f, items, oak_names, prev_p, floor, M, a, masks, chair):
    index = {it.cam.name: k for k, it in enumerate(items)}
    na, nb, uva, uvb = frame_matches(M, f.i)
    st = {"frame": f.i, "matches": len(na)}
    na, nb, uva, uvb = drop_masked(na, nb, uva, uvb, masks)
    st["off_chair"] = len(na)
    ff, cnt = ff_rows(items, index, na, nb, uva, uvb, ratio=a.ff, tri=a.tri) if (a.ff or a.tri) else ([], {})
    st.update(cnt)
    depths = {o: f.depth(o) for o in oak_names if o in f.cams and f.depth(o) is not None}
    depths = {o: np.where(chair[o], 0, z) if o in chair else z for o, z in depths.items()}
    corr, ocs = {o: np.eye(4) for o in depths}, {}
    for o, z in depths.items():
        ocs[o] = oak_corr(items, index, f.cams[o], z, na, nb, uva, uvb)
    if a.wobble in ("icp", "pnpicp"):
        p_fe = solve_scales(items, [], floor=floor, prior=prev_p, extra=ff)
        cloud = np.concatenate([depth_to_points(it.cam, d, it.valid, stride=3)
                                for it, d in zip(items, apply_scales(items, p_fe))])
    for o, z in depths.items():
        T0 = f.cams[o].base_from_optical
        C = np.eye(4)
        if a.wobble.startswith("pnp"):
            oc = ocs[o]
            T, inl = oak_pnp(oc, T0, rot_only=a.wobble == "pnp3") if oc is not None else (None, np.zeros(0, bool))
            st[f"{o}_pnp"] = [int(inl.sum()), len(inl)]
            if T is not None:
                C = T @ np.linalg.inv(T0)
        if a.wobble in ("icp", "pnpicp"):
            src = depth_to_points(f.cams[o], z, stride=4) @ C[:3, :3].T + C[:3, 3]
            Ci, fit, rmse = register(src, cloud, pivot=(C @ T0)[:3, 3])
            st[f"{o}_icp"] = [round(float(fit), 3), round(float(rmse), 4)]
            C = Ci @ C
        corr[o] = C
        st[f"{o}_rot"] = round(rot_deg(C), 3)
    cams = {o: Pinhole(o, f.cams[o].width, f.cams[o].height, f.cams[o].K, corr[o] @ f.cams[o].base_from_optical)
            for o in depths}
    extra = list(ff)
    if a.om:
        for o, oc in ocs.items():
            if oc is not None:
                rows, n = oak_rows(items, oc, cams[o].base_from_optical, w=a.w_om)
                extra += rows
                st[f"{o}_om"] = n
    p = solve_scales(items, [(cams[o], z) for o, z in depths.items()], floor=floor, prior=prev_p, extra=extra)
    return p, corr, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--model", required=True)
    ap.add_argument("--holdout", action="append", default=[], help="OAK not used at all (for scoring)")
    ap.add_argument("--ff", action="store_true")
    ap.add_argument("--tri", action="store_true")
    ap.add_argument("--om", action="store_true")
    ap.add_argument("--w-om", type=float, default=4.0)
    ap.add_argument("--wobble", default="none", choices=["none", "icp", "pnp", "pnp3", "pnpicp"])
    ap.add_argument("--frames", default=None, help="slice a:b:c")
    ap.add_argument("--perturbed", action="store_true", help="sim: use frames_wobble.jsonl (perturbed poses)")
    ap.add_argument("--fisheye-T", default=None, help="fisheye_T.json with refined mounts (run_a --refine-fisheyes)")
    ap.add_argument("--mounts-from", default=None,
                    help="fisheye mounts from another method's CLIP/out/<METHOD>/<first frame>.npz view_T (e.g. C, T)")
    ap.add_argument("--tag", default="", help="extra name suffix")
    a = ap.parse_args()
    clip = Clip(a.clip, "frames_wobble.jsonl" if a.perturbed else "frames.jsonl")
    pred_dir = Path(a.clip) / "pred" / a.model
    frames = sorted(int(p.stem) for p in pred_dir.glob("*.npz"))
    if a.frames:
        frames = frames[slice(*[int(x) if x else None for x in a.frames.split(":")])]
    M = dict(np.load(Path(a.clip) / "matches" / "matches.npz"))
    tags = "".join(["_pert" if a.perturbed else "", "_ff" if a.ff else "", "_tri" if a.tri else "",
                    "_om" if a.om else "", "" if a.wobble == "none" else f"_w{a.wobble}", "_fe" if a.fisheye_T else "",
                    f"_m{a.mounts_from.split('_')[0]}" if a.mounts_from else "", a.tag,
                    "".join(f"_no-{h.split('_')[0]}" for h in a.holdout)])
    out = Path(a.clip) / "out" / f"AM_{a.model}{tags}"
    out.mkdir(parents=True, exist_ok=True)
    oak_names = [o for o in OAKS if o not in a.holdout]
    views = clip_views(clip)
    chair = chair_masks(a.clip)
    masks = match_masks(chair, views)
    floor = clip_floor(clip, frames[::max(1, len(frames) // 30)], oak_names)
    print(out.name, "floor:", None if floor is None else (floor[0].round(3), round(float(floor[1]), 3)))
    fisheye_T = {n: np.array(T) for n, T in json.loads(Path(a.fisheye_T).read_text()).items()} if a.fisheye_T else {}
    if a.mounts_from:  # first view of each fisheye: mount = view_T @ inv(optical_from_view)
        vt = np.load(Path(a.clip) / "out" / a.mounts_from / f"{frames[0]:06d}.npz")["view_T"]
        flat = [(n, v) for n in views for v in views[n]]
        fisheye_T = {n: vt[k] @ np.linalg.inv(v.optical_from_view) for k, (n, v) in enumerate(flat) if v.name.endswith("/0")}
    prev_p = None
    with open(out / "stats.jsonl", "w") as sf:
        for i in frames:
            f, items = load_frame(clip, i, pred_dir, views, fisheye_T, chair)
            p, corr, st = solve_frame_am(f, items, oak_names, prev_p, floor, M, a, masks, chair)
            prev_p = p
            np.savez_compressed(out / f"{i:06d}.npz", views=np.stack(apply_scales(items, p)).astype(np.float16),
                     view_T=np.stack([it.cam.base_from_optical for it in items]), params=p,
                     **{f"oak_T_{o}": corr[o] @ f.cams[o].base_from_optical for o in corr})
            sf.write(json.dumps(st) + "\n")
            print(json.dumps(st), flush=True)


if __name__ == "__main__":
    main()
