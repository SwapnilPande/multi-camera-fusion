#!/usr/bin/env python3
"""Pose errors of a method's output against the true poses (sim/synth clips).

  python scripts/eval_poses.py CLIP METHOD [METHOD ...]

  oak:<name>   rotation error (deg) of oak_T_<name> vs frames.jsonl, and the median displacement (cm) of the OAK's
               depth points placed with it (as tests/test_register.py); `recorded` = the perturbed input poses
  base         world_from_base translation (cm) / rotation (deg) error, relative to frame 0, when the truth is known:
               gt_world_from_base (synth_clip --odom-scale/--odom-drift, sim clips) or, on older sim clips,
               frames.jsonl odom_from_base; `odom` = the odometry the robot reports (frames_wobble.jsonl)
  mounts       fisheye extrinsics (base_from_optical) vs frames.jsonl, gauge-free: the best common rigid transform G
               (rotation = chordal mean of R_true R_est^T, then t = mean(t_true - R_G t_est)) is removed, then per
               fisheye the rotation angle (deg) and translation norm (cm) of inv(T_true) @ G @ T_est, and their means.
               A method's mounts come from view_T of its first frame (view k of a fisheye @ inv(optical_from_view),
               clip_views layout); `recorded` = frames_wobble.jsonl
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcf.dataset import FISHEYES, OAKS, Clip  # noqa: E402
from mcf.views import clip_views, depth_to_points  # noqa: E402


def rot_deg(R):
    return float(np.degrees(np.linalg.norm(Rotation.from_matrix(R).as_rotvec())))


def oak_errors(true_cam, T, z):
    P = depth_to_points(true_cam, z, stride=4)
    Q = (P - true_cam.base_from_optical[:3, 3]) @ true_cam.base_from_optical[:3, :3]  # optical frame
    Pt = Q @ T[:3, :3].T + T[:3, 3]
    return rot_deg(T[:3, :3] @ true_cam.base_from_optical[:3, :3].T), float(np.median(np.linalg.norm(Pt - P, axis=1)) * 100)


def mount_errors(true, est):
    """{name: 4x4} true / estimated base_from_optical -> gauge-free per-fisheye errors (see module doc)."""
    names = [n for n in true if n in est]
    U, _, Vt = np.linalg.svd(sum(true[n][:3, :3] @ est[n][:3, :3].T for n in names))
    RG = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    tG = np.mean([true[n][:3, 3] - RG @ est[n][:3, 3] for n in names], 0)
    G = np.eye(4)
    G[:3, :3], G[:3, 3] = RG, tG
    E = {n: np.linalg.inv(true[n]) @ G @ est[n] for n in names}
    out = {n: {"rot_deg": rot_deg(e[:3, :3]), "trans_cm": float(np.linalg.norm(e[:3, 3]) * 100)} for n, e in E.items()}
    out["mean"] = {k: float(np.mean([out[n][k] for n in names])) for k in ("rot_deg", "trans_cm")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("methods", nargs="+")
    a = ap.parse_args()
    true, pert = Clip(a.clip), Clip(a.clip, "frames_wobble.jsonl")
    res = {}
    for m in ["recorded", "odom"] + a.methods:
        src = Path(a.clip) / "out" / m
        frames = sorted(int(p.stem) for p in src.glob("[0-9]*.npz")) if src.exists() else range(len(true))
        r = {}
        for o in OAKS:
            e = []
            for i in frames:
                f = true[i]
                if o not in f.cams or f.depth(o) is None:
                    continue
                if m in ("recorded", "odom"):
                    T = pert[i].cams[o].base_from_optical
                else:
                    z = np.load(src / f"{i:06d}.npz")
                    if f"oak_T_{o}" not in z:
                        continue
                    T = z[f"oak_T_{o}"]
                e.append(oak_errors(f.cams[o], T, f.depth(o)))
            if e and m != "odom":
                r[f"oak:{o}"] = {"rot_deg": float(np.mean([x[0] for x in e])), "rot_deg_max": float(np.max([x[0] for x in e])),
                                 "point_cm": float(np.mean([x[1] for x in e]))}
        recs = [true.records[i] for i in frames]
        gt_key = ("gt_world_from_base" if all("gt_world_from_base" in x for x in recs) else
                  "odom_from_base" if all("odom_noisy" in x for x in recs) else None)
        if m != "recorded" and gt_key and (m == "odom" or "world_from_base" in np.load(src / f"{frames[0]:06d}.npz")):
            G = np.stack([np.array(x[gt_key]) for x in recs])
            if m == "odom":  # what the robot reports: frames_wobble's odometry (odom_noisy on older sim clips)
                E = np.stack([np.array(pert.records[i].get("odom_noisy", pert.records[i]["odom_from_base"])) for i in frames])
            else:
                E = np.stack([np.load(src / f"{i:06d}.npz")["world_from_base"] for i in frames])
            G, E = np.linalg.inv(G[0]) @ G, np.linalg.inv(E[0]) @ E
            r["base"] = {"trans_cm": float(np.mean(np.linalg.norm(E[:, :3, 3] - G[:, :3, 3], axis=1)) * 100),
                         "trans_cm_last": float(np.linalg.norm(E[-1, :3, 3] - G[-1, :3, 3]) * 100),
                         "rot_deg": float(np.mean([rot_deg(e[:3, :3] @ g[:3, :3].T) for e, g in zip(E, G)]))}
            sj = src / "summary.json"
            if sj.exists():
                r["base"]["odom_scale"] = json.loads(sj.read_text())["odom_scale"]
        fes = [n for n in FISHEYES if n in true.meta["cameras"]]
        if fes and m != "odom":
            T_true = {n: true[frames[0]].cams[n].base_from_optical for n in fes}
            if m == "recorded":
                T_est = {n: pert[frames[0]].cams[n].base_from_optical for n in fes}
            else:
                z = np.load(src / f"{frames[0]:06d}.npz")
                views = clip_views(true)
                T_est, k = {}, 0
                for n in fes:
                    T_est[n] = z["view_T"][k] @ np.linalg.inv(views[n][0].optical_from_view) if "view_T" in z else None
                    k += len(views[n])
                T_est = {n: T for n, T in T_est.items() if T is not None}
            if T_est:
                r["mounts"] = mount_errors(T_true, T_est)
        res[m] = r
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
