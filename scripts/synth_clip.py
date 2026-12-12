#!/usr/bin/env python3
"""A tiny analytic clip for integration tests: a box room with a few boxes, the real rig mounts, exact GT,
OAK sensor depth with noise, wobble-perturbed poses, and a fake 'model' (GT x per-view scale/tilt + noise).

  python scripts/synth_clip.py OUT --mounts cameras.yaml [--frames 12] [--odom-scale 1.18 --odom-drift 3]

--odom-scale/--odom-drift corrupt the wheel odometry like the chair's (reads long, yaw drifts deg per metre);
records then carry the true pose as gt_world_from_base, and imu.gyro the true yaw rate (+ noise).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcf.camera import BODY_FROM_OPTICAL, Fisheye, Pinhole, se3, upright_frame  # noqa: E402
from mcf.dataset import FISHEYES, ClipWriter  # noqa: E402
from mcf.views import rig_views  # noqa: E402

BOXES = [np.array([[-4.0, -3.5, 0.0], [5.0, 3.5, 2.6]])]  # room (seen from inside)
SOLIDS = [np.array([[1.5, -0.6, 0.0], [2.1, 0.4, 0.9]]), np.array([[-1.5, 1.6, 0.0], [-0.7, 2.6, 1.2]]),
          np.array([[0.2, -2.6, 0.0], [1.4, -1.9, 0.75]])]
K4 = [0.031329, -0.027551, 0.0027694, 0.0]


def cast(o, r):
    """Ray distance along unit-ish rays r from o (world): nearest hit on room interior or solid boxes."""
    best = np.full(len(r), np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        B = BOXES[0]
        t = np.stack([(B[k][a] - o[a]) / r[:, a] for k in (0, 1) for a in range(3)], 1)
        t[~(t > 0)] = np.inf
        best = np.minimum(best, t.min(1))
        for S in SOLIDS:
            t1, t2 = (S[0] - o) / r, (S[1] - o) / r
            tn, tf = np.nanmax(np.minimum(t1, t2), 1), np.nanmin(np.maximum(t1, t2), 1)
            hit = (tf >= tn) & (tn > 0)
            best = np.where(hit, np.minimum(best, tn), best)
    return best


def shade(P):
    c = ((np.floor(P[:, 0] * 4) + np.floor(P[:, 1] * 4) + np.floor(P[:, 2] * 4)) % 2)
    base = np.stack([120 + 80 * np.sin(P[:, 0]), 120 + 80 * np.cos(P[:, 1]), 140 + 60 * np.sin(P[:, 2] * 2)], 1)
    return np.clip(base * (0.6 + 0.4 * c[:, None]), 0, 255).astype(np.uint8)


def render(cam, world_from_base, fisheye):
    h, w = cam.height, cam.width
    v, u = np.mgrid[0:h, 0:w]
    uv = np.stack([u.ravel(), v.ravel()], 1).astype(float)
    rays = cam.unproject(uv) if fisheye else cam.rays(uv)
    T = world_from_base @ cam.base_from_optical
    rw = rays @ T[:3, :3].T
    t = cast(T[:3, 3], rw)
    P = T[:3, 3] + rw * t[:, None]
    img = shade(np.where(np.isfinite(P), P, 0)).reshape(h, w, 3)
    t = t.reshape(h, w).astype(np.float32)
    if fisheye:
        th = np.arccos(np.clip(rays[:, 2], -1, 1)).reshape(h, w)
        t[th > np.radians(100)] = 0
        img[th > np.radians(100)] = 0
        return img, t  # ray range (rays are unit)
    return img, t  # rays have z=1 -> t is z-depth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--mounts", required=True)
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--odom-scale", type=float, default=1.0)
    ap.add_argument("--odom-drift", type=float, default=0.0, help="odometry yaw drift, deg per metre")
    a = ap.parse_args()
    import yaml
    m = yaml.safe_load(Path(a.mounts).read_text())["mounts"]["ros__parameters"]
    rng = np.random.default_rng(0)
    fe = {}
    for n in FISHEYES:
        T = se3(Rotation.from_quat(m[n]["quat_xyzw"]).as_matrix(), m[n]["xyz"]) @ se3(BODY_FROM_OPTICAL)
        T[2, 3] += 0.0
        fe[n] = Fisheye(n, 640, 400, 242.33, 242.33, 319.67, 199.67, np.array(K4), T)
    oak = Pinhole("scene_camera", 320, 200, np.array([[150, 0, 159.5], [0, 150, 99.5], [0, 0, 1.0]]),
                  se3(upright_frame([1, -0.2, -0.45]), [0.25, -0.3, 1.0]))
    meta = {n: {"model": "fisheye", "width": c.width, "height": c.height, "fx": c.fx, "fy": c.fy, "cx": c.cx,
                "cy": c.cy, "k": K4, "base_from_optical": c.base_from_optical.tolist()} for n, c in fe.items()}
    meta["scene_camera"] = {"model": "pinhole", "width": 320, "height": 200, "K": oak.K.tolist(),
                            "base_from_optical": oak.base_from_optical.tolist()}
    w = ClipWriter(a.out, meta)
    wob_records = []
    views = rig_views(fe)
    odom_rng = np.random.default_rng(1)
    for i in range(a.frames):
        th = 0.15 * i
        world_from_base = se3(Rotation.from_euler("z", th).as_matrix(), [0.4 * np.sin(th), -0.3 + 0.3 * np.cos(th), 0])
        odom = world_from_base
        if a.odom_scale != 1.0 or a.odom_drift:
            if i > 0:
                rel = np.linalg.inv(prev_true) @ world_from_base
                dist = np.linalg.norm(rel[:3, 3])
                rel[:3, 3] *= a.odom_scale
                rel[:3, :3] = Rotation.from_euler("z", a.odom_drift * dist, degrees=True).as_matrix() @ rel[:3, :3]
                odom = prev_odom @ rel
            prev_true, prev_odom = world_from_base, odom
        cams = {}
        for n, c in fe.items():
            img, rng_ = render(c, world_from_base, True)
            cams[n] = {"image": img, "gt": rng_, "base_from_optical": c.base_from_optical}
        img, z = render(oak, world_from_base, False)
        noisy = z * (1 + rng.normal(0, 0.01 * np.maximum(z, 1), z.shape))
        noisy[rng.random(z.shape) < 0.05] = 0
        cams["scene_camera"] = {"image": img, "gt": z, "base_from_optical": oak.base_from_optical,
                                "depth": (np.clip(noisy, 0, 60) * 1000).astype(np.uint16)}
        extra = {"gt_world_from_base": world_from_base.tolist()} if a.odom_scale != 1.0 or a.odom_drift else {}
        imu = {"gyro": [0.0, 0.0, 0.15 / 0.2 + odom_rng.normal(0, 0.005)]}
        w.add(float(i) * 0.2, odom, imu, cams, **extra)
        wob = se3(Rotation.from_euler("xyz", 2 * np.sin([i * 0.9, i * 1.3, i * 0.7]), degrees=True).as_matrix(),
                  0.003 * np.sin([i, i * 1.7, i * 0.5]))
        rec = {"t": float(i) * 0.2, "odom_from_base": world_from_base.tolist(), "imu": None,
               "cams": {}}
        wob_records.append((rec, wob))
        # fake model predictions: GT z in each view x smooth per-view error + noise
        pred = []
        for n in FISHEYES:
            for v in views[n]:
                import cv2
                rr = cv2.remap(cams[n]["gt"], v.map_x, v.map_y, cv2.INTER_NEAREST)
                yy, xx = np.mgrid[0:v.height, 0:v.width]
                zz = rr / np.linalg.norm(v.rays(np.stack([xx.ravel(), yy.ravel()], 1)), axis=1).reshape(rr.shape)
                x, y = 2 * xx / (v.width - 1) - 1, 2 * yy / (v.height - 1) - 1
                e = np.random.default_rng(hash(v.name) % 2**32 + i // 4)
                zz = zz * np.exp(e.normal(0, 0.15) + e.normal(0, 0.05) * x + e.normal(0, 0.05) * y)
                zz *= np.exp(rng.normal(0, 0.03, zz.shape))
                zz[~v.valid] = 0
                pred.append(zz)
        pd = Path(a.out) / "pred" / "fake"
        pd.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(pd / f"{i:06d}.npz", views=np.stack(pred).astype(np.float16), views_conf=np.ones_like(np.stack(pred), np.float16))
    w.close()
    # perturbed-pose record file: same frames, scene OAK wobbled
    lines = (Path(a.out) / "frames.jsonl").read_text().splitlines()
    with open(Path(a.out) / "frames_wobble.jsonl", "w") as f:
        for line, (_, wob) in zip(lines, wob_records):
            r = json.loads(line)
            T = np.array(r["cams"]["scene_camera"]["base_from_optical"])
            pivot = se3(np.eye(3), T[:3, 3] - [0, 0, 0.3])  # the mount flexes about a point 0.3 m below
            r["cams"]["scene_camera"]["base_from_optical"] = (pivot @ wob @ np.linalg.inv(pivot) @ T).tolist()
            f.write(json.dumps(r) + "\n")
    print(f"wrote {a.frames} frames to {a.out}")


if __name__ == "__main__":
    main()
