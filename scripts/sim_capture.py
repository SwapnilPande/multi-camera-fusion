#!/usr/bin/env python3
"""Simulated clips with exact ground-truth depth from RAMMS-Sim (UE 5.8), in the mcf/dataset.py clip format.

Run on gengar, one clip per call, holding the GPU lock (starts and stops its own editor, see sim_clip.sh):
  ~/mcf_scratch/guard.sh --gpu scripts/sim_clip.sh MAP LOG LEVEL [--name sim_x] [--frames 100] [--seed N]
      [--out DIR] [--preset PRE_x --level-seed N --exposure EV_OFFSET]
  default output ~/mcf_scratch/clips/NAME, linked from /mnt/data/mcf/clips/NAME
  envs/sim/bin/python scripts/sim_capture.py --verify CLIP     (GT checks + contact sheet only)
LEVEL is a key of LEVELS (WorldGen route from the level's manifest, or an explicit route). The editor half is
scripts/sim_ue.py (Python remote execution). PIE is never ended (that can hang the editor); the editor is stopped.

The chair moves kinematically with the game paused: placed on the floor (traced) at each 5 Hz pose of a smoothed,
speed-limited route, arm held in the home pose it settled in, the seated rider (BP_CrowdCharacter) attached.

Clip format (mcf/dataset.py) plus these sim extras:
  cameras       base_link = the chair root dropped to the floor (x fwd, y left, z up); mounts = rammp-deployments
                gen_1_5 (cameras.yaml / world.yaml). fisheye_*: 1280x800 Kannala-Brandt (meta intrinsics), rendered
                as five 92 deg pinhole faces at the camera centre and resampled; pixels > 100 deg off axis are black
                with gt 0. scene_camera: 640x400, 97 deg HFOV. wrist_camera: the sim gripper's camera, 640x400, 80 deg.
  gt            gt/<cam>/<i>.npy float16, m; z-depth (OAKs) / ray range (fisheyes); 0 = no surface (sky, window
                glass, outside the fisheye field). Frame.gt() returns float32. OAK gt on every frame, fisheye gt on
                every meta.fisheye_gt_every'th frame (gt_depth null otherwise).
  depth         OAK sensor depth, uint16 mm: gt + noise (sigma 1 % at 1 m, growing with z^2), edge/far/near (< 25 cm)
                dropouts and random blob holes.
  images        JPEG q90 from linear scene colour: one exposure per clip, meta.exposure_ev = log2(0.18 / frame-0
                median luminance) + meta.exposure_ev_offset, capped at log2(2.0 / frame-0 99th-percentile
                luminance) so highlights don't clip, then ACES tonemap + sRGB (meta.tonemap). Same curve for
                every camera and cube face, so no exposure seams or per-frame flicker.
  frames.jsonl        truth: odom_from_base = true base pose (odom frame = base at frame 0), true mounts.
  frames_wobble.jsonl what the robot would report: odom_from_base = noisy wheel odometry, perturbed mounts.
                Both files carry, per frame: gt_world_from_base (truth, odom frame), odom_noisy, imu = {gyro rad/s,
                accel m/s^2 (specific force, base axes), q xyzw (orientation + 0.3 deg noise)} from the true motion
                with bias and noise. Use frames_wobble.jsonl as the method input, frames.jsonl only to score.
  meta.odom_noise     wheel odometry model: translation x scale (1.15, reads long) x (1 + 1 % step noise), yaw
                increments x (1 + N(0, yaw_scale_sigma)) + yaw_drift_deg_per_m per metre travelled.
  meta.perturbation   the injected pose errors, on the true base_from_optical T = [R, t]:
                T' = [Exp(w) R, p + Exp(w) (t - p) + d], w = rot_deg (rotation vector, deg, base axes), d = trans_m.
                fisheye_calibration_error[cam]: fixed per clip, p = camera centre, |w| ~ 1 deg, |d| 5 cm (front
                pair) / 2 cm (others). oak_wobble[cam]: one row per frame, p = pivot_base_m (0.3 m below the camera),
                each axis a sum of 0.1-0.6 Hz sinusoids, peak 1-3 deg, + ~1 cm shift; independent per OAK.
  chair_mask/<cam>.png  uint8, camera resolution, 255 = sees the chair / arm / gripper / seated rider, 0 = scene.
                Rendered once (frame 0, only the chair actors visible, depth-tested against the full render) and
                valid for every frame (all rigid with the chair). meta.chair_fraction = its share of valid pixels.
  meta (other)  source, level, map, preset, seed, noise_seed, rate_hz, speed_mps, path_length_m, world_from_odom
                (UE world in ROS axes, i.e. y flipped, m), chair_actors, render_seconds_per_frame, notes.
--verify: (1) depth round trip of fisheye GT into every other camera (consistent / occluded / see-through shares);
(2) pixel check: A's GT lifted to 3D, projected into B, nearest B GT point -> pixel residual per pair and cube face
(~0.45 px median = nearest-pixel quantisation; a clip must stay < 0.5 px); (3) contact_sheet.jpg.
"""

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import OpenEXR
from scipy.ndimage import binary_dilation, gaussian_filter
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcf.camera import BODY_FROM_OPTICAL, Fisheye, Pinhole, quat_to_R, se3, transform  # noqa: E402
from mcf.dataset import FISHEYES, OAKS, Clip, ClipWriter  # noqa: E402

REMOTE = "/mnt/data/ramms-sim/Scripts/editor_remote_exec.py"
UE_SCRIPT = Path(__file__).resolve().parent / "sim_ue.py"
LEVELS = {
    "indoor": dict(map="/Game/Maps/Gen/Map_Gen_Indoor", preset="PRE_Indoor_Home", seed=5, exposure=0.0, speed=0.8),
    "kitchen": dict(map="/Game/Maps/Gen/Map_Gen_Indoor", preset="PRE_Indoor_Kitchen", seed=1, exposure=0.0, speed=0.7),
    "store": dict(map="/Game/Maps/Gen/Map_Gen_Store", preset=None, seed=None, exposure=0.0, speed=0.8),
    "office": dict(map="/Game/Maps/Gen/Map_Gen_Office", preset=None, seed=None, exposure=0.0, speed=0.8),
    # Fab restaurant (no WorldGen): a U through the dining room's aisles (left aisle, the 1 m aisle at the back,
    # the aisle by the right booths), UE cm; laid out on a 10 cm grid of floor traces, chair footprint clear
    "restaurant": dict(map="/Game/Fab/RestaurantScene/Maps/Showcase", preset=None, seed=None, exposure=-0.5, speed=0.65,
                       route=[(250, -205), (-180, -205), (-180, 318), (250, 318)]),
    # the same restaurant's other half (by the windows and the bar), disjoint from "restaurant"'s route
    "restaurant2": dict(map="/Game/Fab/RestaurantScene/Maps/Showcase", preset=None, seed=None, exposure=-1.0, speed=0.65,
                        route=[(450, -60), (630, 40), (680, 280)]),
    "downtown": dict(map="/Game/Maps/Gen/Map_Gen_Downtown", preset=None, seed=None, exposure=-1.0, speed=1.2),
    "park": dict(map="/Game/Maps/Gen/Map_Gen_Park", preset=None, seed=None, exposure=-1.0, speed=1.2),
}
CLIPS = Path.home() / "mcf_scratch" / "clips"  # clips live here; /mnt/data/mcf/clips/<name> is a symlink
LINKS = Path("/mnt/data/mcf/clips")
JPEG_Q = 90
RATE = 5.0

# rammp-deployments origin/dev december_2026/config/robots/gen_1_5/transforms: cameras.yaml (fisheyes: the
# 2026-12-04 rig solve; scene camera: 2026-12-09 fit) and world.yaml (base_link -> arm_mount). Body axes.
FISHEYE_MOUNTS = {
    "fisheye_front_left": ([0.183685, 0.339129, 0.498833], [-0.996646236, -0.029108406, 0.076467344, 0.001313893]),
    "fisheye_front_right": ([0.004485, -0.235153, 0.470738], [0.996022544, 0.018305518, -0.086680333, 0.009514189]),
    "fisheye_side_left": ([-0.204170, 0.327205, 0.451455], [0.544186885, 0.773641673, -0.180558795, 0.269699310]),
    "fisheye_side_right": ([-0.193733, -0.319267, 0.458252], [-0.554784063, 0.759160174, 0.191641916, 0.281360712]),
    "fisheye_rear_left": ([-0.323012, 0.285398, 0.415867], [-0.362518033, -0.930145535, -0.032799072, 0.048313360]),
    "fisheye_rear_right": ([-0.289899, -0.275184, 0.424312], [0.396617233, -0.915095963, 0.031866036, 0.065411814]),
}
ARM_MOUNT = [0.0775, 0.3440, 0.5020]
SCENE_MOUNT = ([0.1976, -0.6402, 0.3757], [0.0222, 0.0520, 0.1650, 0.9847])
FISHEYE_K = dict(width=1280, height=800, fx=484.667, fy=484.667, cx=639.83, cy=399.83, k=[0.031329, -0.027551, 0.0027694, 0.0])
OAK_SIZE, OAK_FOV = (640, 400), {"scene_camera": 97.0, "wrist_camera": 80.0}
FACE, FACE_FOV, MAX_THETA = 1024, 92.0, 100.0
# face (optical axes) -> fisheye optical: front, right (+x), left (-x), down (+y), up (-y)
FACES = {"f": np.eye(3), "r": np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0.]]), "l": np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0.]]),
         "d": np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0.]]), "u": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.]])}
SKY_CM = 1e6


# ---------------------------------------------------------------- frames: ROS base_link (m) <-> UE actor (cm)

def flip(v):
    return np.asarray(v, float) * [1, -1, 1]


def ue_mount(T, h):
    """base_from_optical (ROS) -> capture placement in the robot actor's frame (UE cm, forward/right/up)."""
    R = T[:3, :3]
    return dict(loc=list(flip(T[:3, 3] - [0, 0, h]) * 100), axes=[list(flip(R[:, 2])), list(flip(R[:, 0])), list(flip(-R[:, 1]))])


def ros_pose(loc, axes, h=0.0):
    """UE world location (cm) + actor axes (F, R, U) -> ROS 4x4 (x fwd, y left, z up), origin h m below along up."""
    F, Rr, U = (np.asarray(a, float) for a in axes)
    R = np.stack([flip(F), flip(-Rr), flip(U)], 1)
    return se3(R, flip(loc) / 100 - R[:, 2] * h)


def ros_optical(loc, axes):
    """UE capture location + axes -> ROS 4x4 in optical axes (x right, y down, z forward)."""
    F, Rr, U = (np.asarray(a, float) for a in axes)
    return se3(np.stack([flip(Rr), flip(-U), flip(F)], 1), flip(loc) / 100)


def mount(xyz, q):
    return se3(quat_to_R(q) @ BODY_FROM_OPTICAL, xyz)


def rig(info):
    """name -> base_from_optical (ROS, m) for the 6 fisheyes and 2 OAKs."""
    h = info["height"] / 100
    out = {n: mount(*m) for n, m in FISHEYE_MOUNTS.items()}
    out["scene_camera"] = se3(t=ARM_MOUNT) @ mount(*SCENE_MOUNT)
    w = info["wrist"]
    out["wrist_camera"] = se3(t=[0, 0, h]) @ ros_optical(w["loc"], w["axes"])
    return out


def renders(base_from_opt, h):
    """Every render camera: name -> {loc, axes, w, h, fov, T (base_from_optical of the render)}."""
    out = {}
    for n in FISHEYES:
        for f, Rf in FACES.items():
            T = base_from_opt[n] @ se3(Rf)
            out[f"{n}.{f}"] = dict(ue_mount(T, h), w=FACE, h=FACE, fov=FACE_FOV, T=T)
    for n in OAKS:
        out[n] = dict(ue_mount(base_from_opt[n], h), w=OAK_SIZE[0], h=OAK_SIZE[1], fov=OAK_FOV[n], T=base_from_opt[n])
    return out


def pinhole_K(w, h, fov):
    f = (w / 2) / math.tan(math.radians(fov) / 2)
    return np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1.0]])


# ---------------------------------------------------------------- editor calls

def ue(func, timeout=300, **kw):
    """Call sim_ue.<func>(**kw) inside the editor; returns its JSON result."""
    ret = Path(f"/tmp/mcf_ue_{func}.json")
    ret.unlink(missing_ok=True)
    args = Path(f"/tmp/mcf_ue_{func}_args.json")
    args.write_text(json.dumps(kw))
    code = (f"import importlib.util, json, sys\n"
            f"m = sys.modules.get('mcf_sim_ue')\n"
            f"if m is None or {func!r} == 'load':\n"
            f"    s = importlib.util.spec_from_file_location('mcf_sim_ue', {str(UE_SCRIPT)!r})\n"
            f"    m = importlib.util.module_from_spec(s); sys.modules['mcf_sim_ue'] = m; s.loader.exec_module(m)\n"
            f"r = getattr(m, {func!r}, lambda: None)(**json.loads(open({str(args)!r}).read()))\n"
            f"open({str(ret)!r}, 'w').write(json.dumps(r))\n")
    src = Path(f"/tmp/mcf_ue_{func}_call.py")
    src.write_text(code)
    for attempt in range(6):  # the editor misses discovery / the command connection while busy (shader compiles)
        p = subprocess.run(["python3", REMOTE, "--file", str(src)], capture_output=True, text=True, timeout=timeout)
        if ret.exists() or not any(e in p.stdout + p.stderr for e in ("no Ramms editor responded", "did not open")):
            break
        time.sleep(20)
    if not ret.exists():
        raise RuntimeError(f"editor call {func} failed:\n{p.stdout[-3000:]}\n{p.stderr[-2000:]}")
    return json.loads(ret.read_text())


def ue_wait(cond, what, timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            st = ue("status", timeout=60)
            if cond(st):
                return st
        except (RuntimeError, subprocess.TimeoutExpired):
            pass
        time.sleep(5)
    raise TimeoutError(what)


# ---------------------------------------------------------------- path

def plan(points, n, speed, wmax=math.radians(40), amax=0.5, dt=0.01):
    """WorldGen route (ROS xy, m) -> n poses (x, y, yaw) at RATE Hz: smoothed, speed-limited on curves,
    turning in place at each end and coming back."""
    P = np.asarray(points, float)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    ss = np.arange(0, s[-1], 0.05)
    P = np.stack([np.interp(ss, s, P[:, 0]), np.interp(ss, s, P[:, 1])], 1)
    k = 15  # ~0.75 m moving average, ends held
    Pp = np.concatenate([np.repeat(P[:1], k, 0), P, np.repeat(P[-1:], k, 0)])
    P = np.stack([np.convolve(Pp[:, i], np.ones(2 * k + 1) / (2 * k + 1), "valid") for i in range(2)], 1)
    legs = []
    for Q in (P, P[::-1]):
        d = np.gradient(Q, axis=0)
        psi = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        sq = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
        kappa = np.abs(np.gradient(psi) / np.maximum(np.gradient(sq), 1e-6))
        legs.append((Q, psi, sq, gaussian_filter(kappa, 5)))
    out, t, next_t, leg, sv, v, yaw = [], 0.0, 0.0, 0, 0.0, 0.0, legs[0][1][0]
    turning = False
    while len(out) < n:
        Q, psi, sq, kappa = legs[leg % 2]
        L = sq[-1]
        if turning:
            err = (psi[0] - yaw + math.pi) % (2 * math.pi) - math.pi
            yaw += np.clip(err, -wmax * dt, wmax * dt)
            turning = abs(err) > 1e-3
        else:
            i = min(np.searchsorted(sq, sv), len(sq) - 1)
            vt = min(speed, wmax / max(kappa[i], 1e-6), math.sqrt(2 * amax * max(L - sv, 0)))
            v += np.clip(vt - v, -amax * dt, amax * dt)
            sv += max(v, 0.02) * dt
            if sv >= L - 0.01:
                leg, sv, v, turning = leg + 1, 0.0, 0.0, True
                continue
            yaw = np.interp(sv, sq, psi)
        if t >= next_t - 1e-9:
            i = min(np.searchsorted(sq, sv), len(sq) - 1)
            x, y = (np.interp(sv, sq, Q[:, 0]), np.interp(sv, sq, Q[:, 1])) if not turning else Q[0]
            out.append((float(x), float(y), float(yaw)))
            next_t += 1 / RATE
        t += dt
    return out


def pick_route(manifest):
    routes = [[(p["x"] / 100, -p["y"] / 100) for p in r["points"]] for r in manifest["routes"]]
    return max(routes, key=lambda r: np.linalg.norm(np.diff(np.asarray(r), axis=0), axis=1).sum())


# ---------------------------------------------------------------- image synthesis

def read_exr(path):
    with OpenEXR.File(str(path)) as f:
        ch = f.channels()
        px = ch["RGBA"].pixels if "RGBA" in ch else ch["R"].pixels
    return np.ascontiguousarray(px[..., 0] if px.ndim == 3 else px, np.float32)


def read_rgb_exr(path):
    """Linear colour EXR -> (H, W, 3) float32, BGR."""
    with OpenEXR.File(str(path)) as f:
        ch = f.channels()
        px = ch["RGBA"].pixels[..., :3] if "RGBA" in ch else np.stack([ch[c].pixels for c in "RGB"], -1)
    return np.ascontiguousarray(px[..., ::-1], np.float32)


def luminance(bgr):
    return bgr @ np.array([0.0722, 0.7152, 0.2126], np.float32)


def tonemap(bgr, ev):
    """Linear scene colour x 2^ev -> ACES fitted curve (Narkowicz) -> sRGB uint8."""
    x = np.maximum(bgr * 2.0**ev, 0)
    y = np.clip(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)
    y = np.where(y <= 0.0031308, 12.92 * y, 1.055 * np.power(y, 1 / 2.4) - 0.055)
    return np.round(y * 255).astype(np.uint8)


class FisheyeMaps:
    """Per fisheye pixel: which cube face, where in it, and cos(ray, face axis)."""

    def __init__(self, cam):
        f = (FACE / 2) / math.tan(math.radians(FACE_FOV) / 2)
        c = (FACE - 1) / 2
        uu, vv = np.meshgrid(np.arange(cam.width), np.arange(cam.height))
        d = cam.unproject(np.stack([uu.ravel(), vv.ravel()], 1))
        q = np.stack([d @ Rf for Rf in FACES.values()])  # (5, N, 3) in face axes
        self.face = q[:, :, 2].argmax(0).reshape(cam.height, cam.width)
        self.cos = q[:, :, 2].max(0).reshape(cam.height, cam.width).astype(np.float32)
        self.valid = (np.degrees(np.arccos(np.clip(d[:, 2], -1, 1))) <= MAX_THETA).reshape(cam.height, cam.width)
        z = np.maximum(q[:, :, 2], 1e-6)
        self.mx = (f * q[:, :, 0] / z + c).reshape(5, cam.height, cam.width).astype(np.float32)
        self.my = (f * q[:, :, 1] / z + c).reshape(5, cam.height, cam.width).astype(np.float32)

    def sample(self, faces, interp):
        out = None
        for i, img in enumerate(faces):
            s = cv2.remap(img, self.mx[i], self.my[i], interp, borderMode=cv2.BORDER_REPLICATE)
            out = s if out is None else np.where((self.face == i)[..., None] if s.ndim == 3 else self.face == i, s, out)
        return out

    def render(self, color_faces, depth_faces):
        img = self.sample(color_faces, cv2.INTER_LINEAR)
        z = self.sample(depth_faces, cv2.INTER_NEAREST)
        rng = np.where((z < SKY_CM) & self.valid, z / 100 / self.cos, 0).astype(np.float32)
        img[~self.valid] = 0
        return img, rng


def oak_noise(z, rng):
    """GT z (m, 0 = none) -> OAK-like sensor depth (uint16 mm): sigma 1 % at 1 m growing with z^2,
    dropouts at depth edges, beyond ~6 m, under 0.25 m and in random blobs."""
    def smooth(sigma):
        n = gaussian_filter(rng.standard_normal(z.shape), sigma)
        return n / n.std()
    zn = z + 0.01 * z**2 * smooth(1.5)
    ok = z > 0.25
    gy, gx = np.gradient(np.where(z > 0, z, 50.0))
    edge = binary_dilation(np.hypot(gx, gy) / np.maximum(z, 0.1) > 0.04, iterations=2)
    ok &= ~(edge & (rng.random(z.shape) < 0.8))
    far = np.clip((z - 6.0) / 3.0, 0, 1)
    ok &= ~(far > 0.5 + 0.25 * smooth(6))
    ok &= smooth(12) < 1.9  # ~3 % in blobs
    return np.where(ok, np.round(zn * 1000), 0).clip(0, 65535).astype(np.uint16)


# ---------------------------------------------------------------- odometry, IMU, perturbations

def so3(R):
    return Rotation.from_matrix(R)


def imu_from_poses(T, rng):
    """GT base poses (F,4,4) at RATE -> per frame {gyro rad/s, accel m/s^2 (specific force), q xyzw} + noise."""
    dt = 1 / RATE
    p = T[:, :3, 3]
    v = np.gradient(p, dt, axis=0)
    a = np.gradient(v, dt, axis=0)
    gb, ab = rng.normal(0, 0.003, 3), rng.normal(0, 0.05, 3)
    out = []
    for i in range(len(T)):
        j0, j1 = max(i - 1, 0), min(i + 1, len(T) - 1)
        w = so3(T[j0, :3, :3].T @ T[j1, :3, :3]).as_rotvec() / max((j1 - j0) * dt, 1e-9)
        f = T[i, :3, :3].T @ (a[i] + [0, 0, 9.81])
        q = so3(T[i, :3, :3]) * Rotation.from_rotvec(rng.normal(0, math.radians(0.3), 3))
        out.append({"gyro": list(w + gb + rng.normal(0, 0.005, 3)), "accel": list(f + ab + rng.normal(0, 0.05, 3)),
                    "q": list(q.as_quat())})
    return out


def noisy_odom(T, rng, scale=1.15, drift=2.0):
    """Planar wheel odometry: translation reads `scale` long, yaw drifts `drift` deg per metre, small noise."""
    out = [np.eye(4)]
    yaw_scale = 1 + rng.normal(0, 0.02)
    for i in range(1, len(T)):
        rel = np.linalg.inv(T[i - 1]) @ T[i]
        d = rel[:2, 3] * scale * (1 + rng.normal(0, 0.01))
        dist = np.linalg.norm(rel[:2, 3])
        dyaw = so3(rel[:3, :3]).as_euler("zyx")[0] * yaw_scale + math.radians(drift) * dist + rng.normal(0, 0.002)
        out.append(out[-1] @ se3(Rotation.from_euler("z", dyaw).as_matrix(), [d[0], d[1], 0]))
    return out


def perturb(T, w_deg, d, pivot=None):
    """Rotate by Exp(w) (base axes) about `pivot` (base, m; default the camera centre), then shift by d."""
    R = Rotation.from_rotvec(np.radians(w_deg)).as_matrix()
    c = T[:3, 3] if pivot is None else np.asarray(pivot)
    return se3(R @ T[:3, :3], c + R @ (T[:3, 3] - c) + d)


def make_perturbation(n, rng, base_from_opt):
    fish = {}
    for c in FISHEYES:
        ax = rng.normal(size=3)
        tr = rng.normal(size=3)
        fish[c] = {"rot_deg": list(ax / np.linalg.norm(ax) * abs(rng.normal(1.0, 0.3))),
                   "trans_m": list(tr / np.linalg.norm(tr) * (0.05 if "front" in c else 0.02))}
    t = np.arange(n) / RATE
    oak = {}
    for c in OAKS:
        sig = []
        for amp in [rng.uniform(1.0, 3.0)] * 3 + [0.01] * 3:  # peak deg x3 (one level per OAK), m x3
            fr, ph = rng.uniform(0.1, 0.6, 3), rng.uniform(0, 2 * math.pi, 3)
            s = sum(np.sin(2 * math.pi * f * t + p) for f, p in zip(fr, ph))
            sig.append(s / np.abs(s).max() * amp * rng.uniform(0.6, 1.0))
        sig = np.stack(sig, 1)
        pivot = base_from_opt[c][:3, 3] - [0, 0, 0.3]
        oak[c] = {"pivot_base_m": pivot.round(5).tolist(), "rot_deg": sig[:, :3].round(4).tolist(),
                  "trans_m": sig[:, 3:].round(5).tolist()}
    return {"fisheye_calibration_error": fish, "oak_wobble": oak,
            "model": "On the true base_from_optical T = [R, t]: rotate by Exp(rot_deg) (rotation vector, deg, base "
                     "axes) about a pivot, then add trans_m (base, m): T' = [Exp(w) R, p + Exp(w) (t - p) + d]. "
                     "Fisheyes: fixed per clip, pivot = the camera centre (|rot| ~ 1 deg, |trans| 5 cm front pair, "
                     "2 cm others). OAKs: one row per frame, pivot_base_m = 0.3 m below the camera (base z); each axis "
                     "a sum of three 0.1-0.6 Hz sinusoids, peak 1-3 deg (+ ~1 cm extra shift), independent per OAK."}


# ---------------------------------------------------------------- capture

def jpg(img):
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])[1].tobytes()


def capture(level, out, frames, fisheye_gt_every, seed, overrides, persist=False):
    L = {**LEVELS[level], **{k: v for k, v in overrides.items() if v is not None}}
    rng = np.random.default_rng(seed)
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    work = Path("/mnt/data/mcf/sim") / f"raw_{out.name}"
    shutil.rmtree(work, ignore_errors=True)

    print("editor: level", L["map"], flush=True)
    ue("load", timeout=60)
    ue("stop")
    ue_wait(lambda s: not s["pie"], "PIE end", 120)
    ue("open_level", path=L["map"], timeout=600)
    ue("regenerate", preset=L["preset"], seed=L["seed"])  # also stops generate-on-begin-play
    ue_wait(lambda s: not s["generating"], "worldgen", 900)
    # mounts need the chair's ride height and wrist camera, measured in PIE; the faces' mounts are fixed, so
    # spawn with a nominal height first and re-place after setup
    nominal = renders({**{n: mount(*m) for n, m in FISHEYE_MOUNTS.items()},
                       "scene_camera": np.eye(4), "wrist_camera": np.eye(4)}, 0.05)
    ue("spawn_and_play", cams=[dict(name=n, w=r["w"], h=r["h"], fov=r["fov"]) for n, r in nominal.items()],
       exposure=L["exposure"], persist=persist)
    ue_wait(lambda s: s["pie"], "PIE start", 900)
    time.sleep(15)  # let the chair and arm settle
    info = ue("setup", timeout=120)
    print("robot: height %.1f cm, arm joints %s, body %s" % (info["height"], np.round(info["arm_joints"], 1), info["body"]),
          flush=True)
    base_from_opt = rig(info)
    rend = renders(base_from_opt, info["height"] / 100)
    ue("place", rel={n: {k: r[k] for k in ("loc", "axes", "w", "h")} for n, r in rend.items()})

    route = [(x / 100, -y / 100) for x, y in L["route"]] if L.get("route") else pick_route(info["manifest"])
    path = plan(route, frames, L["speed"])
    job = dict(out=str(work), frames=[[x * 100, -y * 100, -math.degrees(yaw)] for x, y, yaw in path], warmup=int(persist),
               self_frames=[0], self_cams=[n for n in rend])
    (out.parent).mkdir(parents=True, exist_ok=True)
    print(f"route {len(route)} pts, {len(path)} frames; rendering {len(rend)} captures a frame", flush=True)
    ue("run", job=job)

    cams_meta = {}
    for n in FISHEYES:
        cams_meta[n] = dict(model="fisheye", **FISHEYE_K, base_from_optical=base_from_opt[n].tolist())
    for n in OAKS:
        cams_meta[n] = dict(model="pinhole", width=OAK_SIZE[0], height=OAK_SIZE[1],
                            K=pinhole_K(*OAK_SIZE, OAK_FOV[n]).tolist(), base_from_optical=base_from_opt[n].tolist())
    fcams = {n: Fisheye(n, **{k: v for k, v in FISHEYE_K.items() if k != "k"}, k=np.array(FISHEYE_K["k"]),
                        base_from_optical=base_from_opt[n]) for n in FISHEYES}
    maps = {n: FisheyeMaps(fcams[n]) for n in FISHEYES}
    writer = ClipWriter(out, cams_meta, gt_dtype=np.float16)
    world_from_base, secs, chair = [], [], {}
    h = info["height"] / 100
    for k in range(len(path)):
        done = work / "raw" / f"{k:06d}.json"
        t0 = time.time()
        while not done.exists():
            if time.time() - t0 > 300:
                raise TimeoutError(f"frame {k}: {ue('status', timeout=60)}")
            time.sleep(0.5)
        rec = json.loads(done.read_text())
        folder = work / "raw" / f"{k:06d}"
        Twb = ros_pose(rec["root"], rec["axes"], h)
        world_from_base.append(Twb)
        if k == 0:  # the renders really sit where the rig says (within float noise)
            err = max(np.abs(np.linalg.inv(Twb) @ ros_optical(**rec["cams"][n]) - r["T"]).max() for n, r in rend.items())
            print(f"render pose check: max |base_from_render - rig| = {err:.2e}", flush=True)
            assert err < 2e-3, err
        cams = {}
        for n in FISHEYES:
            col = [read_rgb_exr(folder / f"{n}.{f}_hdr.exr") for f in FACES]
            dep = [read_exr(folder / f"{n}.{f}.exr") for f in FACES]
            img, rng_m = maps[n].render(col, dep)
            cams[n] = {"image": img, "valid": maps[n].valid, "gt": rng_m if k % fisheye_gt_every == 0 else None,
                       "base_from_optical": base_from_opt[n]}
            if k == 0:
                selfz = [read_exr(folder / f"{n}.{f}_self.exr") for f in FACES]
                self_ok = maps[n].sample([((s < SKY_CM) & (np.abs(s - d) < 1.0)).astype(np.uint8) for s, d in zip(selfz, dep)],
                                         cv2.INTER_NEAREST).astype(bool) & maps[n].valid
                chair[n] = (self_ok, float(self_ok.sum() / maps[n].valid.sum()))
        for n in OAKS:
            z = read_exr(folder / f"{n}.exr")
            gt = np.where(z < SKY_CM, z / 100, 0).astype(np.float32)
            cams[n] = {"image": read_rgb_exr(folder / f"{n}_hdr.exr"), "gt": gt,
                       "depth": oak_noise(gt, rng), "base_from_optical": base_from_opt[n]}
            if k == 0:
                s = read_exr(folder / f"{n}_self.exr")
                m = (s < SKY_CM) & (np.abs(s - z) < 1.0)
                chair[n] = (m, float(m.mean()))
        if k == 0:  # one exposure for the whole clip: frame 0's median luminance -> 0.18, plus the level's EV offset
            lum = np.concatenate([luminance(c["image"])[c.get("valid", True) & np.ones(c["image"].shape[:2], bool)]
                                  for c in cams.values()])
            ev = float(np.log2(0.18 / max(np.median(lum), 1e-6)) + L["exposure"])
            # highlight cap: sun/shadow outdoors puts the median in the shadows and clipped 50-70% of the sunlit pixels
            ev = min(ev, float(np.log2(2.0 / max(np.percentile(lum, 99), 1e-6))))
            print(f"exposure: EV {ev:+.2f} (frame-0 median luminance {np.median(lum):.4g}, "
                  f"p99 {np.percentile(lum, 99):.4g})", flush=True)
        for c in cams.values():
            c["image"] = jpg(tonemap(c.pop("image"), ev))
            c.pop("valid", None)
        writer.add(k / RATE, np.linalg.inv(world_from_base[0]) @ Twb, None, cams)
        secs.append(rec["seconds"])
        shutil.rmtree(folder)
        done.unlink()
        if k % 10 == 0:
            print(f"frame {k}: render {rec['seconds']:.1f} s", flush=True)
    writer.close()  # PIE is left running: ending it intermittently deadlocks the editor (Pixel Streaming
    # teardown), so the editor is stopped after each clip instead (sim_launch.sh starts a fresh one per clip)

    # odometry, IMU, perturbations; rewrite frames.jsonl with them, write frames_wobble.jsonl
    T = np.stack([np.linalg.inv(world_from_base[0]) @ W for W in world_from_base])
    imu = imu_from_poses(T, rng)
    odo = noisy_odom(T, rng)
    pert = make_perturbation(len(T), rng, base_from_opt)
    lines = [json.loads(s) for s in (out / "frames.jsonl").read_text().splitlines()]
    wob = []
    for k, r in enumerate(lines):
        r["imu"] = imu[k]
        r["odom_noisy"] = odo[k].tolist()
        r["gt_world_from_base"] = T[k].tolist()
        w = json.loads(json.dumps(r))
        w["odom_from_base"] = odo[k].tolist()  # what the robot reports
        for n in FISHEYES:
            p = pert["fisheye_calibration_error"][n]
            w["cams"][n]["base_from_optical"] = perturb(base_from_opt[n], p["rot_deg"], p["trans_m"]).tolist()
        for n in OAKS:
            p = pert["oak_wobble"][n]
            w["cams"][n]["base_from_optical"] = perturb(base_from_opt[n], p["rot_deg"][k], p["trans_m"][k],
                                                        p["pivot_base_m"]).tolist()
        wob.append(w)
    (out / "frames.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines))
    (out / "frames_wobble.jsonl").write_text("".join(json.dumps(r) + "\n" for r in wob))
    for n, (m, _) in chair.items():
        (out / "chair_mask").mkdir(exist_ok=True)
        cv2.imwrite(str(out / "chair_mask" / f"{n}.png"), m.astype(np.uint8) * 255)
    meta = json.loads((out / "meta.json").read_text())
    meta.update(source="ramms-sim", level=level, map=L["map"], preset=L["preset"], seed=L["seed"], rate_hz=RATE,
                exposure_ev_offset=L["exposure"], exposure_ev=ev, tonemap="linear scene colour x 2^exposure_ev, ACES "
                "fitted (Narkowicz), sRGB; one exposure per clip", speed_mps=L["speed"], noise_seed=seed, chair_actors=info["body"],
                path_length_m=float(np.linalg.norm(np.diff(T[:, :2, 3], axis=0), axis=1).sum()),
                odom_noise=dict(scale=1.15, yaw_drift_deg_per_m=2.0, yaw_scale_sigma=0.02, step_noise=0.01),
                chair_mask_format="chair_mask/<cam>.png: uint8, camera resolution, 255 = the pixel sees the chair / "
                                  "robot (body, wheels, arm in its fixed home pose, gripper) or the seated rider, 0 = scene. Rendered once "
                                  "(frame 0) with only the robot visible and depth-tested against the full render; "
                                  "valid for every frame (chair rigid, arm held fixed). Fisheye pixels > 100 deg off "
                                  "axis are outside the rendered field (black image, gt 0) and 0 in the mask.",
                world_from_odom=world_from_base[0].tolist(), perturbation=pert,
                chair_fraction={n: round(f, 4) for n, (_, f) in chair.items()},
                fisheye_gt_every=fisheye_gt_every, render_seconds_per_frame=float(np.mean(secs)),
                notes="Kinematic chair on the WorldGen route, game paused; base_link = chair root dropped to the floor. "
                      "Fisheyes from 5 cube faces (1024 px, 92 deg). gt (float16 .npy) = z-depth (pinhole) / ray range "
                      "(fisheye), m, 0 = none (sky / beyond 100 deg); fisheye gt on every fisheye_gt_every'th frame. "
                      "frames.jsonl: odom_from_base = ground truth, true mounts. frames_wobble.jsonl: odom_from_base = "
                      "noisy wheel odometry (= odom_noisy), perturbed mounts (see perturbation). Both carry "
                      "gt_world_from_base (truth, odom frame = base at frame 0), odom_noisy and imu {gyro rad/s, accel "
                      "m/s^2 specific force, q xyzw} from GT + noise/bias. OAK depth = gt + OAK-like noise/dropouts.")
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print("chair fraction:", meta["chair_fraction"], flush=True)
    shutil.rmtree(work, ignore_errors=True)
    if out.parent == CLIPS:
        link = LINKS / out.name
        if link.is_symlink() or not link.exists():
            link.unlink(missing_ok=True)
            link.symlink_to(out)
    print(f"render {np.mean(secs):.1f} s/frame", flush=True)


# ---------------------------------------------------------------- verification

def _rays(cam):
    """All pixels' rays (H*W, 3): unit for fisheyes (x range), z = 1 for pinholes (x z-depth)."""
    uu, vv = np.meshgrid(np.arange(cam.width), np.arange(cam.height))
    uv = np.stack([uu.ravel(), vv.ravel()], 1).astype(float)
    return (cam.unproject(uv) if isinstance(cam, Fisheye) else cam.rays(uv)).astype(np.float32)


def pixel_check(clip, frames, n_pts=3000, win=10, seed=0):
    """GT consistency in pixels: lift camera A's GT at random pixels to 3D with A's pose and intrinsics, project into
    B, and find the B pixel (within +-win) whose GT 3D point is nearest; accept if within 0.5 % of range + 5 mm (else
    occluded / off-surface). Residual = that pixel - the projection (px; nearest-pixel quantisation adds ~0.4 px
    to the median |r|). Rows: (frame, A, A's cube face or '-', B, n, median |r|, median du, median dv)."""
    rng = np.random.default_rng(seed)
    names = FISHEYES + OAKS
    rays = {n: _rays(clip[frames[0]].cams[n]) for n in names}
    face = {n: FisheyeMaps(clip[frames[0]].cams[n]).face for n in FISHEYES}
    off = np.stack(np.meshgrid(np.arange(-win, win + 1), np.arange(-win, win + 1)), -1).reshape(-1, 2)
    rows = []
    for k in frames:
        fr = clip[k]
        gts = {n: fr.gt(n) for n in names}
        for a in names:
            ca, ga = fr.cams[a], gts[a]
            if ga is None:
                continue
            v, u = np.nonzero(ga > 0)
            sel = rng.choice(len(u), min(n_pts, len(u)), replace=False)
            u, v = u[sel], v[sel]
            P = transform(ca.base_from_optical, rays[a][v * ca.width + u] * ga[v, u][:, None])
            fa = face[a][v, u] if a in face else np.full(len(u), -1)
            for b in names:
                cb, gb = fr.cams[b], gts[b]
                if b == a or gb is None:
                    continue
                p = transform(np.linalg.inv(cb.base_from_optical), P)
                uv, ok = cb.project(p)
                if isinstance(cb, Fisheye):
                    ok = ok < np.radians(MAX_THETA)
                ok &= (uv[:, 0] >= 0) & (uv[:, 0] <= cb.width - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= cb.height - 1)
                if ok.sum() < 50:
                    continue
                uvo, po, fo = uv[ok], p[ok], fa[ok]
                cand = np.round(uvo)[:, None, :].astype(int) + off[None]
                inside = (cand[..., 0] >= 0) & (cand[..., 0] < cb.width) & (cand[..., 1] >= 0) & (cand[..., 1] < cb.height)
                cu, cv = cand[..., 0].clip(0, cb.width - 1), cand[..., 1].clip(0, cb.height - 1)
                g = gb[cv, cu]
                Q = rays[b][cv * cb.width + cu] * g[..., None]
                d = np.linalg.norm(Q - po[:, None, :], axis=-1)
                d[~inside | (g <= 0)] = np.inf
                j = d.argmin(1)
                dmin = d[np.arange(len(j)), j]
                hit = dmin < 0.005 * np.linalg.norm(po, axis=1) + 0.005
                r = (cand[np.arange(len(j)), j] - uvo)[hit]
                for f in sorted(set(fo[hit])):
                    rf = r[fo[hit] == f]
                    if len(rf) >= 30:
                        rows.append((k, a, "-" if f < 0 else "frlud"[f], b, len(rf), float(np.median(np.linalg.norm(rf, axis=1))),
                                     float(np.median(rf[:, 0])), float(np.median(rf[:, 1]))))
    return rows


def verify(clip_dir, sheet):
    """Fisheye GT round trip: pixels -> unproject x range -> base -> scene/wrist OAK and the other fisheyes
    (target pixels on the chair mask skipped). Residual error = occlusion between viewpoints + nearest sampling."""
    clip = Clip(clip_dir)
    chair = {n: cv2.imread(str(Path(clip_dir) / "chair_mask" / f"{n}.png"), cv2.IMREAD_GRAYSCALE) > 0 for n in FISHEYES + OAKS}
    ks = [i for i in range(len(clip)) if clip.records[i]["cams"]["fisheye_front_left"]["gt_depth"]]
    rng = np.random.default_rng(0)
    rows = []
    for k in ks[:: max(len(ks) // 5, 1)]:
        fr = clip[k]
        for src in FISHEYES:
            cam, gt = fr.cams[src], fr.gt(src)
            v, u = np.nonzero(gt > 0)
            if len(u) == 0:
                continue
            sel = rng.choice(len(u), min(4000, len(u)), replace=False)
            uv = np.stack([u[sel], v[sel]], 1).astype(float)
            P = transform(cam.base_from_optical, cam.unproject(uv) * gt[v[sel], u[sel]][:, None])
            for dst in OAKS + FISHEYES:
                if dst == src:
                    continue
                d = fr.cams[dst]
                g = fr.gt(dst)
                if g is None:
                    continue
                p = transform(np.linalg.inv(d.base_from_optical), P)
                if isinstance(d, Fisheye):
                    uv2, th = d.project(p)
                    ok = th < np.radians(90)
                    pred = np.linalg.norm(p, axis=1)
                else:
                    uv2, ok = d.project(p)
                    pred = p[:, 2]
                uu, vv = np.round(uv2[:, 0]).astype(int), np.round(uv2[:, 1]).astype(int)
                ok &= (uu >= 0) & (uu < d.width) & (vv >= 0) & (vv < d.height)
                ok[ok] &= ~chair[dst][vv[ok], uu[ok]]  # the chair occludes the target there
                if ok.sum() < 30:
                    continue
                ref = g[vv[ok], uu[ok]]
                m = ref > 0
                e = (pred[ok][m] - ref[m]) / ref[m]  # > 0: the target sees something nearer (occluder)
                vis = np.abs(e) < 0.02
                rows.append((k, src, dst, int(m.sum()), float(np.median(np.abs(e[vis]))) if vis.any() else np.nan,
                             float(vis.mean()), float(np.mean(e > 0.02)), float(np.mean(e < -0.02))))
    print("frame source -> target: n, median |rel err| where consistent (<2 %), share consistent, occluded, "
          "see-through (target sees farther than the point: a GT inconsistency unless at edges / thin geometry)")
    for r in rows:
        print("%3d %-20s -> %-20s %6d %.5f %.3f %.3f %.3f" % r)
    n = np.array([r[3] for r in rows])
    med = float(np.nanmedian([r[4] for r in rows]))
    see = float(np.sum(n * [r[7] for r in rows]) / n.sum())
    prow = pixel_check(clip, ks[:: max(len(ks) // 3, 1)][:3])
    print("pixel check (frame, A, A face, B, n, median |r| px, median du, dv):")
    for r in prow:
        print("%3d %-20s %s -> %-20s %5d %.2f %+.2f %+.2f" % r)
    pn = np.array([r[4] for r in prow])
    pmed = float(np.median(np.repeat([r[5] for r in prow], pn)))
    print(f"pixel check: median |r| {pmed:.2f} px over {pn.sum()} points ({len(prow)} rows)")
    print(f"overall: median rel err {med:.5f}, consistent {np.sum(n * [r[5] for r in rows]) / n.sum():.3f}, "
          f"occluded {np.sum(n * [r[6] for r in rows]) / n.sum():.3f}, see-through {see:.4f} over {len(rows)} pairs")

    # contact sheet: middle frame with GT
    fr = clip[ks[len(ks) // 2]]
    tiles = []
    for n in FISHEYES:
        img = cv2.resize(fr.image(n), (480, 300))
        g = fr.gt(n)
        gc = cv2.applyColorMap((255 * np.clip(g / 8, 0, 1)).astype(np.uint8), cv2.COLORMAP_TURBO)
        gc[g == 0] = 0
        tiles.append(np.hstack([img, cv2.resize(gc, (480, 300), interpolation=cv2.INTER_NEAREST)]))
    for n in OAKS:
        img = cv2.resize(fr.image(n), (320, 200))
        g, d = fr.gt(n), fr.depth(n)
        cm = [cv2.applyColorMap((255 * np.clip(x / 8, 0, 1)).astype(np.uint8), cv2.COLORMAP_TURBO) * (x > 0)[..., None]
              for x in (g, d)]
        tiles.append(np.hstack([img, cv2.resize(cm[0], (320, 200)), cv2.resize(cm[1], (320, 200))]))
    for i, t in enumerate(tiles):
        cv2.putText(t, (FISHEYES + OAKS)[i], (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    rowsimg = [np.hstack(tiles[i:i + 2]) for i in range(0, 6, 2)] + [np.hstack(tiles[6:8] + [np.zeros((200, 0, 3), np.uint8)])]
    W = max(r.shape[1] for r in rowsimg)
    rowsimg = [np.pad(r, ((0, 0), (0, W - r.shape[1]), (0, 0))) for r in rowsimg]
    cv2.imwrite(str(sheet), np.vstack(rowsimg))
    print("sheet", sheet)
    return med


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("level", nargs="?", choices=sorted(LEVELS))
    ap.add_argument("--name", help="clip name (default sim_LEVEL): written to ~/mcf_scratch/clips/NAME, linked from "
                                   "/mnt/data/mcf/clips/NAME")
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--out", help="explicit output dir instead (no symlink)")
    ap.add_argument("--preset")
    ap.add_argument("--map")
    ap.add_argument("--level-seed", type=int, help="WorldGen seed")
    ap.add_argument("--exposure", type=float)
    ap.add_argument("--persist", action="store_true", help="keep a view state per capture (lots of VRAM)")
    ap.add_argument("--fisheye-gt-every", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verify", metavar="CLIP")
    a = ap.parse_args()
    if a.verify:
        verify(a.verify, Path(a.verify) / "contact_sheet.jpg")
        return
    out = a.out or CLIPS / (a.name or f"sim_{a.level}")
    capture(a.level, out, a.frames, a.fisheye_gt_every, a.seed,
            dict(preset=a.preset, map=a.map, seed=a.level_seed, exposure=a.exposure), a.persist)
    verify(out, Path(out) / "contact_sheet.jpg")


if __name__ == "__main__":
    main()
