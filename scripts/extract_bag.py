#!/usr/bin/env python3
"""Bag -> clip (mcf/dataset.py format). No ROS needed (rosbags).

  python scripts/extract_bag.py BAG OUT [--start S] [--end S] [--fps 10] [--mounts cameras.yaml] [--list]

Synced to fisheye_front_left at --fps; every other camera's nearest frame within its tolerance. Camera
poses per frame come from the bag's TF (base_link -> camera optical), with camera roots re-attached from
--mounts (latest calibration) when given. JPEG/PNG bytes are copied, not re-encoded.
"""

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcf.camera import BODY_FROM_OPTICAL, quat_to_R, se3  # noqa: E402
from mcf.dataset import FISHEYES, OAKS, ClipWriter  # noqa: E402
from mcf.tf import TFBuffer, msg_to_T  # noqa: E402

BASE = "base_link"
TOL = {"fisheye": 0.02, "oak": 0.04}


def stamp(m):
    return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9


def find_topics(topics):
    """camera -> {image, depth, info, depth_info} topic names present in the bag."""
    out = {}
    for c in FISHEYES:
        for img in (f"/{c}/image_raw/compressed", f"/{c}/image_raw"):
            if img in topics:
                out[c] = {"image": img, "info": f"/{c}/camera_info" if f"/{c}/camera_info" in topics else None}
                break
    for c in OAKS:
        imgs = [t for t in topics if t.startswith(f"/{c}/") and "color" in t
                and (t.endswith("/compressed") or t.endswith("/image_raw"))]
        deps = [t for t in topics if t.startswith(f"/{c}/") and "depth" in t
                and (t.endswith("compressedDepth") or t.endswith("image_rect_raw") or t.endswith("depth/image_raw"))]
        imgs = sorted(imgs, key=lambda t: (not t.endswith("/compressed"), len(t)))  # prefer compressed
        deps = sorted(deps, key=lambda t: (not t.endswith("compressedDepth"), len(t)))
        if imgs:
            img = imgs[0]
            out[c] = {"image": img, "info": img.split("/image_raw")[0] + "/camera_info",
                      "depth": deps[0] if deps else None}
            out[c]["info"] = out[c]["info"] if out[c]["info"] in topics else None
    return out


def decode_compressed_depth(data):
    """compressed_depth_image_transport: 12-byte config header, then PNG (16UC1 mm)."""
    b = bytes(data)
    i = b.find(b"\x89PNG")
    return b[i:] if i >= 0 else None


def encode_image(m):
    """CompressedImage -> its bytes; raw Image -> JPEG bytes."""
    if not hasattr(m, "encoding"):
        return bytes(m.data)
    a = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, -1)
    if m.encoding in ("rgb8", "rgba8"):
        a = cv2.cvtColor(a[..., :3], cv2.COLOR_RGB2BGR)
    elif m.encoding in ("bgra8",):
        a = a[..., :3]
    return cv2.imencode(".jpg", np.ascontiguousarray(a), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()


def encode_depth(m):
    """compressedDepth -> its PNG; raw 16UC1 (mm) / 32FC1 (m) -> 16-bit PNG bytes (mm)."""
    if not hasattr(m, "encoding"):
        return decode_compressed_depth(m.data)
    if m.encoding == "32FC1":
        a = np.frombuffer(bytes(m.data), np.float32).reshape(m.height, m.width)
        a = np.nan_to_num(a * 1000.0, nan=0, posinf=0).clip(0, 65535).astype(np.uint16)
    else:
        a = np.frombuffer(bytes(m.data), np.uint16).reshape(m.height, m.width)
    return cv2.imencode(".png", a)[1].tobytes()


def synced(pairs):
    """(header stamp, record time) pairs -> header stamps on the record clock if they're > 0.5 s apart."""
    if not pairs:
        return np.zeros(0)
    h, rec = np.array(pairs).T
    off = np.median(rec - h)
    return h + off if abs(off) > 0.5 else h


def interp_pose(ts, Ts, t):
    from scipy.spatial.transform import Rotation, Slerp
    i = int(np.searchsorted(ts, t))
    if i == 0 or i == len(ts):
        return Ts[min(i, len(ts) - 1)]
    a = (t - ts[i - 1]) / max(ts[i] - ts[i - 1], 1e-9)
    R = Slerp([0, 1], Rotation.from_matrix([Ts[i - 1][:3, :3], Ts[i][:3, :3]]))([a]).as_matrix()[0]
    return se3(R, (1 - a) * Ts[i - 1][:3, 3] + a * Ts[i][:3, 3])


def load_mounts(path):
    m = yaml.safe_load(Path(path).read_text())["mounts"]["ros__parameters"]
    return {n: (m[n]["parent"], se3(quat_to_R(m[n]["quat_xyzw"]), m[n]["xyz"])) for n in m["transforms"]}


def info_meta(info, model_hint):
    K = np.array(info.k).reshape(3, 3)
    d = list(info.d)
    if model_hint == "fisheye" or info.distortion_model == "equidistant":
        return {"model": "fisheye", "width": int(info.width), "height": int(info.height), "fx": K[0, 0],
                "fy": K[1, 1], "cx": K[0, 2], "cy": K[1, 2], "k": (d + [0, 0, 0, 0])[:4]}
    if any(abs(x) > 1e-9 for x in d):
        print(f"  warning: {info.header.frame_id} has distortion {d}; treated as pinhole", file=sys.stderr)
    return {"model": "pinhole", "width": int(info.width), "height": int(info.height), "K": K.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bag")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--start", type=float, default=0.0, help="seconds from bag start")
    ap.add_argument("--end", type=float, default=1e9)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--mounts", action="append", default=[],
                    help="rammp-deployments robots/<robot>/transforms/{cameras,world}.yaml; repeatable. Overrides the "
                         "bag's static transforms for those frames (a bag may predate the latest calibration)")
    ap.add_argument("--list", action="store_true", help="print topics and exit")
    a = ap.parse_args()

    ts = get_typestore(Stores.ROS2_HUMBLE)
    with AnyReader([Path(a.bag)], default_typestore=ts) as r:
        topics = {c.topic: (c.msgtype, c.msgcount) for c in r.connections}
        if a.list or not a.out:
            t0 = r.start_time * 1e-9
            print(f"duration {(r.end_time - r.start_time) * 1e-9:.1f} s, start {t0:.1f}")
            for t, (ty, n) in sorted(topics.items()):
                print(f"{n:8d}  {t}  [{ty}]")
            print(json.dumps(find_topics(topics), indent=1))
            return
        cams = find_topics(topics)
        print("cameras:", list(cams), file=sys.stderr)
        t_lo, t_hi = r.start_time * 1e-9 + a.start, r.start_time * 1e-9 + a.end

        tf = TFBuffer()
        infos, imgs, deps = {}, defaultdict(list), defaultdict(list)
        odom, imu = [], []
        topic_role = {}
        for c, e in cams.items():
            for role in ("image", "depth", "info"):
                if e.get(role):
                    topic_role[e[role]] = (c, role)
        wanted = set(topic_role) | {"/tf", "/tf_static", "/base/odom", "/base/imu"}
        conns = [c for c in r.connections if c.topic in wanted]
        for conn, t_ns, raw in r.messages(connections=conns):
            t_rec = t_ns * 1e-9
            if conn.topic == "/tf_static":
                for tr in r.deserialize(raw, conn.msgtype).transforms:
                    tf.add(tr.header.frame_id, tr.child_frame_id, msg_to_T(tr.transform))
                continue
            if t_rec < t_lo - 5.0 or t_rec > t_hi + 5.0:
                continue
            m = r.deserialize(raw, conn.msgtype)
            if conn.topic == "/tf":
                for tr in m.transforms:
                    tf.add(tr.header.frame_id, tr.child_frame_id, msg_to_T(tr.transform), stamp(tr))
            elif conn.topic == "/base/odom":
                p, q = m.pose.pose.position, m.pose.pose.orientation
                odom.append((stamp(m), t_rec, se3(quat_to_R([q.x, q.y, q.z, q.w]), [p.x, p.y, p.z]),
                             m.header.frame_id, m.child_frame_id))
            elif conn.topic == "/base/imu":
                o, w, acc = m.orientation, m.angular_velocity, m.linear_acceleration
                imu.append((stamp(m), t_rec, {"q_xyzw": [o.x, o.y, o.z, o.w], "gyro": [w.x, w.y, w.z],
                                       "accel": [acc.x, acc.y, acc.z], "frame": m.header.frame_id}))
            else:
                cam, role = topic_role[conn.topic]
                if role == "info":
                    infos.setdefault(cam, m)
                elif role == "image":
                    imgs[cam].append((stamp(m), encode_image(m), m.header.frame_id))
                else:
                    deps[cam].append((stamp(m), encode_depth(m), m.header.frame_id))

    for mf in a.mounts:  # re-attach frames with the latest calibration
        for child, (parent, T) in load_mounts(mf).items():
            tf.static[child] = (parent, T)
            tf.dyn_parent.pop(child, None)

    ref = "fisheye_front_left" if "fisheye_front_left" in cams else next(iter(cams))
    cams_meta = {}
    for c in cams:
        if c not in infos:
            print(f"  {c}: no camera_info, skipped", file=sys.stderr)
            continue
        cams_meta[c] = info_meta(infos[c], "fisheye" if c in FISHEYES else "pinhole")
    w = ClipWriter(a.out, {})
    # the base board's clock is not synced to the cameras': shift its stamps by the median record lag
    odom_t, imu_t = synced([o[:2] for o in odom]), synced([i[:2] for i in imu])
    last, stats = -1e9, defaultdict(int)
    print({c: len(v) for c, v in imgs.items()}, "odom", len(odom), "imu", len(imu), file=sys.stderr)
    for t, _, _ in imgs[ref]:
        if t < t_lo or t > t_hi or t - last < 1.0 / a.fps - 1e-3:
            continue
        frame = {}
        for c in cams_meta:
            tol = TOL["fisheye" if c in FISHEYES else "oak"]
            if not imgs[c]:
                continue
            j = int(np.argmin([abs(x[0] - t) for x in imgs[c]]))
            ti, data, fid = imgs[c][j]
            if abs(ti - t) > tol:
                stats[f"{c}_late"] += 1
                continue
            optical = fid or f"{c}_optical_frame"
            try:
                T = tf.lookup(BASE, optical, ti)
            except KeyError:
                T = tf.lookup(BASE, c, ti) @ se3(BODY_FROM_OPTICAL)  # driver frame not in TF: assume ROS optical
                stats[f"{c}_assumed_optical"] += 1
            e = {"image": data, "base_from_optical": T, "dt": ti - t}
            cams_meta[c].setdefault("base_from_optical", np.asarray(T).tolist())  # nominal mount: first frame's TF
            if c in deps and deps[c]:
                k = int(np.argmin([abs(x[0] - ti) for x in deps[c]]))
                if abs(deps[c][k][0] - ti) < 0.02 and deps[c][k][1] is not None:
                    e["depth"] = deps[c][k][1]
            frame[c] = e
        if ref not in frame:
            continue
        pose = interp_pose(odom_t, [o[2] for o in odom], t) if odom else np.eye(4)
        im = imu[int(np.argmin(np.abs(imu_t - t)))][2] if imu else None
        w.add(t, pose, im, frame)
        last = t
    # depth images on OAKs are aligned to color, so they share its intrinsics; record the model in meta
    meta = {"cameras": cams_meta, "source": {"bag": str(a.bag), "start": a.start, "end": a.end, "fps": a.fps,
                                             "mounts": a.mounts, "odom_frames": odom[0][3:5] if odom else None}}
    (Path(a.out) / "meta.json").write_text(json.dumps(meta, indent=1, default=float))
    w.close()
    print(f"wrote {w.n} frames to {a.out}; {dict(stats)}", file=sys.stderr)


if __name__ == "__main__":
    main()
