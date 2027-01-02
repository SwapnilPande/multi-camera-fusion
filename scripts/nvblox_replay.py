#!/usr/bin/env python3
"""Feed live_replay.py's output to nvblox at a fixed frame rate, then save its mesh (ROS 2, inside the lab's nvblox image).

  nvblox_replay.py DIR OUT.ply [--hz 5] [--snapshots DIR]     --snapshots: not timed; saves the mesh after every frame

DIR/<i>.npz: views (V,H,W) metres, rgb (V,H,W,3), view_T (V,4,4) base_from_view, odom_T (4,4), K (3,3); optional OAKs: oak_depth,
oak_rgb, oak_T, oak_K.
All views go to nvblox's camera_0, each with its own frame id; nvblox looks its pose up in TF.
"""

import argparse
import sys
import time
from array import array
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from nvblox_msgs.srv import FilePath
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster


def quat(R):
    """xyzw of a rotation matrix (from the eigenvector of its 4x4 K matrix)."""
    (a, b, c), (d, e, f), (g, h, i) = R
    M = np.array([[a - e - i, 0, 0, 0], [b + d, e - a - i, 0, 0], [c + g, f + h, i - a - e, 0], [h - f, c - g, d - b, a + e + i]])
    return np.linalg.eigh(M / 3, UPLO="L")[1][:, 3]


def tf(parent, child, T, stamp):
    m = TransformStamped()
    m.header.stamp, m.header.frame_id, m.child_frame_id = stamp, parent, child
    t, r = m.transform.translation, m.transform.rotation
    t.x, t.y, t.z = map(float, T[:3, 3])
    r.x, r.y, r.z, r.w = map(float, quat(T[:3, :3]))
    return m


def image(a, encoding, stamp, frame):
    m = Image()
    m.header.stamp, m.header.frame_id, m.encoding = stamp, frame, encoding
    m.height, m.width, m.step = a.shape[0], a.shape[1], a.strides[0]
    m.data = array("B", a.tobytes())  # rclpy checks plain bytes one by one
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("ply")
    ap.add_argument("--hz", type=float, default=5.0)
    ap.add_argument("--last", type=int, default=10**9, help="stop after this clip frame")
    ap.add_argument("--snapshots")
    a = ap.parse_args()
    rclpy.init()
    node = rclpy.create_node("nvblox_replay")
    pub = {k: node.create_publisher(t, f"/camera_0/{k}", 100) for k, t in
           (("depth/image", Image), ("depth/camera_info", CameraInfo), ("color/image", Image), ("color/camera_info", CameraInfo))}
    static, moving = StaticTransformBroadcaster(node), TransformBroadcaster(node)
    save = node.create_client(FilePath, "/nvblox_node/save_ply")
    if not save.wait_for_service(60):
        sys.exit("REPLAY nvblox_node did not come up")

    def write(path):
        f = save.call_async(FilePath.Request(file_path=path))
        rclpy.spin_until_future_complete(node, f, timeout_sec=60)
        return f

    files, late = [f for f in sorted(Path(a.dir).glob("*.npz")) if int(f.stem) <= a.last], 0
    frames, took = [dict(np.load(f)) for f in files], []
    static.sendTransform([tf("base_link", f"view_{k}", T, node.get_clock().now().to_msg()) for k, T in enumerate(frames[0]["view_T"])])
    time.sleep(2)
    for fr in frames:
        t0, stamp = time.time(), node.get_clock().now().to_msg()
        oaks = range(len(fr.get("oak_T", ())))
        moving.sendTransform([tf("odom", "base_link", fr["odom_T"], stamp)] +
                             [tf("base_link", f"oak_{k}", fr["oak_T"][k], stamp) for k in oaks])
        items = [(f"view_{k}", d, rgb, fr["K"]) for k, (d, rgb) in enumerate(zip(fr["views"], fr["rgb"]))]
        items += [(f"oak_{k}", fr["oak_depth"][k], fr["oak_rgb"][k], fr["oak_K"][k]) for k in oaks]
        for name, d, rgb, K in items:
            info = CameraInfo(height=d.shape[0], width=d.shape[1], distortion_model="plumb_bob", d=[0.0] * 5)
            info.header.stamp, info.header.frame_id = stamp, name
            info.k = K.ravel().tolist()
            info.p = np.c_[K, np.zeros(3)].ravel().tolist()
            pub["depth/image"].publish(image((d.astype(np.float32) * 1000).clip(0, 65535).astype(np.uint16), "16UC1", stamp, name))
            pub["depth/camera_info"].publish(info)
            pub["color/image"].publish(image(rgb, "rgb8", stamp, name))
            pub["color/camera_info"].publish(info)
        left = 1 / a.hz - (time.time() - t0)
        late += left < 0
        took.append(time.time() - t0)
        time.sleep(max(0, left))
        if a.snapshots:
            time.sleep(1)
            write(f"{a.snapshots}/{len(took) - 1:03d}.ply")
    time.sleep(3)
    f = write(a.ply)
    print("REPLAY frames", len(files), "late", late, "publish ms", round(1e3 * float(np.median(took))), "saved", f.result() and f.result().success, flush=True)


if __name__ == "__main__":
    main()
