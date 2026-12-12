#!/usr/bin/env python3
"""Write a method's fused depth as RammpUI depth views into a bag that `ramms-bag play` replays.

  python scripts/export_ui_bag.py CLIP METHOD OUT_BAG [--bag ORIG_BAG] [--hfov 130]

Per fisheye, one wide upright pinhole view at the fisheye's centre (the UI projects pinhole only), composed
exactly from the method's per-view depths (same centre -> resample by ray). Topics, per ramms-tools'
find_depth_views: /fusion/<fisheye>/depth/image (16UC1 mm), /fusion/<fisheye>/depth/camera_info,
/fusion/<fisheye>/view/compressed, with frames fusion_<fisheye> on /tf_static. With --bag, every topic of the
original bag inside the clip's time window is copied too, so the output replays on its own.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcf.camera import Pinhole, se3, upright_frame  # noqa: E402
from mcf.dataset import FISHEYES, Clip  # noqa: E402
from mcf.views import posed, rig_views  # noqa: E402


def export_cam(fisheye, hfov, size, pitch=15.0):
    w, h = size
    f = (w / 2) / np.tan(np.radians(hfov) / 2)
    K = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1.0]])
    axis = fisheye.base_from_optical[:3, 2].copy()
    axis[2] = 0
    axis /= np.linalg.norm(axis)
    fwd = axis * np.cos(np.radians(pitch)) - np.array([0, 0, np.sin(np.radians(pitch))])
    return Pinhole(f"fusion_{fisheye.name}", w, h, K, se3(upright_frame(fwd), fisheye.base_from_optical[:3, 3]))


def compose(E, views, depths, fisheye, img):
    """Depth (z, m) and colour in export camera E from same-centre views' z-depths and the fisheye image."""
    h, w = E.height, E.width
    yy, xx = np.mgrid[0:h, 0:w]
    rays_E = E.rays(np.stack([xx.ravel(), yy.ravel()], 1))
    dirs = rays_E / np.linalg.norm(rays_E, axis=1, keepdims=True)
    d_base = dirs @ E.base_from_optical[:3, :3].T
    rng = np.zeros(len(dirs))
    best = np.full(len(dirs), -np.inf)
    for v, z in zip(views, depths):
        dv = d_base @ v.base_from_optical[:3, :3]  # into the view's optical frame
        uv, ok = v.project(dv)
        ok &= dv[:, 2] > 0
        u = np.clip(np.round(uv[:, 0]).astype(int), 0, v.width - 1)
        vv = np.clip(np.round(uv[:, 1]).astype(int), 0, v.height - 1)
        zz = z[vv, u]
        ok &= (zz > 0) & v.valid[vv, u]
        # prefer the view whose axis is closest to the ray (least stretched)
        score = np.where(ok, dv[:, 2] / np.linalg.norm(dv, axis=1), -np.inf)
        take = score > best
        rng[take] = zz[take] / dv[take, 2]  # z / cos(angle) = range, since |dv| = 1
        best[take] = score[take]
    z_E = (rng * dirs[:, 2]).reshape(h, w)
    # colour: E pixel -> fisheye pixel
    p_fe = d_base @ fisheye.base_from_optical[:3, :3]
    fuv, th = fisheye.project(p_fe)
    color = cv2.remap(img, fuv[:, 0].reshape(h, w).astype(np.float32), fuv[:, 1].reshape(h, w).astype(np.float32),
                      cv2.INTER_LINEAR, borderValue=0)
    return z_E.astype(np.float32), color


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("method")
    ap.add_argument("out_bag")
    ap.add_argument("--bag", help="original bag: copy its topics inside the clip's window")
    ap.add_argument("--hfov", type=float, default=130.0)
    ap.add_argument("--size", default="640x400")
    ap.add_argument("--max-depth", type=float, default=8.0)
    a = ap.parse_args()
    from rosbags.rosbag2 import StoragePlugin, Writer
    from rosbags.typesys import Stores, get_typestore
    ts = get_typestore(Stores.ROS2_HUMBLE)
    T = ts.types
    Header, Time = T["std_msgs/msg/Header"], T["builtin_interfaces/msg/Time"]
    Image, Info, CImg = T["sensor_msgs/msg/Image"], T["sensor_msgs/msg/CameraInfo"], T["sensor_msgs/msg/CompressedImage"]
    ROI = T["sensor_msgs/msg/RegionOfInterest"]
    TFm, TS, Tr = T["tf2_msgs/msg/TFMessage"], T["geometry_msgs/msg/TransformStamped"], T["geometry_msgs/msg/Transform"]
    V3, Q = T["geometry_msgs/msg/Vector3"], T["geometry_msgs/msg/Quaternion"]
    from scipy.spatial.transform import Rotation

    clip = Clip(a.clip)
    src = Path(a.clip) / "out" / a.method
    frames = sorted(int(p.stem) for p in src.glob("[0-9]*.npz"))
    f0 = clip[frames[0]]
    views = rig_views({n: f0.cams[n] for n in FISHEYES if n in f0.cams})
    flat = [(n, v) for n in FISHEYES if n in views for v in views[n]]
    w, h = map(int, a.size.split("x"))

    def stamp(t):
        ns = int(round(t * 1e9))
        return Time(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000), ns

    out = Path(a.out_bag)
    with Writer(out, version=8, storage_plugin=StoragePlugin.MCAP) as wr:
        conns = {}

        def conn(topic, typ):
            if topic not in conns:
                conns[topic] = wr.add_connection(topic, typ, typestore=ts)
            return conns[topic]

        t_lo, t_hi = clip.records[frames[0]]["t"], clip.records[frames[-1]]["t"]
        if a.bag:  # copy the original window (and all of /tf_static)
            from rosbags.highlevel import AnyReader
            with AnyReader([Path(a.bag)], default_typestore=ts) as r:
                keep = [c for c in r.connections if c.msgtype in ts.types]
                for c, t_ns, raw in r.messages(connections=keep):
                    if c.topic == "/tf_static" or t_lo - 1 <= t_ns * 1e-9 <= t_hi + 1:
                        x = conn(c.topic, c.msgtype)
                        wr.write(x, max(t_ns, int((t_lo - 1) * 1e9)) if c.topic == "/tf_static" else t_ns,
                                 ts.serialize_cdr(r.deserialize(raw, c.msgtype), c.msgtype))
        stamps_written = False
        for i in frames:
            f = clip[i]
            st, ns = stamp(f.t)
            r = np.load(src / f"{i:06d}.npz")
            D = r["views"].astype(np.float32)
            Ts = r["view_T"]
            tfs = []
            for n in FISHEYES:
                if n not in views or n not in f.cams:
                    continue
                fe = f.cams[n]
                idx = [k for k, (m, _) in enumerate(flat) if m == n]
                vs = []
                for k in idx:
                    pv = posed(flat[k][1], fe.base_from_optical)
                    pv.base_from_optical = Ts[k]
                    vs.append(pv)
                # the export camera rides on the (possibly refined) fisheye pose implied by its views
                fe_T = Ts[idx[0]] @ np.linalg.inv(flat[idx[0]][1].optical_from_view)
                fe_pose = type(fe)(fe.name, fe.width, fe.height, fe.fx, fe.fy, fe.cx, fe.cy, fe.k, fe_T)
                E = export_cam(fe_pose, a.hfov, (w, h))
                z, color = compose(E, vs, [D[k] for k in idx], fe_pose, f.image(n))
                z[(z > a.max_depth) | ~np.isfinite(z)] = 0
                mm = (z * 1000).round().clip(0, 65535).astype(np.uint16)
                frame_id = E.name
                hdr = Header(stamp=st, frame_id=frame_id)
                stem = f"/fusion/{n}"
                wr.write(conn(f"{stem}/view/compressed", CImg.__msgtype__), ns, ts.serialize_cdr(
                    CImg(header=hdr, format="jpeg", data=np.frombuffer(cv2.imencode(".jpg", color)[1], np.uint8)),
                    CImg.__msgtype__))
                wr.write(conn(f"{stem}/depth/camera_info", Info.__msgtype__), ns, ts.serialize_cdr(Info(
                    header=hdr, height=h, width=w, distortion_model="plumb_bob", d=np.zeros(5),
                    k=E.K.ravel(), r=np.eye(3).ravel(), p=np.c_[E.K, np.zeros(3)].ravel(), binning_x=0, binning_y=0,
                    roi=ROI(x_offset=0, y_offset=0, height=0, width=0, do_rectify=False)), Info.__msgtype__))
                wr.write(conn(f"{stem}/depth/image", Image.__msgtype__), ns, ts.serialize_cdr(Image(
                    header=hdr, height=h, width=w, encoding="16UC1", is_bigendian=0, step=w * 2,
                    data=np.frombuffer(mm.tobytes(), np.uint8)), Image.__msgtype__))
                q = Rotation.from_matrix(E.base_from_optical[:3, :3]).as_quat()
                p = E.base_from_optical[:3, 3]
                tfs.append(TS(header=Header(stamp=st, frame_id="base_link"), child_frame_id=frame_id,
                              transform=Tr(translation=V3(x=p[0], y=p[1], z=p[2]), rotation=Q(x=q[0], y=q[1], z=q[2], w=q[3]))))
            if not stamps_written:  # fisheye mounts are fixed over the clip: one static message
                wr.write(conn("/tf_static", TFm.__msgtype__), ns, ts.serialize_cdr(TFm(transforms=tfs), TFm.__msgtype__))
                stamps_written = True
    print(f"wrote {out} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
