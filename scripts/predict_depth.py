"""Uniform depth prediction CLI; run with the model's env python (envs/<x>/bin/python).

  predict_depth.py --model M --views in.npz --out out.npz [--single] [--fisheye]

in.npz:  images (N,H,W,3) uint8 BGR (all the same size), K (N,3,3) pinhole intrinsics;
         optional world_from_cam (N,4,4) OpenCV optical, metres (or cam_from_world), pose_known (N,) bool
         (default all True; False = no pose input for that view), sensor_depth (N,H,W) float32 m (0 = none).
         --fisheye (unik3d only): images are full fisheye frames, fisheye (N,8) = fx,fy,cx,cy,k1..k4 (KB).
out.npz: depth (N,H,W) float32 metric z-depth m ("range" = ray distance in --fisheye mode),
         conf (N,H,W) float32 (higher = more confident), time (N,) s per image, vram_gb peak,
         world_from_cam_pred (N,4,4) when poses were given (multi-view models, input world frame).
Multi-view models (da3-nested, mapanything) see all views jointly unless --single.
da3-nested needs all poses or none: with any pose_known False it runs without pose conditioning.
"""
import argparse
import math
import time

import cv2
import numpy as np
import torch

DEV = "cuda"


def resize(a, W, H):
    return cv2.resize(a.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)


def anchor(world_from_cam, c2w_pred, ref):
    """Move predicted cam->world poses into the input world frame by matching view `ref`."""
    return world_from_cam[ref] @ np.linalg.inv(c2w_pred[ref]) @ c2w_pred


# ---------------------------------------------------------------- DA3
def load_da3(name):
    from depth_anything_3.api import DepthAnything3
    repo = {"da3-metric": "depth-anything/DA3METRIC-LARGE",
            "da3-nested": "depth-anything/DA3NESTED-GIANT-LARGE-1.1"}[name]
    return DepthAnything3.from_pretrained(repo).to(DEV).eval()


def da3_metric(model, rgb, K):
    p = model.inference([rgb])
    h, w = p.depth.shape[1:]
    H, W = rgb.shape[:2]
    f = (K[0, 0] * w / W + K[1, 1] * h / H) / 2  # focal at processing resolution
    conf = p.conf[0] if p.conf is not None else np.ones((h, w))
    return [(resize(p.depth[0] * f / 300.0, W, H), resize(conf, W, H))]  # README: metric = focal * out / 300


def da3_nested(model, rgbs, K, world_from_cam):
    """Conditioned on the known K (and poses if given); the metric branch's focal scaling uses the known K
    instead of the predicted one. (DA3's own pose-scale alignment is Umeyama, degenerate for < 3 views.)"""
    H, W = rgbs[0].shape[:2]
    ex = None
    if world_from_cam is not None:
        ex = np.linalg.inv(world_from_cam)
    elif len(rgbs) == 1:
        ex = np.eye(4)[None]  # single view: identity pose so the camera encoder still sees K
    imgs_cpu, ex, ixt = model._preprocess_inputs(rgbs, ex, K, 504, "upper_bound_resize")
    imgs, ex_t, in_t = model._prepare_model_inputs(imgs_cpu, ex, ixt)
    net = model.model

    def metric_scaling(out, met):
        out.intrinsics = in_t
        return type(net)._apply_metric_scaling(net, out, met)
    net._apply_metric_scaling = metric_scaling
    p = model._convert_to_prediction(model.forward(imgs, model._normalize_extrinsics(ex_t), in_t, []))
    res = [(resize(d, W, H), resize(c, W, H)) for d, c in zip(p.depth, p.conf)]
    if world_from_cam is None:
        return res, None
    w2c = np.tile(np.eye(4), (len(rgbs), 1, 1))
    w2c[:, :3] = p.extrinsics[:, :3]
    return res, anchor(world_from_cam, np.linalg.inv(w2c), 0)


# ---------------------------------------------------------------- UniK3D
def load_unik3d():
    from unik3d.models import UniK3D
    m = UniK3D.from_pretrained("lpiccinelli/unik3d-vitl").to(DEV).eval()
    m.resolution_level = 9  # highest-resolution setting
    m.interpolation_mode = "bilinear"
    return m


def unik3d(model, rgb, K=None, rays=None):
    from unik3d.utils.camera import Pinhole
    cam = None if K is None else Pinhole(K=torch.tensor(K, dtype=torch.float32)[None])
    if rays is not None:
        rays = torch.from_numpy(rays).float()
    out = model.infer(torch.from_numpy(rgb).permute(2, 0, 1), camera=cam, rays=rays)
    conf = torch.exp(-out["confidence"][0, 0])  # unik3d predicts |log-depth error|; map to (0,1]
    key = "depth" if rays is None else "distance"
    return [(out[key][0, 0].cpu().numpy(), conf.cpu().numpy())]


def kb_rays(fe, W, H):
    """(3,H,W) unit rays of a Kannala-Brandt camera, valid beyond 90 deg (UniK3D's Fisheye624.unproject
    returns (tan(th) * dir, 1), which flips rays with th > 90 deg into the front hemisphere)."""
    from mcf.camera import Fisheye
    cam = Fisheye("", W, H, *fe[:4], np.asarray(fe[4:8]), np.eye(4))
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    return cam.unproject(np.stack([u.ravel(), v.ravel()], 1)).T.reshape(3, H, W)


# ---------------------------------------------------------------- MoGe
def load_moge():
    from moge.model.v3 import MoGeModel
    return MoGeModel.from_pretrained("microsoft/moge-3-vitl").to(DEV).eval()


def moge(model, rgb, K):
    # MoGe assumes a centred principal point: pad the image so (cx, cy) lands at the centre, pass fov_x
    H, W = rgb.shape[:2]
    dx = round((W - 1) - 2 * K[0, 2])
    dy = round((H - 1) - 2 * K[1, 2])
    l, r, t, b = max(dx, 0), max(-dx, 0), max(dy, 0), max(-dy, 0)
    img = cv2.copyMakeBorder(rgb, t, b, l, r, cv2.BORDER_CONSTANT, value=0)
    fov_x = math.degrees(2 * math.atan(img.shape[1] / (2 * K[0, 0])))
    x = torch.from_numpy(img).permute(2, 0, 1).float().div(255).to(DEV)
    out = model.infer(x, fov_x=fov_x, apply_mask=False)
    d, m = out["depth"].cpu().numpy(), out["mask"].float().cpu().numpy()
    return [(d[t:t + H, l:l + W], m[t:t + H, l:l + W])]


# ---------------------------------------------------------------- MapAnything
def load_mapanything():
    from mapanything.models import MapAnything
    return MapAnything.from_pretrained("facebook/map-anything").to(DEV).eval()


def mapanything(model, rgbs, K, world_from_cam, known, sensor, long=518, minibatch=4):
    from uniception.models.encoders.image_normalizations import IMAGE_NORMALIZATION_DICT
    norm = IMAGE_NORMALIZATION_DICT["dinov2"]
    N, H, W = len(rgbs), *rgbs[0].shape[:2]
    # resize (no crop) to long side `long` (a multiple of 14), short side a multiple of 14
    w, h = (long, round(long * H / W / 14) * 14) if W >= H else (round(long * W / H / 14) * 14, long)
    # view 0 is the pose reference for MapAnything: put a view with a known pose first
    ref = int(np.argmax(known)) if world_from_cam is not None and known.any() else 0
    order = [ref] + [i for i in range(N) if i != ref]
    views = []
    for i in order:
        x = torch.from_numpy(cv2.resize(rgbs[i], (w, h), interpolation=cv2.INTER_AREA)).permute(2, 0, 1).float() / 255
        x = (x - torch.tensor(norm.mean)[:, None, None]) / torch.tensor(norm.std)[:, None, None]
        Ki = K[i].copy()
        Ki[0, 0], Ki[1, 1] = K[i][0, 0] * w / W, K[i][1, 1] * h / H
        Ki[:2, 2] = (K[i][:2, 2] + 0.5) * [w / W, h / H] - 0.5
        v = {"img": x[None], "data_norm_type": ["dinov2"], "intrinsics": torch.tensor(Ki, dtype=torch.float32)[None]}
        if world_from_cam is not None and known[i]:
            v["camera_poses"] = torch.tensor(world_from_cam[i], dtype=torch.float32)[None]
        if sensor is not None and (sensor[i] > 0).any():
            v["depth_z"] = torch.from_numpy(cv2.resize(sensor[i], (w, h), interpolation=cv2.INTER_NEAREST))[None]
        if "camera_poses" in v or "depth_z" in v:
            v["is_metric_scale"] = torch.tensor([True])
        views.append(v)
    preds = model.infer(views, memory_efficient_inference=True, minibatch_size=minibatch, apply_mask=False, mask_edges=False)
    res, c2w = [None] * N, np.zeros((N, 4, 4))
    for i, p in zip(order, preds):
        res[i] = (resize(p["depth_z"][0, ..., 0].float().cpu().numpy(), W, H), resize(p["conf"][0].float().cpu().numpy(), W, H))
        c2w[i] = p["camera_poses"][0].float().cpu().numpy()
    if world_from_cam is None or not known.any():
        return res, None
    return res, anchor(world_from_cam, c2w, ref)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["da3-metric", "da3-nested", "unik3d", "moge", "mapanything"])
    ap.add_argument("--views", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--single", action="store_true", help="run each view on its own (multi-view models)")
    ap.add_argument("--fisheye", action="store_true", help="unik3d only: full KB fisheye frames -> range")
    a = ap.parse_args()
    z = np.load(a.views)
    rgbs = [cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in z["images"]]
    N, H, W = len(rgbs), *rgbs[0].shape[:2]
    assert not a.fisheye or a.model == "unik3d", "--fisheye is only supported by unik3d"
    K = None if a.fisheye else z["K"].astype(np.float64)
    wfc = z["world_from_cam"].astype(np.float64) if "world_from_cam" in z else None
    if wfc is None and "cam_from_world" in z:
        wfc = np.linalg.inv(z["cam_from_world"].astype(np.float64))
    known = z["pose_known"].astype(bool) if "pose_known" in z else np.ones(N, bool)
    sensor = z["sensor_depth"].astype(np.float32) if "sensor_depth" in z else None

    model = {"da3-metric": lambda: load_da3(a.model), "da3-nested": lambda: load_da3(a.model),
             "unik3d": load_unik3d, "moge": load_moge, "mapanything": load_mapanything}[a.model]()
    torch.cuda.reset_peak_memory_stats()

    def run(g):  # array of view indices -> ([(depth, conf)], world_from_cam_pred | None)
        i = g[0]
        if a.model == "da3-metric":
            return da3_metric(model, rgbs[i], K[i]), None
        if a.model == "unik3d":
            return (unik3d(model, rgbs[i], rays=kb_rays(z["fisheye"][i], W, H)) if a.fisheye
                    else unik3d(model, rgbs[i], K=K[i])), None
        if a.model == "moge":
            return moge(model, rgbs[i], K[i]), None
        poses = wfc[g] if wfc is not None and len(g) > 1 else None
        if a.model == "da3-nested":
            return da3_nested(model, [rgbs[j] for j in g], K[g], poses if poses is not None and known[g].all() else None)
        return mapanything(model, [rgbs[j] for j in g], K[g], poses, known[g], None if sensor is None else sensor[g])

    joint = a.model in ("da3-nested", "mapanything") and not a.single
    groups = [np.arange(N)] if joint else [np.array([i]) for i in range(N)]
    depth, conf, times = np.zeros((N, H, W), np.float32), np.ones((N, H, W), np.float32), np.zeros(N)
    pred_poses = None
    with torch.inference_mode():
        for g in groups:
            torch.cuda.synchronize()
            t0 = time.time()
            res, poses = run(g)
            torch.cuda.synchronize()
            times[g] = (time.time() - t0) / len(g)
            for i, (d, c) in zip(g, res):
                depth[i] = np.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)
                conf[i] = np.nan_to_num(c)
            if poses is not None:
                pred_poses = poses
    vram = torch.cuda.max_memory_allocated() / 2**30
    out = {"range" if a.fisheye else "depth": depth, "conf": conf, "time": times, "vram_gb": vram}
    if pred_poses is not None:
        out["world_from_cam_pred"] = pred_poses.astype(np.float32)
    np.savez(a.out, **out)
    print(f"{a.model}: {N} views, {np.median(times):.3f} s/img (median), peak VRAM {vram:.1f} GB")


if __name__ == "__main__":
    main()
