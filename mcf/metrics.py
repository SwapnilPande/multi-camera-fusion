"""Score a method's 3D output against a reference depth image (OAK sensor depth or sim ground truth).

A method's per-frame output is a point cloud in base_link. It is z-buffered into the reference camera
(pinhole: z-depth; fisheye: ray distance) and compared where both have depth.
"""

import numpy as np

from .camera import Fisheye, transform


def render_depth(points_base, cam, stride=1):
    """Z-buffer base_link points into `cam` -> (H,W) depth (0 = none). Pinhole: z; fisheye: ray range."""
    p = transform(np.linalg.inv(cam.base_from_optical), points_base)
    if isinstance(cam, Fisheye):
        uv, th = cam.project(p)
        ok = (th < np.radians(95)) & (np.linalg.norm(p, axis=1) > 0.05)
        d = np.linalg.norm(p, axis=1)
    else:
        uv, ok = cam.project(p)
        d = p[:, 2]
    u = np.round(uv[:, 0]).astype(int)
    v = np.round(uv[:, 1]).astype(int)
    ok &= (u >= 0) & (u < cam.width) & (v >= 0) & (v < cam.height)
    u, v, d = u[ok], v[ok], d[ok]
    out = np.full(cam.height * cam.width, np.inf, np.float32)
    np.minimum.at(out, v * cam.width + u, d.astype(np.float32))
    out[np.isinf(out)] = 0
    return out.reshape(cam.height, cam.width)


def depth_errors(pred, ref, max_depth=8.0):
    """Standard depth metrics on pixels where both are valid."""
    m = (pred > 0) & (ref > 0.1) & (ref < max_depth) & np.isfinite(pred) & np.isfinite(ref)
    n_ref = int(((ref > 0.1) & (ref < max_depth)).sum())
    if m.sum() < 50:
        return {"n": int(m.sum()), "coverage": float(m.sum() / max(n_ref, 1))}
    p, r = pred[m], ref[m]
    ratio = np.maximum(p / r, r / p)
    return {
        "n": int(m.sum()),
        "coverage": float(m.sum() / max(n_ref, 1)),
        "abs_rel": float(np.mean(np.abs(p - r) / r)),
        "mae_m": float(np.mean(np.abs(p - r))),
        "rmse_m": float(np.sqrt(np.mean((p - r) ** 2))),
        "d1": float(np.mean(ratio < 1.25)),
        "d05": float(np.mean(ratio < 1.05)),
    }


def score_points(points_base, cam, ref_depth, max_depth=8.0):
    """Render points into the reference camera and score. ref_depth must match the camera's model
    (z-depth for pinhole, ray range for fisheye)."""
    pred = render_depth(points_base, cam)
    if pred.shape != ref_depth.shape:
        raise ValueError(f"{cam.name}: render {pred.shape} vs reference {ref_depth.shape}")
    return depth_errors(pred, ref_depth, max_depth)


def mean_metrics(rows):
    keys = [k for k in ("abs_rel", "mae_m", "rmse_m", "d1", "d05", "coverage") if any(k in r for r in rows)]
    return {k: float(np.mean([r[k] for r in rows if k in r])) for k in keys} | {"frames": len(rows)}
