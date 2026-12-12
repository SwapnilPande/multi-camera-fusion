"""Pinhole views cut from the fisheyes, fixed in each fisheye's own frame.

Views are laid out once from the nominal mounts (upright in base_link), then stored as optical_from_view,
so refining a fisheye's extrinsics moves its views rigidly without re-computing the resampling maps.
"""

from dataclasses import replace

import numpy as np

from .camera import Fisheye, Pinhole, View, make_views
from .dataset import FISHEYES

# yaw about base z (deg) x pitch down (deg): 3 across the fisheye axis, plus 2 looking down at the floor.
# 640x400 (the OAK colour size) so all images of a frame can go through a multi-view model together.
LAYOUT = [(-55, 5), (0, 5), (55, 5), (-35, 50), (35, 50)]


def rig_views(fisheyes, size=(640, 400), hfov=100.0, layout=LAYOUT):
    """{fisheye name: [View]} with view.optical_from_view set; base_from_optical follows the fisheye."""
    out = {}
    for name, cam in fisheyes.items():
        vs = []
        for i, (yaw, pitch) in enumerate(layout):
            v = make_views(cam, yaws=(yaw,), pitch=pitch, hfov=hfov, size=size)[0]
            v.name = f"{name}/{i}"
            v.optical_from_view = np.linalg.inv(cam.base_from_optical) @ v.base_from_optical
            vs.append(v)
        out[name] = vs
    return out


def clip_views(clip, **kw):
    """The one rig layout for a clip: nominal meta.json mounts, whatever frames file the clip was opened with.
    Place views with posed(view, frame.cams[n].base_from_optical) to use that file's (perturbed/refined) mounts."""
    return rig_views({n: clip.camera(n) for n in FISHEYES if n in clip.meta["cameras"]}, **kw)


def posed(view, base_from_fisheye):
    """The view placed by its fisheye's (possibly refined) pose."""
    v = replace(view)
    v.base_from_optical = base_from_fisheye @ view.optical_from_view
    v.optical_from_view = view.optical_from_view
    return v


def frame_inputs(frame, views, oaks=("scene_camera", "wrist_camera")):
    """Images + cameras for one frame: fisheye views then OAKs. Returns list of (camera, BGR, sensor_depth|None)."""
    items = []
    for name in FISHEYES:
        if name not in frame.cams or name not in views:
            continue
        img = frame.image(name)
        cam = frame.cams[name]
        if img.shape[:2] != (cam.height, cam.width):
            raise ValueError(f"{name}: image {img.shape[:2]} vs camera_info {(cam.height, cam.width)}")
        for v in views[name]:
            pv = posed(v, cam.base_from_optical)
            im = v.sample(img)
            im[~v.valid] = 0
            items.append((pv, im, None))
    for o in oaks:
        if o in frame.cams:
            items.append((frame.cams[o], frame.image(o), frame.depth(o)))
    return items


def depth_to_points(cam, depth, mask=None, stride=1):
    """Pinhole z-depth -> (N,3) base_link points."""
    d = depth[::stride, ::stride]
    keep = (d > 0) & np.isfinite(d)
    if mask is not None:
        keep &= mask[::stride, ::stride]
    v, u = np.nonzero(keep)
    rays = cam.rays(np.stack([u * stride, v * stride], 1))
    p = rays * d[v, u][:, None]
    return p @ cam.base_from_optical[:3, :3].T + cam.base_from_optical[:3, 3]


def is_fisheye(cam):
    return isinstance(cam, Fisheye)


__all__ = ["rig_views", "posed", "frame_inputs", "depth_to_points", "Pinhole", "View"]
