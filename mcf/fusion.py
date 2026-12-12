"""Temporal fusion: per-frame pinhole depth images -> TSDF in the odom frame -> points / renders.

All three approaches end here: they differ in how the per-view depths and poses are produced.
"""

import numpy as np
import open3d as o3d

from .camera import transform


class TSDF:
    def __init__(self, voxel=0.03, trunc=0.12, max_depth=6.0):
        self.vol = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=voxel, sdf_trunc=trunc, color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
        self.max_depth = max_depth

    def integrate(self, cam, bgr, depth, world_from_base, weight=1):
        """cam: Pinhole with base_from_optical; depth: z (m), 0 = skip. `weight` = repeat count."""
        intr = o3d.camera.PinholeCameraIntrinsic(cam.width, cam.height, cam.K[0, 0], cam.K[1, 1],
                                                 cam.K[0, 2], cam.K[1, 2])
        d = np.where(np.isfinite(depth), depth, 0).astype(np.float32)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.ascontiguousarray(bgr[..., ::-1])), o3d.geometry.Image(d),
            depth_scale=1.0, depth_trunc=self.max_depth, convert_rgb_to_intensity=False)
        extr = np.linalg.inv(world_from_base @ cam.base_from_optical)
        for _ in range(weight):
            self.vol.integrate(rgbd, intr, extr)

    def points(self):
        pc = self.vol.extract_point_cloud()
        return np.asarray(pc.points), np.asarray(pc.colors)


def points_in_base(points_world, world_from_base, radius=8.0):
    p = transform(np.linalg.inv(world_from_base), points_world)
    return p[np.linalg.norm(p[:, :2], axis=1) < radius]


def fuse_frames(frames_views, world_from_base, window=None, voxel=0.03, oak_weight=3):
    """frames_views: list over frames of [(cam, bgr, depth, is_oak)]; world_from_base: list of 4x4.
    Returns a TSDF over all frames (or the last `window`)."""
    tsdf = TSDF(voxel=voxel)
    lo = 0 if window is None else max(0, len(frames_views) - window)
    for items, T in zip(frames_views[lo:], world_from_base[lo:]):
        for cam, bgr, depth, is_oak in items:
            tsdf.integrate(cam, bgr, depth, T, weight=oak_weight if is_oak else 1)
    return tsdf
