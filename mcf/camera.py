"""Camera models: Kannala-Brandt fisheye (ROS `equidistant`), pinhole, and upright pinhole views cut from a fisheye.

The fisheye model and view resampling follow rammp-perception's fisheye_depth/camera.py (PR #31).
Frames: `base_from_optical` is 4x4, optical axes x right, y down, z forward.
"""

import math
from dataclasses import dataclass, field

import numpy as np

# rotation from a ROS body frame (x fwd, y left, z up) to its optical frame: p_body = R @ p_opt
BODY_FROM_OPTICAL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


@dataclass
class Fisheye:
    name: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    k: np.ndarray  # k1..k4
    base_from_optical: np.ndarray  # 4x4

    def project(self, p):
        """(N,3) optical-frame points -> (N,2) pixels, (N,) angle off the axis."""
        p = np.asarray(p, float)
        r = np.hypot(p[:, 0], p[:, 1])
        th = np.arctan2(r, p[:, 2])
        t2 = th * th
        k = self.k
        td = th * (1 + k[0] * t2 + k[1] * t2**2 + k[2] * t2**3 + k[3] * t2**4)
        s = np.where(r > 1e-12, td / np.maximum(r, 1e-12), 1.0 / np.maximum(p[:, 2], 1e-12))
        return np.stack([self.fx * p[:, 0] * s + self.cx, self.fy * p[:, 1] * s + self.cy], 1), th

    def unproject(self, uv):
        """(N,2) pixels -> (N,3) unit rays in the optical frame."""
        uv = np.asarray(uv, float)
        mx, my = (uv[:, 0] - self.cx) / self.fx, (uv[:, 1] - self.cy) / self.fy
        td = np.hypot(mx, my)
        th = td.copy()
        k = self.k
        for _ in range(10):
            t2 = th * th
            f = th * (1 + k[0] * t2 + k[1] * t2**2 + k[2] * t2**3 + k[3] * t2**4) - td
            df = 1 + 3 * k[0] * t2 + 5 * k[1] * t2**2 + 7 * k[2] * t2**3 + 9 * k[3] * t2**4
            th = th - f / df
        s = np.where(td > 1e-12, np.sin(th) / np.maximum(td, 1e-12), 1.0)
        return np.stack([mx * s, my * s, np.cos(th)], 1)

    def scaled(self, width, height):
        sx, sy = width / self.width, height / self.height
        return Fisheye(self.name, width, height, self.fx * sx, self.fy * sy,
                       (self.cx + 0.5) * sx - 0.5, (self.cy + 0.5) * sy - 0.5, self.k, self.base_from_optical)


@dataclass
class Pinhole:
    name: str
    width: int
    height: int
    K: np.ndarray  # 3x3
    base_from_optical: np.ndarray = field(default_factory=lambda: np.eye(4))

    def project(self, p):
        """(N,3) optical-frame points -> (N,2) pixels, (N,) in-front-and-inside mask."""
        z = p[:, 2]
        uv = (p @ self.K.T)[:, :2] / np.maximum(z, 1e-9)[:, None]
        ok = (z > 1e-3) & (uv[:, 0] >= 0) & (uv[:, 0] <= self.width - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= self.height - 1)
        return uv, ok

    def rays(self, uv):
        """(N,2) pixels -> (N,3) rays with z = 1."""
        uv = np.asarray(uv, float)
        return np.stack([(uv[:, 0] - self.K[0, 2]) / self.K[0, 0], (uv[:, 1] - self.K[1, 2]) / self.K[1, 1],
                         np.ones(len(uv))], 1)

    def backproject(self, depth):
        """(H,W) z-depth (m, 0 = invalid) -> (N,3) optical points, (N,) flat pixel index."""
        v, u = np.nonzero(depth > 0)
        d = depth[v, u]
        return self.rays(np.stack([u, v], 1)) * d[:, None], v * self.width + u


@dataclass
class View(Pinhole):
    """Upright pinhole view sharing a fisheye's centre; map_x/map_y resample the fisheye into it."""
    camera: str = ""
    map_x: np.ndarray = field(default=None, repr=False)
    map_y: np.ndarray = field(default=None, repr=False)
    valid: np.ndarray = field(default=None, repr=False)

    def sample(self, img, interp=None):
        import cv2
        return cv2.remap(img, self.map_x, self.map_y, cv2.INTER_LINEAR if interp is None else interp, borderValue=0)


def upright_frame(forward, up=(0.0, 0.0, 1.0)):
    """3x3 base_from_view (optical axes) looking along `forward`, image down = -up."""
    z = np.asarray(forward, float) / np.linalg.norm(forward)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(z, (1.0, 0.0, 0.0))
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], 1)


def make_views(cam, yaws=(-55.0, 0.0, 55.0), pitch=0.0, hfov=100.0, size=(640, 480), max_theta=95.0):
    """Upright pinhole views around a fisheye's axis, turned `yaw` deg about base z, tilted `pitch` deg."""
    w, h = size
    f = (w / 2) / math.tan(math.radians(hfov) / 2)
    K = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1.0]])
    axis = cam.base_from_optical[:3, 2].copy()
    axis[2] = 0  # level the axis, then apply the chosen pitch
    axis /= np.linalg.norm(axis)
    out = []
    uu, vv = np.meshgrid(np.arange(w), np.arange(h))
    for i, yaw in enumerate(yaws):
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        fwd = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ axis
        fwd = fwd * math.cos(math.radians(pitch)) + np.array([0, 0, -math.sin(math.radians(pitch))])
        T = np.eye(4)
        T[:3, :3] = upright_frame(fwd)
        T[:3, 3] = cam.base_from_optical[:3, 3]
        v = View(f"{cam.name}/{i}", w, h, K, T, camera=cam.name)
        rays_view = v.rays(np.stack([uu.ravel(), vv.ravel()], 1))
        rays_cam = rays_view @ (cam.base_from_optical[:3, :3].T @ T[:3, :3]).T
        uv, th = cam.project(rays_cam)
        v.map_x = uv[:, 0].reshape(h, w).astype(np.float32)
        v.map_y = uv[:, 1].reshape(h, w).astype(np.float32)
        v.valid = ((th < math.radians(max_theta)) & (uv[:, 0] >= 0) & (uv[:, 0] <= cam.width - 1)
                   & (uv[:, 1] >= 0) & (uv[:, 1] <= cam.height - 1)).reshape(h, w)
        out.append(v)
    return out


def se3(R=np.eye(3), t=(0, 0, 0)):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def quat_to_R(q_xyzw):
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(q_xyzw).as_matrix()


def transform(T, p):
    return p @ T[:3, :3].T + T[:3, 3]
