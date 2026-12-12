"""Per-frame OAK re-registration (the mounts wobble): ICP of the OAK's depth onto a reference cloud in base_link.

A cantilevered mount wobbles mostly by rotating, and the reference cloud (fisheye mono depth) pins rotation far
better than translation, so the default is a rotation-only correction about the camera centre.
"""

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def _down(P, voxel):
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)).voxel_down_sample(voxel)
    return pc


def register(source_base, target_base, pivot=None, rotation_only=True, max_corr=(0.3, 0.15, 0.08), voxel=0.03,
             max_rot_deg=8.0, max_trans=0.12, min_fitness=0.2):
    """Correction C (4x4, base frame) with C @ source ~ target: point-to-plane ICP with Tukey weights, coarse to
    fine. rotation_only: C rotates about `pivot` (the camera centre). Returns (C, fitness, rmse); C = I when the
    result is implausible or poorly supported."""
    src = np.asarray(_down(source_base, voxel).points)
    tpc = _down(target_base, voxel)
    tpc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=4 * voxel, max_nn=30))
    tgt, nrm = np.asarray(tpc.points), np.asarray(tpc.normals)
    tree = cKDTree(tgt)
    c = np.zeros(3) if pivot is None else np.asarray(pivot, float)
    R, t = np.eye(3), np.zeros(3)
    fit = rmse = 0.0
    for d in max_corr:
        for _ in range(15):
            S = (src - c) @ R.T + c + t
            dist, idx = tree.query(S, distance_upper_bound=d)
            ok = np.isfinite(dist)
            fit = ok.mean()
            if ok.sum() < 50:
                return np.eye(4), fit, np.inf
            q, n, s = tgt[idx[ok]], nrm[idx[ok]], S[ok]
            r = np.einsum("ij,ij->i", n, s - q)
            w = (1 - (r / d) ** 2).clip(0) ** 2  # Tukey
            rmse = float(np.sqrt(np.average(r**2, weights=w + 1e-12)))
            A = np.cross(s - c, n) if rotation_only else np.hstack([np.cross(s - c, n), n])
            x = np.linalg.solve(A.T @ (A * w[:, None]) + 1e-6 * np.eye(A.shape[1]), -A.T @ (w * r))
            dR = Rotation.from_rotvec(x[:3]).as_matrix()
            R = dR @ R
            t = dR @ t + (x[3:] if not rotation_only else 0)
            if np.linalg.norm(x) < 1e-6:
                break
    C = np.eye(4)
    C[:3, :3] = R
    C[:3, 3] = c - R @ c + t
    ang = np.degrees(np.linalg.norm(Rotation.from_matrix(R).as_rotvec()))
    if fit < min_fitness or ang > max_rot_deg or np.linalg.norm(t) > max_trans:
        return np.eye(4), fit, rmse
    return C, fit, rmse
