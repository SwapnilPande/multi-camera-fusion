"""Per-pixel cues that a fused view depth is wrong, computed without GT, for dropping flying / floating points.

  jump        max |log z - log z_nb| over the 3x3 neighbourhood (depth steps)
  grazing     |cos| between the surface normal (from the depth map) and the viewing ray; mono depth smears object
              edges into ramps almost parallel to the ray, which show up as streaks in the point cloud
  free space  other views that see *through* the point (it lies in front of what they see, by > tau) vs views
              that agree with it (within tau); points another view looks through are floaters
"""

import cv2
import numpy as np


def jump(z):
    lz = np.log(np.maximum(z, 1e-3)).astype(np.float32)
    k = np.ones((3, 3), np.uint8)
    return np.maximum(cv2.dilate(lz, k) - lz, lz - cv2.erode(lz, k))


def grazing(z, cam):
    """|cos(angle between surface normal and viewing ray)| per pixel; ~0 = surface seen edge-on."""
    h, w = z.shape
    yy, xx = np.mgrid[0:h, 0:w]
    R = cam.rays(np.stack([xx.ravel(), yy.ravel()], 1)).reshape(h, w, 3)
    P = R * z[..., None]
    du = np.zeros_like(P)
    dv = np.zeros_like(P)
    du[:, 1:-1] = P[:, 2:] - P[:, :-2]
    dv[1:-1] = P[2:] - P[:-2]
    n = np.cross(du, dv)
    nn = np.linalg.norm(n, axis=-1)
    c = np.abs((n * R).sum(-1)) / np.maximum(nn * np.linalg.norm(R, axis=-1), 1e-12)
    c[nn == 0] = 1.0
    return c.astype(np.float32)


def free_space(depths, cams, valids, tau=0.08, pairs=None):
    """For each view: (support, violate) counts per pixel over the other views.

    depths, cams, valids: per view z-depth, posed pinhole (base_from_optical), bool mask.
    pairs: optional {i: [j, ...]} views to test i against (default: all others)."""
    big = 1e6
    mins = []  # 3x3 min of each view's depth: a point is only "seen through" if in front of the nearest neighbour
    for d, ok in zip(depths, valids):
        dd = np.where(ok & (d > 0.05), d, big).astype(np.float32)
        mins.append(cv2.erode(dd, np.ones((3, 3), np.uint8)))
    out = []
    for i, (d, cam, ok) in enumerate(zip(depths, cams, valids)):
        h, w = d.shape
        v, u = np.nonzero(ok & (d > 0.05))
        P = cam.rays(np.stack([u, v], 1)) * d[v, u][:, None]
        T = cam.base_from_optical
        P = P @ T[:3, :3].T + T[:3, 3]
        sup = np.zeros(len(u), np.int16)
        vio = np.zeros(len(u), np.int16)
        for j in (pairs[i] if pairs is not None else range(len(depths))):
            if j == i:
                continue
            cj = cams[j]
            Tj = np.linalg.inv(cj.base_from_optical)
            q = P @ Tj[:3, :3].T + Tj[:3, 3]
            uv, inside = cj.project(q)
            if not inside.any():
                continue
            idx = np.nonzero(inside)[0]
            uj = np.round(uv[idx, 0]).astype(int)
            vj = np.round(uv[idx, 1]).astype(int)
            dj = depths[j][vj, uj]
            okj = valids[j][vj, uj] & (dj > 0.05)
            r = np.log(q[idx, 2] / np.maximum(dj, 1e-3))
            sup[idx[okj & (np.abs(r) < tau)]] += 1
            vio[idx[q[idx, 2] < mins[j][vj, uj] * np.exp(-tau)]] += 1
        S = np.zeros((h, w), np.int16)
        V = np.zeros((h, w), np.int16)
        S[v, u], V[v, u] = sup, vio
        out.append((S, V))
    return out
