"""A minimal TF buffer: static + time-stamped edges, lookups through the tree with per-edge interpolation."""

import bisect
from collections import defaultdict

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .camera import quat_to_R, se3


def msg_to_T(tr):
    t, q = tr.translation, tr.rotation
    return se3(quat_to_R([q.x, q.y, q.z, q.w]), [t.x, t.y, t.z])


class TFBuffer:
    def __init__(self):
        self.static = {}  # child -> (parent, T)
        self.dyn = defaultdict(lambda: ([], []))  # child -> (stamps, Ts); parent in dyn_parent
        self.dyn_parent = {}

    def add(self, parent, child, T, stamp=None):
        if stamp is None:
            self.static[child] = (parent, T)
            return
        self.dyn_parent[child] = parent
        ts, Ts = self.dyn[child]
        if ts and stamp < ts[-1]:
            i = bisect.bisect(ts, stamp)
            ts.insert(i, stamp)
            Ts.insert(i, T)
        else:
            ts.append(stamp)
            Ts.append(T)

    def _edge(self, child, t):
        if child in self.static:
            return self.static[child]
        if child not in self.dyn_parent:
            return None
        ts, Ts = self.dyn[child]
        i = bisect.bisect(ts, t)
        if i == 0:
            T = Ts[0]
        elif i == len(ts):
            T = Ts[-1]
        else:
            a = (t - ts[i - 1]) / max(ts[i] - ts[i - 1], 1e-9)
            r = Slerp([0, 1], Rotation.from_matrix([Ts[i - 1][:3, :3], Ts[i][:3, :3]]))([a]).as_matrix()[0]
            T = se3(r, (1 - a) * Ts[i - 1][:3, 3] + a * Ts[i][:3, 3])
        return self.dyn_parent[child], T

    def _to_root(self, frame, t):
        """root, root_from_frame."""
        T = np.eye(4)
        seen = 0
        while True:
            e = self._edge(frame, t)
            if e is None or seen > 64:
                return frame, T
            frame, T = e[0], e[1] @ T
            seen += 1

    def lookup(self, target, source, t):
        """target_from_source at time t."""
        ra, Ta = self._to_root(target, t)
        rb, Tb = self._to_root(source, t)
        if ra != rb:
            raise KeyError(f"no TF path {target} <- {source} (roots {ra}, {rb})")
        return np.linalg.inv(Ta) @ Tb

    def stale(self, child, t):
        """Seconds to the nearest sample of a dynamic edge (0 for static)."""
        if child in self.static or child not in self.dyn:
            return 0.0
        ts = self.dyn[child][0]
        i = bisect.bisect(ts, t)
        return min(abs(t - ts[j]) for j in (i - 1, i) if 0 <= j < len(ts))
