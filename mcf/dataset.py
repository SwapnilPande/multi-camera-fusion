"""A clip: time-synced frames from all cameras, in one on-disk format shared by bag and sim sources.

clip/
  meta.json      {"cameras": {name: {"model": "fisheye"|"pinhole", "width", "height",
                                     fisheye: "fx","fy","cx","cy","k" | pinhole: "K",
                                     "base_from_optical": 4x4 nominal}}}
  frames.jsonl   one line per frame: {"t", "odom_from_base": 4x4, "imu": {...} | null,
                                      "cams": {name: {"image": rel, "depth": rel|null, "gt_depth": rel|null,
                                                      "base_from_optical": 4x4 (this frame's TF)}}}
  images/<cam>/<i>.jpg, depth/<cam>/<i>.png (uint16 mm, z-depth), gt/<cam>/<i>.npy (float32 or float16 m, z-depth
  for pinhole / ray distance for fisheye)
"""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .camera import Fisheye, Pinhole

FISHEYES = ["fisheye_front_left", "fisheye_front_right", "fisheye_side_left",
            "fisheye_side_right", "fisheye_rear_left", "fisheye_rear_right"]
OAKS = ["scene_camera", "wrist_camera"]


def camera_from_meta(name, m, base_from_optical=None):
    T = np.array(base_from_optical if base_from_optical is not None else m["base_from_optical"])
    if m["model"] == "fisheye":
        return Fisheye(name, m["width"], m["height"], m["fx"], m["fy"], m["cx"], m["cy"], np.array(m["k"]), T)
    return Pinhole(name, m["width"], m["height"], np.array(m["K"]), T)


@dataclass
class Frame:
    i: int
    t: float
    odom_from_base: np.ndarray
    imu: dict | None
    cams: dict  # name -> camera with this frame's base_from_optical
    _root: Path
    _rec: dict

    def image(self, cam):
        return cv2.imread(str(self._root / self._rec["cams"][cam]["image"]), cv2.IMREAD_COLOR)

    def depth(self, cam):
        """Sensor depth (m, 0 = invalid) or None."""
        p = self._rec["cams"][cam].get("depth")
        return None if p is None else cv2.imread(str(self._root / p), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0

    def gt(self, cam):
        p = self._rec["cams"][cam].get("gt_depth")
        return None if p is None else np.load(self._root / p).astype(np.float32)


class Clip:
    def __init__(self, root, frames="frames.jsonl"):
        """frames: which record file to use (sim clips also have frames_wobble.jsonl: perturbed poses)."""
        self.root = Path(root)
        self.meta = json.loads((self.root / "meta.json").read_text())
        self.records = [json.loads(l) for l in (self.root / frames).read_text().splitlines() if l]

    def __len__(self):
        return len(self.records)

    def camera(self, name):
        return camera_from_meta(name, self.meta["cameras"][name])

    def __getitem__(self, i):
        r = self.records[i]
        cams = {n: camera_from_meta(n, self.meta["cameras"][n], c.get("base_from_optical"))
                for n, c in r["cams"].items()}
        return Frame(i, r["t"], np.array(r["odom_from_base"]), r.get("imu"), cams, self.root, r)


class ClipWriter:
    def __init__(self, root, cameras_meta, gt_dtype=np.float32):
        self.root = Path(root)
        self.gt_dtype = gt_dtype
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "meta.json").write_text(json.dumps({"cameras": cameras_meta}, indent=1))
        self.f = open(self.root / "frames.jsonl", "w")
        self.n = 0

    def add(self, t, odom_from_base, imu, cams, **extra):
        """cams: name -> {"image": BGR or jpeg bytes, "depth": uint16 mm | png bytes | None,
        "gt": float32 | None, "base_from_optical": 4x4}; extra: more record fields (e.g. gt_world_from_base)"""
        rec = {"t": t, "odom_from_base": np.asarray(odom_from_base).tolist(), "imu": imu, "cams": {}, **extra}
        for name, c in cams.items():
            e = {"base_from_optical": np.asarray(c["base_from_optical"]).tolist(), "depth": None, "gt_depth": None}
            e["image"] = self._put(f"images/{name}/{self.n:06d}.jpg", c["image"])
            if c.get("depth") is not None:
                e["depth"] = self._put(f"depth/{name}/{self.n:06d}.png", c["depth"])
            if c.get("gt") is not None:
                p = f"gt/{name}/{self.n:06d}.npy"
                (self.root / p).parent.mkdir(parents=True, exist_ok=True)
                np.save(self.root / p, c["gt"].astype(self.gt_dtype))
                e["gt_depth"] = p
            rec["cams"][name] = e
        self.f.write(json.dumps(rec) + "\n")
        self.n += 1

    def _put(self, rel, data):
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, (bytes, bytearray, memoryview)):
            p.write_bytes(bytes(data))
        else:
            cv2.imwrite(str(p), data)
        return rel

    def close(self):
        self.f.close()
