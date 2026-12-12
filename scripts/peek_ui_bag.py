#!/usr/bin/env python3
"""Contact sheet of one frame of an exported UI bag: each fusion view's colour above its depth (turbo, 0-6 m).
  python scripts/peek_ui_bag.py BAG OUT.png [--index N]"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore

ap = argparse.ArgumentParser()
ap.add_argument("bag")
ap.add_argument("out")
ap.add_argument("--index", type=int, default=3)
a = ap.parse_args()
got, n = {}, {}
with AnyReader([Path(a.bag)], default_typestore=get_typestore(Stores.ROS2_HUMBLE)) as r:
    cs = [c for c in r.connections if c.topic.startswith("/fusion/") and not c.topic.endswith("camera_info")]
    for c, _, raw in r.messages(connections=cs):
        n[c.topic] = n.get(c.topic, -1) + 1
        if n[c.topic] != a.index:
            continue
        m = r.deserialize(raw, c.msgtype)
        if c.topic.endswith("compressed"):
            got[c.topic] = cv2.imdecode(np.frombuffer(bytes(m.data), np.uint8), cv2.IMREAD_COLOR)
        else:
            d = np.frombuffer(bytes(m.data), np.uint16).reshape(m.height, m.width) / 1000.0
            vis = cv2.applyColorMap((np.clip(d / 6, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
            vis[d == 0] = 0
            got[c.topic] = vis
stems = sorted({t.rsplit("/", 2)[0] for t in got})
cols = []
for s in stems:
    c, d = got[s + "/view/compressed"], got[s + "/depth/image"]
    c, d = cv2.resize(c, (320, 200)), cv2.resize(d, (320, 200))
    cv2.putText(c, s.split("/")[-1], (4, 14), 0, 0.4, (255, 255, 255), 1)
    cols.append(np.vstack([c, d]))
rows = [np.hstack(cols[i:i + 3]) for i in range(0, len(cols), 3)]
cv2.imwrite(a.out, np.vstack(rows))
