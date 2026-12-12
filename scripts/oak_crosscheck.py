"""Scene OAK depth rendered into the wrist OAK vs the wrist's own depth: how well the two agree through TF."""
import sys
import numpy as np
from mcf.camera import transform
from mcf.dataset import Clip
from mcf.metrics import score_points, mean_metrics

clip = Clip(sys.argv[1])
rows = []
for i in range(0, len(clip), max(1, len(clip) // 20)):
    f = clip[i]
    if "scene_camera" not in f.cams or "wrist_camera" not in f.cams:
        continue
    s, w = f.cams["scene_camera"], f.cams["wrist_camera"]
    ds, dw = f.depth("scene_camera"), f.depth("wrist_camera")
    if ds is None or dw is None:
        continue
    pts, _ = s.backproject(ds)
    r = score_points(transform(s.base_from_optical, pts), w, dw, max_depth=3.0)
    rows.append(r)
    print(i, {k: round(v, 3) for k, v in r.items()})
print("mean", mean_metrics(rows))
