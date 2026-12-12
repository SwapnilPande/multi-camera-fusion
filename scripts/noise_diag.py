#!/usr/bin/env python3
"""Where a method's depth error comes from, vs sim GT: edges vs smooth surfaces, range, view row, fisheye,
and how much of it is high-frequency (speckle) vs low-frequency (shape / scale bias).

  python scripts/noise_diag.py CLIP METHOD [--every 4]

Per pixel e = log(pred / gt) (chair masked). Coverage = share of GT pixels with a prediction. Reports, per category: share of pixels, median |e|,
share of pixels with |e| > 10% ("outliers") and that category's share of all outliers.
hf / lf: |e - blur(e)| vs |blur(e)| on smooth GT pixels (Gaussian sigma 6 px).
The OAK sensor depth vs OAK GT is reported too (what the OAK points add).
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import view_gt  # noqa: E402
from mcf.dataset import FISHEYES, OAKS, Clip  # noqa: E402
from mcf.views import LAYOUT, clip_views  # noqa: E402


def edge_band(gt, px=3, jump=0.05):
    """GT pixels within px of a depth discontinuity (|log z| step > jump to a 4-neighbour)."""
    lz = np.log(np.maximum(gt, 1e-3))
    e = np.zeros(gt.shape, bool)
    e[:, 1:] |= np.abs(np.diff(lz, axis=1)) > jump
    e[1:, :] |= np.abs(np.diff(lz, axis=0)) > jump
    return cv2.dilate(e.astype(np.uint8), np.ones((2 * px + 1, 2 * px + 1), np.uint8)) > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("method")
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--upto", type=int, default=None, help="only frames < this (to match a partial run)")
    a = ap.parse_args()
    clip = Clip(a.clip)
    src = Path(a.clip) / "out" / a.method
    views = clip_views(clip)
    flat = [(n, k, v) for n in FISHEYES if n in views for k, v in enumerate(views[n])]
    md = Path(a.clip) / "chair_mask"
    chair = {p.stem: cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) > 0 for p in md.glob("*.png")} if md.is_dir() else {}
    cols = {k: [] for k in ("e", "edge", "z", "row", "cam", "hf", "lf")}
    oak = {o: [] for o in OAKS}
    n_gt = 0
    frames = [i for i in sorted(int(p.stem) for p in src.glob("[0-9]*.npz"))
              if all(clip[i].gt(n) is not None for n in views) and (a.upto is None or i < a.upto)][::a.every]
    for i in frames:
        f = clip[i]
        D = np.load(src / f"{i:06d}.npz")["views"].astype(np.float32)
        for (n, k, v), d in zip(flat, D):
            g = view_gt(v, f.gt(n))
            gok = v.valid & (g > 0.1) & (g < 8)
            if n in chair:
                gok &= ~(v.sample(chair[n].astype(np.uint8), cv2.INTER_NEAREST) > 0)
            ok = gok & (d > 0.05) & np.isfinite(d)
            n_gt += gok.sum()
            e = np.where(ok, np.log(np.maximum(d, 1e-3) / np.maximum(g, 1e-3)), 0).astype(np.float32)
            edge = edge_band(g)
            w = cv2.GaussianBlur(ok.astype(np.float32), (0, 0), 6)
            lf = cv2.GaussianBlur(e, (0, 0), 6) / np.maximum(w, 1e-3)
            for c, val in (("e", e), ("edge", edge), ("z", g), ("hf", np.abs(e - lf)), ("lf", np.abs(lf))):
                cols[c].append(val[ok])
            cols["row"].append(np.full(ok.sum(), "down" if LAYOUT[k][1] > 20 else "level"))
            cols["cam"].append(np.full(ok.sum(), n.replace("fisheye_", "")))
        for o in OAKS:
            if o in f.cams and f.gt(o) is not None and f.depth(o) is not None:
                s, g = f.depth(o), f.gt(o)
                m = (s > 0.1) & (g > 0.1) & (g < 8)
                if o in chair:
                    m &= ~chair[o]
                oak[o].append((np.log(s[m] / g[m]), g[m]))
    C = {c: np.concatenate(v) for c, v in cols.items()}
    ae = np.abs(C["e"])
    out = ae > np.log(1.10)
    print(f"{a.method}: {len(ae):,} px, median |e| {np.median(ae):.3f}, mean rel {np.mean(np.expm1(ae)):.4f}, "
          f"outliers(>10%) {out.mean():.1%}")
    print(f" coverage of GT pixels {len(ae) / n_gt:.1%}, within 10% of GT {(~out).sum() / n_gt:.1%}")

    def row(name, m):
        print(f"  {name:<16} px {m.mean():6.1%}  med {np.median(ae[m]):.3f}  out {out[m].mean():6.1%}  "
              f"share of outliers {out[m].sum() / max(out.sum(), 1):6.1%}")
    print(" by GT structure"); row("edge band", C["edge"]); row("smooth", ~C["edge"])
    print(" by GT depth")
    for lo, hi in ((0, 1), (1, 2), (2, 4), (4, 8)):
        row(f"{lo}-{hi} m", (C["z"] >= lo) & (C["z"] < hi))
    print(" by view row"); [row(r, C["row"] == r) for r in ("level", "down")]
    print(" by fisheye"); [row(c, C["cam"] == c) for c in np.unique(C["cam"])]
    s = ~C["edge"]
    print(f" smooth px: high-freq |e - blur| median {np.median(C['hf'][s]):.3f}, low-freq |blur| median "
          f"{np.median(C['lf'][s]):.3f}")
    for o, v in oak.items():
        if v:
            e = np.concatenate([x[0] for x in v]); g = np.concatenate([x[1] for x in v])
            bins = " ".join(f"{lo}-{hi}m {np.median(np.abs(e[(g >= lo) & (g < hi)])):.3f}" for lo, hi in ((0, 2), (2, 4), (4, 8))
                            if ((g >= lo) & (g < hi)).any())
            print(f" OAK {o} sensor vs GT: median |e| {np.median(np.abs(e)):.3f}, >10% {np.mean(np.abs(e) > np.log(1.1)):.1%}; {bins}")


if __name__ == "__main__":
    main()
