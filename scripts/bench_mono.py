"""Single-image benchmark of the depth models vs OAK sensor depth on a real clip.

  envs/da3/bin/python scripts/bench_mono.py /mnt/data/mcf/clips/n19 [--out out/bench_mono.md]

Every 5th frame, both OAKs, each model single-view without sensor depth; scored (max 5 m) raw, after
median scale and after least-squares scale+shift. mapanything+5%: sensor depth on a random 5% of pixels
is fed in and scored on the other 95%.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

from mcf.dataset import OAKS, Clip
from mcf.metrics import depth_errors

ROOT = Path(__file__).resolve().parents[1]
MODELS = [("da3-metric", "da3"), ("da3-nested", "da3"), ("unik3d", "unik3d"), ("moge", "moge"),
          ("mapanything", "mapanything"), ("mapanything+5%", "mapanything")]
MAX_D = 5.0


def score(p, r):
    m = (p > 0) & np.isfinite(p) & (r > 0.1) & (r < MAX_D)
    pm, rm = p[m], r[m]
    s = np.median(rm / pm)
    A = np.stack([pm, np.ones_like(pm)], 1)
    a, b = np.linalg.lstsq(A, rm, rcond=None)[0]
    return {"raw": depth_errors(p, r, MAX_D), "med": depth_errors(p * s, r, MAX_D),
            "lsq": depth_errors(np.where(p > 0, a * p + b, 0), r, MAX_D), "s": s}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--out", default=str(ROOT / "out/bench_mono.md"))
    ap.add_argument("--work", default="/tmp/mcf_bench")
    a = ap.parse_args()
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)

    clip = Clip(a.clip)
    imgs, Ks, refs, cams = [], [], [], []
    for i in range(0, len(clip), 5):
        f = clip[i]
        for c in OAKS:
            imgs.append(f.image(c)), Ks.append(f.cams[c].K), refs.append(f.depth(c)), cams.append(c)
    refs = np.stack(refs)
    rng = np.random.default_rng(0)
    keep = rng.random(refs.shape) < 0.05  # 5% of pixels fed to mapanything+5%
    np.savez(work / "in.npz", images=np.stack(imgs), K=np.stack(Ks))
    np.savez(work / "in_sd.npz", images=np.stack(imgs), K=np.stack(Ks), sensor_depth=np.where(keep, refs, 0))

    rows = []
    for name, env in MODELS:
        model, views = (name, "in.npz") if "+" not in name else (name.split("+")[0], "in_sd.npz")
        out = work / f"{name}.npz"
        cmd = [str(ROOT / f"envs/{env}/bin/python"), str(ROOT / "scripts/predict_depth.py"), "--model", model,
               "--views", str(work / views), "--out", str(out), "--single"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            print(f"{name} FAILED:\n{r.stderr[-2000:]}", file=sys.stderr)
            rows.append((name, "all", None, None, None))
            continue
        o = np.load(out)
        ref = np.where(keep, 0, refs) if "+" in name else refs
        sc = [score(o["depth"][k], ref[k]) for k in range(len(ref))]
        for cam in OAKS + ["all"]:
            ks = [k for k in range(len(ref)) if cam in ("all", cams[k])]
            rows.append((name, cam, [sc[k] for k in ks], float(np.median(o["time"])), float(o["vram_gb"])))
        print(f"{name}: done", file=sys.stderr)

    def mean(scs, kind, key):
        return np.mean([s[kind][key] for s in scs])

    lines = [f"Single-view depth vs OAK sensor depth, clip `{Path(a.clip).name}`, every 5th frame "
             f"({len(refs) // 2} frames x 2 OAKs), max depth {MAX_D:g} m. Mean over images. "
             "raw = metric output; med = per-image median scale; lsq = per-image least-squares scale+shift. "
             "mapanything+5%: sensor depth on a random 5% of pixels fed in, scored on the other 95%. "
             "s = median(ref/pred) (1 = correct metric scale). Time = median s/img (excl. model load), "
             "VRAM = peak torch allocation.", "",
             "| model | cam | raw AbsRel | raw δ1 | raw MAE m | s | med AbsRel | med δ1 | lsq AbsRel | lsq δ1 | s/img | VRAM GB |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, cam, scs, t, v in rows:
        if scs is None:
            lines.append(f"| {name} | - | failed | | | | | | | | | |")
            continue
        s = np.median([x["s"] for x in scs])
        lines.append(f"| {name} | {cam} | {mean(scs, 'raw', 'abs_rel'):.3f} | {mean(scs, 'raw', 'd1'):.3f} | "
                     f"{mean(scs, 'raw', 'mae_m'):.3f} | {s:.2f} | {mean(scs, 'med', 'abs_rel'):.3f} | "
                     f"{mean(scs, 'med', 'd1'):.3f} | {mean(scs, 'lsq', 'abs_rel'):.3f} | {mean(scs, 'lsq', 'd1'):.3f} | "
                     f"{t:.2f} | {v:.1f} |")
    md = "\n".join(lines) + "\n"
    print(md)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(md)


if __name__ == "__main__":
    main()
