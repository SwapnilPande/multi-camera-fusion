#!/usr/bin/env python3
"""Per-camera exposure / white balance from same-frame matches: CLIP/color/gains.npz.

  python scripts/color_gains.py CLIP [--ref scene_camera] [--per-frame 3000] [--smooth 3]

Model (log RGB): corrected = log I + g[frame, camera, channel] + v1 th^2 + v2 th^4 (fisheyes: radial falloff with
the angle off the lens axis, per fisheye, shared by channels). Same-frame matches (fisheye<->fisheye,
fisheye<->OAK, scene<->wrist) say both pixels see one surface, so corrected colours should agree. Solved by
IRLS (Huber) least squares; --ref's gains are held at 0 (the colour reference); --smooth ties a camera's gains
across consecutive frames (auto-exposure moves slowly). Half the matches in every frame are held out for the
report. scripts/render_videos.py --colors applies the result.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.sparse import coo_matrix, vstack
from scipy.sparse.linalg import lsqr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcf.dataset import FISHEYES, OAKS, Clip  # noqa: E402
from mcf.views import clip_views  # noqa: E402


def falloff_basis(th):
    return np.stack([th**2, th**4], -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--frames-file", default="frames.jsonl")
    ap.add_argument("--ref", default="scene_camera", help="camera whose colours are kept (gains held at 0)")
    ap.add_argument("--per-frame", type=int, default=3000, help="matches sampled per frame")
    ap.add_argument("--smooth", type=float, default=3.0, help="weight tying a camera's gains across frames")
    a = ap.parse_args()
    clip = Clip(a.clip, a.frames_file)
    fes = [n for n in FISHEYES if n in clip.meta["cameras"]]
    cams = fes + [o for o in OAKS if o in clip.meta["cameras"]]
    views = clip_views(clip)
    flat = [(n, v) for n in fes for v in views[n]]
    m = np.load(Path(a.clip) / "matches" / "matches.npz")
    mcams = list(m["cams"])
    F, C = len(clip), len(cams)
    rng = np.random.default_rng(0)

    def side(f, cidx, uv, img_cache):
        """(log BGR (N,3), camera index (N,), theta (N,) or 0) for one side of a frame's matches."""
        lc, ci, th = np.full((len(uv), 3), np.nan), np.zeros(len(uv), int), np.zeros(len(uv))
        for c in np.unique(cidx):
            k = cidx == c
            if c < len(flat):
                n, v = flat[c]
                cam = clip.camera(n)
                px, t = cam.project(v.rays(uv[k].astype(float)) @ v.optical_from_view[:3, :3].T)
                th[k] = t
            else:
                n = mcams[c]
                px = uv[k].astype(float)
            if n not in img_cache:
                img_cache[n] = cv2.blur(f.image(n), (5, 5)).astype(np.float32)
            img = img_cache[n]
            u, w = np.round(px).astype(int).T
            ok = (u >= 0) & (u < img.shape[1]) & (w >= 0) & (w < img.shape[0])
            col = np.full((len(u), 3), np.nan)
            col[ok] = img[w[ok], u[ok]]
            col[(col < 12).any(1) | (col > 243).any(1)] = np.nan  # dark / clipped
            lc[k], ci[k] = np.log(col), cams.index(n)
        return lc, ci, th

    rows = {"f": [], "ca": [], "cb": [], "la": [], "lb": [], "ta": [], "tb": []}
    for f in range(F):
        s = np.flatnonzero((m["fa"] == f) & (m["kind"] <= 2))
        s = rng.choice(s, min(len(s), a.per_frame), replace=False)
        fr, cache = clip[f], {}
        la, ca, ta = side(fr, m["ca"][s], m["uva"][s], cache)
        lb, cb, tb = side(fr, m["cb"][s], m["uvb"][s], cache)
        ok = np.isfinite(la).all(1) & np.isfinite(lb).all(1)
        for k, v in (("f", np.full(ok.sum(), f)), ("ca", ca[ok]), ("cb", cb[ok]), ("la", la[ok]), ("lb", lb[ok]),
                     ("ta", ta[ok]), ("tb", tb[ok])):
            rows[k].append(v)
    R = {k: np.concatenate(v) for k, v in rows.items()}
    n = len(R["f"])
    hold = rng.random(n) < 0.5
    print(f"{n} colour pairs over {F} frames ({(~hold).sum()} fit, {hold.sum()} held out)")

    NG = F * C * 3
    nfe = len(fes)
    NP = NG + nfe * 2

    def gidx(f, c, ch):
        return (f * C + c) * 3 + ch

    def design(mask):
        """Rows: g_a - g_b + falloff_a - falloff_b = log I_b - log I_a, one per channel."""
        idx = np.flatnonzero(mask)
        r, cidx, val, rhs = [], [], [], []
        for ch in range(3):
            base = np.arange(len(idx)) * 3 + ch
            for sgn, c, t in ((1, R["ca"][idx], R["ta"][idx]), (-1, R["cb"][idx], R["tb"][idx])):
                r.append(base), cidx.append(gidx(R["f"][idx], c, ch)), val.append(np.full(len(idx), sgn, float))
                fe = c < nfe
                B = falloff_basis(t[fe])
                for j in range(2):
                    r.append(base[fe]), cidx.append(NG + c[fe] * 2 + j), val.append(sgn * B[:, j])
            rhs.append((base, R["lb"][idx][:, ch] - R["la"][idx][:, ch]))
        y = np.zeros(len(idx) * 3)
        for b, v in rhs:
            y[b] = v
        A = coo_matrix((np.concatenate(val), (np.concatenate(r), np.concatenate(cidx))), shape=(len(idx) * 3, NP)).tocsr()
        return A, y

    A, y = design(~hold)
    reg_r, reg_c, reg_v = [], [], []
    k = 0
    ref = cams.index(a.ref)
    for f in range(F):
        for ch in range(3):
            reg_r.append(k), reg_c.append(gidx(f, ref, ch)), reg_v.append(100.0)
            k += 1
    for f in range(F - 1):
        for c in range(C):
            for ch in range(3):
                reg_r += [k, k]
                reg_c += [gidx(f, c, ch), gidx(f + 1, c, ch)]
                reg_v += [a.smooth, -a.smooth]
                k += 1
    Reg = coo_matrix((reg_v, (reg_r, reg_c)), shape=(k, NP)).tocsr()
    x = np.zeros(NP)
    w = np.ones(len(y))
    for it in range(5):
        sw = np.sqrt(w)
        sol = lsqr(vstack([A.multiply(sw[:, None]).tocsr(), Reg]), np.r_[y * sw, np.zeros(k)], atol=1e-8, btol=1e-8,
                   iter_lim=5000)
        x = sol[0]
        r = np.abs(A @ x - y)
        w = np.where(r < 0.1, 1.0, 0.1 / np.maximum(r, 1e-9))  # Huber at 0.1 (about 10% in intensity)

    Ah, yh = design(hold)

    def mismatch(xx):
        d = np.abs(Ah @ xx - yh).reshape(-1, 3)
        return np.median(d.mean(1)), np.mean(d.mean(1) < 0.1)

    for tag, xx in (("raw", np.zeros(NP)), ("corrected", x)):
        med, ok = mismatch(xx)
        print(f"{tag:9s} held-out matched-pixel colour difference: median {np.expm1(med):.1%}, within 10%: {ok:.1%}")
    g = x[:NG].reshape(F, C, 3)
    for c, nm in enumerate(cams):
        gm = np.exp(g[:, c].mean(0))
        print(f"  {nm:20s} mean gain B {gm[0]:.2f} G {gm[1]:.2f} R {gm[2]:.2f}; frame-to-frame std {g[:, c].std(0).mean():.3f}")
    vig = x[NG:].reshape(nfe, 2)
    for i, nm in enumerate(fes):
        t = np.radians([45, 80, 95])
        print(f"  {nm:20s} edge brightening at 45/80/95 deg: " +
              " ".join(f"{np.exp(falloff_basis(tt) @ vig[i]):.2f}" for tt in t))
    out = Path(a.clip) / "color"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / "gains.npz", cams=np.array(cams), log_gain=g.astype(np.float32), falloff=vig, ref=a.ref)
    print("wrote", out / "gains.npz")


if __name__ == "__main__":
    main()
