#!/usr/bin/env python3
"""Self-calibrate fisheye intrinsics + mount rotations from same-frame fisheye<->fisheye matches.

  python scripts/calib_fisheye.py CLIP [--out CLIP_cal] [--n 200000] [--k 2]

The bag's camera_info is one generic model for all six fisheyes. Per fisheye this fits focal (fx = fy), principal
point, k1..k<--k> and a mount rotation so that matched rays are coplanar with the recorded baselines (the epipolar
residual of mcf.bundle._epi_r: sin of the angle between ray b and the epipolar plane of ray a). Mount translations
are kept (epipolar rows only see their direction). Gauge: a weak prior keeps rotations and intrinsics near the
recorded ones. Frames are split even/odd: fit on even, report on odd (held out).

With --out, writes a calibrated copy of the clip (images/depth/chair_mask symlinked; meta.json and frames.jsonl
rewritten with the fitted intrinsics and rotated fisheye mounts). Matches and depth predictions are tied to the
view layout, so re-run predict_clip and match_clip on the copy.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcf.camera import Fisheye  # noqa: E402
from mcf.dataset import FISHEYES, Clip  # noqa: E402
from mcf.views import clip_views  # noqa: E402


def epi(rays_a, rays_b, Ra, ta, Rb, tb):
    ra, rb = np.einsum("nij,nj->ni", Ra, rays_a), np.einsum("nij,nj->ni", Rb, rays_b)
    n = np.cross(ta - tb, ra)
    return np.einsum("ni,ni->n", rb, n) / np.maximum(np.linalg.norm(n, axis=1), 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--out", help="write a calibrated copy of the clip here")
    ap.add_argument("--n", type=int, default=100000, help="same-frame matches sampled")
    ap.add_argument("--n-temporal", type=int, default=100000, help="cross-frame matches sampled")
    ap.add_argument("--oak-anchor", metavar="OAK", help="also fit fisheye rays to points lifted by this OAK's depth (absolute anchor)")
    ap.add_argument("--n-oak", type=int, default=50000, help="OAK anchor matches sampled")
    ap.add_argument("--oak-sigma-deg", type=float, default=1.0, help="OAK anchor row sigma (OAK pose + depth noise)")
    ap.add_argument("--k", type=int, default=2, help="distortion terms fitted (k1..k<k>)")
    ap.add_argument("--prior-deg", type=float, default=2.0, help="rotation prior sigma")
    ap.add_argument("--prior-px", type=float, default=20.0, help="focal / principal point prior sigma")
    a = ap.parse_args()
    clip = Clip(a.clip)
    fes = [n for n in FISHEYES if n in clip.meta["cameras"]]
    cams = {n: clip.camera(n) for n in fes}
    views = clip_views(clip)
    flat = [(n, v) for n in fes for v in views[n]]
    f0 = clip[0]
    mounts = {n: f0.cams[n].base_from_optical for n in fes}
    drift = max(np.abs(clip[i].cams[n].base_from_optical - mounts[n]).max() for i in range(len(clip)) for n in fes)
    print(f"fisheye mount change over the clip (max abs entry): {drift:.2e}")

    m = np.load(Path(a.clip) / "matches" / "matches.npz")
    rng = np.random.default_rng(0)
    fe_view = (m["ca"] < len(flat)) & (m["cb"] < len(flat))
    picks = []
    for kind, n in ((0, a.n), (3, a.n_temporal)):  # same-frame, and across frames (odometry motion)
        s = np.flatnonzero((m["kind"] == kind) & fe_view)
        picks.append(rng.choice(s, min(len(s), 2 * n), replace=False))
    sel = np.concatenate(picks)
    fa, fb, ca, cb, uva, uvb = (m[k][sel] for k in ("fa", "fb", "ca", "cb", "uva", "uvb"))
    odom = np.stack([clip[i].odom_from_base for i in range(len(clip))])

    def raw(c_idx, uv):
        """view pixels -> raw fisheye pixels under the recorded (generic) intrinsics."""
        out = np.zeros_like(uv, dtype=np.float64)
        for c in np.unique(c_idx):
            n, v = flat[c]
            k = c_idx == c
            r = v.rays(uv[k].astype(np.float64)) @ v.optical_from_view[:3, :3].T
            out[k] = cams[n].project(r)[0]
        return out

    pa, pb = raw(ca, uva), raw(cb, uvb)
    fe_idx = {n: i for i, n in enumerate(fes)}

    # OAK anchor: fisheye<->OAK matches lifted by that OAK's sensor depth to 3D points in base (absolute directions)
    oak_rows = (np.zeros(0, int), np.zeros((0, 2)), np.zeros((0, 3)), np.zeros(0, int))
    if a.oak_anchor:
        o = list(m["cams"]).index(a.oak_anchor)
        s = np.flatnonzero((m["kind"] == 1) & ((m["ca"] == o) | (m["cb"] == o)))
        s = rng.choice(s, min(len(s), 2 * a.n_oak), replace=False)
        sw = m["ca"][s] == o
        cf, uf = np.where(sw, m["cb"][s], m["ca"][s]), np.where(sw[:, None], m["uvb"][s], m["uva"][s])
        uo, fo = np.where(sw[:, None], m["uva"][s], m["uvb"][s]), m["fa"][s]
        Pb = np.full((len(s), 3), np.nan)
        for f in np.unique(fo):
            k = fo == f
            fr = clip[int(f)]
            d, cam = fr.depth(a.oak_anchor), fr.cams.get(a.oak_anchor)
            if d is None or cam is None:
                continue
            u = np.round(uo[k]).astype(int)
            inb = (u[:, 0] >= 0) & (u[:, 0] < d.shape[1]) & (u[:, 1] >= 0) & (u[:, 1] < d.shape[0])
            z = np.full(len(u), np.nan)
            z[inb] = d[u[inb, 1], u[inb, 0]]
            z[~((z > 0.3) & (z < 5))] = np.nan
            Kc = cam.K
            x = np.stack([(uo[k][:, 0] - Kc[0, 2]) / Kc[0, 0], (uo[k][:, 1] - Kc[1, 2]) / Kc[1, 1], np.ones(len(u))], 1)
            Pb[k] = (x * z[:, None]) @ cam.base_from_optical[:3, :3].T + cam.base_from_optical[:3, 3]
        good = np.isfinite(Pb).all(1)
        oak_rows = (np.array([fe_idx[flat[c][0]] for c in cf[good]]), raw(cf[good], uf[good]), Pb[good], fo[good])
        print(f"{good.sum()} {a.oak_anchor} depth-lifted anchor rows")
    ia = np.array([fe_idx[flat[c][0]] for c in ca])
    ib = np.array([fe_idx[flat[c][0]] for c in cb])
    fit, test = fa % 2 == 0, fa % 2 == 1
    same = fa == fb
    print(f"{same.sum()} same-frame + {(~same).sum()} cross-frame fisheye matches ({fit.sum()} fit, {test.sum()} held out)")

    K = a.k
    base = np.array([[c.fx, c.cx, c.cy] for c in cams.values()])
    k0 = np.array([c.k for c in cams.values()])
    Rm = np.stack([mounts[n][:3, :3] for n in fes])
    tm = np.stack([mounts[n][:3, 3] for n in fes])
    P = 3 + 3 + K  # rotvec, (f, cx, cy) deltas, k deltas; then one odometry scale (log) at the end
    Ro, po = odom[:, :3, :3], odom[:, :3, 3]

    def unpack(x):
        x = x[:-1].reshape(len(fes), P)
        R = np.stack([Rm[i] @ Rotation.from_rotvec(x[i, :3]).as_matrix() for i in range(len(fes))])
        cs = []
        for i, n in enumerate(fes):
            c = cams[n]
            k = k0[i].copy()
            k[:K] += x[i, 6:6 + K]
            f, cx, cy = base[i] + x[i, 3:6]
            cs.append(Fisheye(n, c.width, c.height, f, f, cx, cy, k, c.base_from_optical))
        return R, cs

    def rays(cs, idx, px):
        out = np.zeros((len(px), 3))
        for i in np.unique(idx):
            k = idx == i
            out[k] = cs[i].unproject(px[k])
        return out

    def resid(x, mask):
        """Epipolar rows in the odom frame: camera pose = odom_from_base(frame) @ mount (odometry scaled)."""
        R, cs = unpack(x)
        s = np.exp(x[-1])
        A, B, FA, FB = ia[mask], ib[mask], fa[mask], fb[mask]
        ra, rb = rays(cs, A, pa[mask]), rays(cs, B, pb[mask])
        RA, RB = Ro[FA] @ R[A], Ro[FB] @ R[B]
        tA = s * po[FA] + np.einsum("nij,nj->ni", Ro[FA], tm[A])
        tB = s * po[FB] + np.einsum("nij,nj->ni", Ro[FB], tm[B])
        return epi(ra, rb, RA, tA, RB, tB)

    sig = np.sin(np.radians(0.3))

    def oak_resid(x, mask):
        """cross(fisheye ray, direction to the OAK-lifted point), base frame: |.| = sin of the angle."""
        R, cs = unpack(x)
        idx, px, Pb = oak_rows[0][mask], oak_rows[1][mask], oak_rows[2][mask]
        ray = np.einsum("nij,nj->ni", R[idx], rays(cs, idx, px))
        d = Pb - tm[idx]
        return np.cross(ray, d / np.linalg.norm(d, axis=1, keepdims=True))

    ofit, otest = oak_rows[3] % 2 == 0, oak_rows[3] % 2 == 1

    def full(x):
        xr = x[:-1].reshape(len(fes), P)
        prior = np.concatenate([xr[:, :3].ravel() / np.radians(a.prior_deg), xr[:, 3:6].ravel() / a.prior_px,
                                xr[:, 6:].ravel() / 0.05])
        oak = (oak_resid(x, ofit) * (sig / np.sin(np.radians(a.oak_sigma_deg)))).ravel()
        return np.concatenate([resid(x, fit), oak, prior * sig])  # a prior term weighs like one 1-sigma row

    def report(tag, x):
        out = []
        for name, mask in (("same-frame held-out", test & same), ("cross-frame held-out", test & ~same)):
            r = np.degrees(np.arcsin(np.clip(np.abs(resid(x, mask)), 0, 1)))
            out.append(f"{name} median {np.median(r):.3f} deg, <0.2 deg {np.mean(r < 0.2):.1%}")
        if otest.any():
            r = np.degrees(np.arcsin(np.clip(np.linalg.norm(oak_resid(x, otest), axis=1), 0, 1)))
            out.append(f"{a.oak_anchor} held-out median {np.median(r):.2f} deg")
        print(f"{tag}: " + " | ".join(out) + f"; odom scale {np.exp(x[-1]):.3f}")

    x0 = np.zeros(len(fes) * P + 1)
    report("recorded", x0)
    sol = least_squares(full, x0, loss="soft_l1", f_scale=np.sin(np.radians(0.3)), x_scale="jac", max_nfev=60,
                        verbose=1)
    report("fitted  ", sol.x)
    R, cs = unpack(sol.x)
    gx, gy = np.meshgrid(np.arange(8, 1280, 16), np.arange(8, 800, 16))
    grid = np.stack([gx.ravel(), gy.ravel()], 1).astype(float)
    for i, n in enumerate(fes):
        xr = sol.x[:-1].reshape(len(fes), P)[i]
        r0, r1 = cams[n].unproject(grid) @ Rm[i].T, cs[i].unproject(grid) @ R[i].T
        inside = np.arccos(np.clip(cams[n].unproject(grid)[:, 2], -1, 1)) < np.radians(95)
        d = np.degrees(np.arccos(np.clip(np.einsum("ni,ni->n", r0, r1), -1, 1)))[inside]
        print(f"  {n:20s} rot {np.degrees(np.linalg.norm(xr[:3])):.2f} deg, f {cs[i].fx:.1f} (was {base[i, 0]:.1f}), "
              f"c ({cs[i].cx:.1f}, {cs[i].cy:.1f}) (was {base[i, 1]:.1f}, {base[i, 2]:.1f}), k {np.round(cs[i].k, 4).tolist()}; "
              f"base-frame ray change median {np.median(d):.2f} deg, p90 {np.percentile(d, 90):.2f}")

    if a.out:
        src, dst = Path(a.clip).resolve(), Path(a.out)
        dst.mkdir(parents=True, exist_ok=True)
        for d in ("images", "depth", "chair_mask"):
            if (src / d).exists() and not (dst / d).exists():
                (dst / d).symlink_to(src / d)
        meta = json.loads((src / "meta.json").read_text())
        corr = {}
        for i, n in enumerate(fes):
            mc = meta["cameras"][n]
            mc.update(fx=cs[i].fx, fy=cs[i].fy, cx=cs[i].cx, cy=cs[i].cy, k=cs[i].k.tolist())
            corr[n] = Rotation.from_rotvec(sol.x[:-1].reshape(len(fes), P)[i, :3]).as_matrix()
            T = np.array(mc["base_from_optical"])
            T[:3, :3] = T[:3, :3] @ corr[n]
            mc["base_from_optical"] = T.tolist()
        meta["source"]["calib_fisheye"] = {"from": str(src), "args": vars(a)}
        (dst / "meta.json").write_text(json.dumps(meta, indent=1))
        with open(src / "frames.jsonl") as fi, open(dst / "frames.jsonl", "w") as fo:
            for line in fi:
                r = json.loads(line)
                for n in fes:
                    if n in r["cams"]:
                        T = np.array(r["cams"][n]["base_from_optical"])
                        T[:3, :3] = T[:3, :3] @ corr[n]
                        r["cams"][n]["base_from_optical"] = T.tolist()
                fo.write(json.dumps(r) + "\n")
        print("wrote", dst)


if __name__ == "__main__":
    main()
