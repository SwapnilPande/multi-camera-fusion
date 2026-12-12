# multi-camera-fusion

Consistent, metric, 360° depth around the RAMMP wheelchair from its 6 Kannala-Brandt fisheyes (upside down,
~200° FOV), the scene OAK-D (arm_mount) and wrist OAK-D (arm_end_effector_link, both wobble in TF), wheel
odometry and IMU, for the RammpUI 3D world. Offline and quality first for now (not Jetson-bound).
End goal: a real robot bag (snorlax) rendered in the latest RammpUI.

How it works today: monocular depth (DA3) per pinhole view cut from the fisheyes (`mcf/views.py`: 5 views x 6
fisheyes, 640x400), corrected per view to metric points from **feature matching**: fisheye<->fisheye stereo in
the same frame, the same views across frames (temporal), and fisheye<->OAK matches that lift OAK sensor depth onto
fisheye pixels. A bundle adjustment calibrates the fisheye mounts and OAK wobble from the same matches.
Working brief, data contract and compute etiquette: [docs/exploration.md](docs/exploration.md).

## Methods

| id | what | entry point |
|----|------|-------------|
| A  | per-view smooth log-scale (a + bx + cy) from OAK depth, floor and cross-view overlaps (IRLS) | `scripts/run_a.py` |
| AM | A + match constraints; OAK wobble by PnP against the fisheye views | `scripts/run_am.py` |
| T  | triangulate matches (cross-camera, temporal, OAK-lifted) -> sparse metric points -> per-view correction field over mono depth | `scripts/run_t.py`, `mcf/tri.py` |
| B / BM | MapAnything multi-view, fed gated sparse depth (OAK + T's points) | `scripts/run_b.py`, `scripts/run_bm.py` |
| C  | bundle adjustment: `--calib` (mounts + OAK poses from epipolar, OAK-lifted matches, odometry; acceptance gate), then depth with `--mounts-from` | `scripts/run_c.py`, `mcf/bundle.py` |

Best pipelines: **C calib -> T field + OAK-dense** (best overall), **C calib -> BM** (best against a held-out OAK).

## Results (RAMMS-Sim, perturbed mounts + OAK wobble + noisy odometry; scene OAK held out)

abs_rel vs GT on the fisheye views / fraction within 5% | seam mismatch between views | abs_rel vs the held-out scene OAK.

| method | sim_indoor | sim_indoor2 |
|--------|-----------|-------------|
| raw DA3 per view | 0.265 / 0.16, seam 0.155 | |
| A | 0.136 / 0.40, seam 0.034, OAK 0.135 | 0.095 / 0.53, seam 0.030, OAK 0.131 |
| C two-stage | 0.090 / 0.61, seam 0.036, OAK 0.151 | 0.073 / 0.68, seam 0.031, OAK 0.114 |
| **T + C calib** | **0.065 / 0.74**, seam 0.025, OAK 0.161 | **0.062 / 0.73**, seam 0.020, OAK 0.127 |
| BM + C calib | 0.071 / 0.59, OAK 0.137 | 0.068 / 0.59, seam 0.031, **OAK 0.097** |

C calib recovers the fisheye mounts to 0.06° / 0.4 cm (recorded: 1.03° / 2.4 cm). T with C's mounts (0.065) is at
its true-mount ceiling (0.063): calibration is solved, the remaining error is mono depth *shape* between anchors.
Outdoors (sim_outdoor) is weaker: C 0.20 vs A 0.25; the OAKs see sky / > 6 m, too few OAK matches, the calib gate rejects.

## Looking at it

- `scripts/render_videos.py CLIP METHOD OUT`: videos with the 8 camera feeds on top, fisheye + OAK depth:
  point splat and RammpUI Projective Grid Mapping (as `Shaders/Private/RammsPGM.ush`, OpenGL via EGL) in
  chase / orbit / top shots, and a bird's-eye map coloured by distance to the chair.
- `scripts/pointcloud.py` (PLY + splat), `scripts/export_ui_bag.py` (bag for RammpUI).

## Ideas / next steps

- [ ] **Dense stereo to anchor the mono depth.** We already calibrate mono depth with *sparse* stereo (triangulated
  keypoints). Go dense: learned stereo (FoundationStereo / RAFT-Stereo) on the overlapping fisheye view pairs with
  C's calibrated mounts; use stereo depth directly where confident and as dense anchors for T's correction field
  elsewhere (no overlap, blank walls, glare, far range). Targets the remaining shape error (e.g. the rider's leg
  smeared to 3 m, which no smooth correction can fix). Caveats: overlaps are at the distorted lens edges;
  baselines are tens of cm, so error grows ~depth²/baseline. First experiment: dense anchors into T, compare
  against 0.062-0.065.
- [ ] **Multi-view / plane-sweep stereo over time** (cameras x frames with refined poses) as the next step after pairwise.
- [ ] **OAK-pose fallback in C** when the calib gate rejects (outdoor: held-out scene OAK made wrist rotation
  worse, 0.67° -> 4.45°).
- [ ] Down-weight distant OAK anchors in A / AM (OAK stereo noise grows with depth).
- [ ] Mask the chair / rider body in the renders and UI export (mono depth on the rider is the worst error).
- [ ] Temporal fusion (TSDF) of per-frame depth with refined poses.
- [ ] **Real data:** snorlax bag -> `snorlax_clip.sh` -> C calib -> T / BM -> `export_ui_bag.py` -> RammpUI render
  (blocked: snorlax offline).
- [ ] RammpUI PGM defaults cut at 3 m and 3 cm/px edge stretch; the fused depth is good past 3 m. Revisit
  for the 360° view (noisy far OAK depth tears at 3 cm/px).

## Setup

`uv sync`; tests: `uv run pytest`. Model environments (DA3, MapAnything, matchers) live in `envs/` on gengar
(`scripts/setup_gengar.sh`).
