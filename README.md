# multi-camera-fusion

Consistent, metric, 360° depth around the RAMMP wheelchair from its 6 Kannala-Brandt fisheyes (upside down,
~200° FOV), the scene OAK-D (arm_mount) and wrist OAK-D (arm_end_effector_link, both wobble in TF), wheel
odometry and IMU, for the RammpUI 3D world. Offline and quality first until 2026-12-28; now also a live loop on the Jetson (below).
End goal: a real robot bag (snorlax) rendered in the latest RammpUI.

How it works today: monocular depth (Depth Pro 2 H+) per pinhole view cut from the fisheyes (`mcf/views.py`: 5 views x 6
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
| **T (Depth Pro 2) + C calib** | **0.043 / 0.89**, seam 0.011, OAK 0.134* | **0.035 / 0.87**, seam 0.010, **OAK 0.088** |

\* rig points beyond 8 m dropped before the OAK render (DA3 never predicts past 8.5 m, so its numbers are
unchanged). Uncapped 0.393: Depth Pro 2 keeps real far depth (sky, windows; up to 1000 m), and the sparse splat lets
those background points leak through gaps in the foreground.

C calib recovers the fisheye mounts to 0.06° / 0.4 cm (recorded: 1.03° / 2.4 cm). T with C's mounts (0.065) is at
its true-mount ceiling (0.063): calibration is solved, the remaining error is mono depth *shape* between anchors.
Outdoors (sim_outdoor) is weaker: C 0.20 vs A 0.25; the OAKs see sky / > 6 m, too few OAK matches, the calib gate rejects.

## Looking at it

- `scripts/render_videos.py CLIP METHOD OUT`: videos with the 8 camera feeds on top, fisheye + OAK depth:
  point splat and RammpUI Projective Grid Mapping (as `Shaders/Private/RammsPGM.ush`, OpenGL via EGL) in
  chase / orbit / top shots, and a bird's-eye map coloured by distance to the chair.
- `scripts/run_fuse.py CLIP METHOD`: TSDF-fused version of any method (same output format, so everything below works on it).
- `scripts/pointcloud.py` (PLY + splat), `scripts/export_ui_bag.py` (bag for RammpUI).

## Live on the Jetson (AGX Orin)

JPEGs -> 18 views on the GPU (6 fisheyes x 3, 448x288, 110 deg) -> Depth Pro 2 in one TensorRT batch -> scale + tilt per
view from both OAKs, floor and view overlaps (`mcf/live.py`) -> nvblox -> its mesh, which RammpUI's map already shows.

    scripts/live_calib.py CLIP OUT_DIR calib.npz        # fixed mounts + floor, from an offline run
    scripts/build_engine.py b b18.engine                # on the Jetson; checks the engine against float32 PyTorch
    scripts/live_replay.py CLIP b18.engine calib.npz    # the loop, timed per stage; --out saves the depth
    scripts/nvblox_replay.py DIR map.ply --hz 5         # that depth into nvblox (inside the lab's nvblox image)

Measured on abra from clips (not live cameras yet). Depth error: 8 frames per clip, before mapping, depth within 8 m, scene
OAK held out; sim against ground truth, real against the held-out OAK.

| | loop alone | with nvblox running | depth / correction | sim_indoor | sim_indoor2 | real |
|---|---|---|---|---|---|---|
| Depth Pro 2 B | 4.5 Hz | 3.9 Hz | 140 / 73 ms | 11.4% | 7.6% | 12.4% |
| Depth Pro 2 L | 2.1 Hz | 1.9 Hz | 392 / 73 ms | 7.8% | 4.5% | 12.2% |

- nvblox at 5 cm keeps up with 18 views at 5 Hz (1.0 ms depth + 3.4 ms colour per view alone); at 3 cm it dropped 209+ of 504.
- Real map against the held-out scene OAK: 10.1% (as of frame 54, 3 frames) and 14.5% (end of the clip, 5 frames, B and L
  alike), reading 4-6% too far. The two real OAKs disagree by about that much (wrist +4.5%).
- With both OAKs as input and the chair box cut out (the intended setup; the table held the scene OAK out): B 4.6 Hz alone,
  correction 66 ms.
- Dropped for live: feature matching (no gain over a fresh solve) and per-frame OAK re-registration (left the wrist OAK
  1.3-3 deg off in sim, against 0.9 deg when its TF pose is trusted).
- TensorRT trap: the ONNX exporter writes attention's softmax in FP16. B's depth then comes out 18-24% wrong with no error.
  `build_engine.py` keeps that softmax in float32 (0.3-0.5% from PyTorch) and fails if the engine does not match.
- [ ] Into rammp-perception's `fisheye_depth` node (PR #31), then the chair: live cameras, colour to nvblox less often.
- [ ] Two OAKs that agree: a calibration session on the robot.
- [ ] Speed up the correction (66 ms); score the live maps on sim, where the truth is known.
- [ ] Depth Pro 2's weights are under Apple's research licence: a product needs permission or another model.

## Ideas / next steps

Done 2026-12-28 — **Depth Pro 2** ([apple-aiml-research/ml-depth-pro-2](https://github.com/apple-aiml-research/ml-depth-pro-2),
H+, `scripts/predict_dp2.py`) as the mono model in place of DA3. Each rig view runs as a 100-frame video (buffered
`infer_video`, window 16 / overlap 4) with the known focal length. Ran on abra (Jetson Orin) in ~16 min per clip,
7.3 GB peak. Same matches, mounts (C_da3) and stereo, only the mono model swapped (DA3 then dropped entirely, below):
- Raw, it is worse than DA3 (sim_indoor abs_rel 0.49 vs 0.26). The steep views (3-4 per fisheye) read 1.4-3.7x too far.
  The shape is better, though, and T's per-view correction removes the scale error.
- sim_indoor: T 0.065 -> **0.043** abs_rel, within 5% 0.74 -> **0.89**, 83.2% -> **94.9%** of GT pixels within 10%;
  stereo direct **96.0%** / 4.0% outliers (DA3 90.6% / 9.4%); stereo fused + fill agreed 0.041 -> 0.037, coverage
  93.7%, outliers 6.3% -> 4.6%. Fused held-out OAK abs_rel 0.094 -> 0.109 (d05 0.845 -> 0.862): the far tail again.
- sim_indoor2: T 0.062 / 0.73 / OAK 0.127 -> **0.035 / 0.87 / 0.088** (no cap needed); stereo direct 0.047 / 0.86 /
  0.110 -> **0.034 / 0.92 / 0.082**, 96.3% within 10%; stereo fused + fill agreed OAK **0.064**, 90.5% at 94.6% coverage.
- Real slamsplat2 (self-calibrated, scene OAK held out; abs_rel / d1 / d05): T 0.118 / 0.889 / 0.408 ->
  **0.113 / 0.919 / 0.469** (seam 0.048 -> 0.029); stereo direct 0.124 -> 0.117; T fused 0.094 / 0.939 / 0.469 ->
  **0.092 / 0.948 / 0.499**; stereo fused 0.096 / 0.928 / 0.502 -> **0.094 / 0.932 / 0.524**.
- Cost on abra (Jetson AGX Orin, MAXN, PyTorch, 640x400 views; ms per image / peak GPU memory incl. weights): DA3
  metric-large 103 / 2.2 GB (runs at 504x322); Depth Pro 2 per image H+ 213 / 5.5 GB, L 114 / 2.1 GB, B 45 / 0.7 GB,
  S 38 / 0.3 GB; video mode (16 / 4) H+ 274 / 6.9 GB, L 158 / 3.1 GB, B 61 / 1.5 GB, S 30 / 0.7 GB. Only H+ video is
  scored for accuracy so far.
- **DA3 removed from the stack.** It was still used to predict which image pairs overlap (`match_clip --model`) and as
  the depth prior of the C calibration; both take `--model dp2-h`, and C no longer needs approach A's init (`--no-init`).
  Fisheye mounts vs truth, DA3 -> Depth Pro 2: sim_indoor 0.052 deg / 0.24 cm -> 0.055 / 0.22, sim_indoor2 0.045 / 0.33
  -> 0.046 / 0.40; the real clip's gate rejects either way. T on frames 40-55 (OAK within 8 m), DA3 pairs + mounts ->
  only the DA3 matches whose pair Depth Pro 2 also picks: sim_indoor abs_rel 0.038 -> 0.036, held-out OAK 0.073 -> 0.077;
  sim_indoor2 0.030 -> 0.032, 0.058 -> 0.058; real held-out OAK 0.098 -> 0.099. With DISK + LightGlue actually re-run on
  Depth Pro 2's pairs (abra, 22 frames, 272 s): 11% more fisheye-fisheye matches, real held-out OAK 0.100.
- Open: cap or down-weight far predictions in T and fusion, rather than in the metric; `--single` (per-image) ablation.

Done 2026-12-12 — **TSDF fusion** (`scripts/run_fuse.py`): all views + OAK depth into one volume, keep only surface seen by
>= 2 views, render back into the views. On T+C: views abs_rel 0.065 -> 0.052 (sim_indoor) / 0.062 -> 0.058 (sim_indoor2),
held-out scene OAK 0.161 -> **0.082** / 0.127 -> **0.054**, seams 0.025 -> 0.001, >10% outliers halved; costs ~17%
coverage (single-view surface, e.g. floor right at the chair; accuracy over coverage by choice). Fusion also repairs
broken views (T+C's front_right right view was at -0.85 log error from the rider's leg). Temporal windows add coverage
but carve thin near obstacles (chair legs) unless guarded — not the default. Error breakdown: `scripts/noise_diag.py`.

- [x] **Dense stereo** (FoundationStereo across fisheye pairs, `scripts/run_stereo.py`): where confident (~53% of
  pixels) abs_rel 0.022 vs 0.073 for T+C. Used directly in T (`run_t --stereo NAME --stereo-direct --stereo-fine 8`):
  89.4% of all pixels within 10% of GT vs 81.3% (sim_indoor frames 0-8). Fused with stereo: 5.1% outliers. Slow
  (~87 s/frame); not yet run on every frame or on sim_indoor2. Notes below kept for history.
- [x] **Full sim_indoor clip, stereo direct + fusion** (2026-12-12; % of all GT pixels within 10% / >10% outliers
  among covered / held-out scene OAK abs_rel): T+C 83.2% / 16.8% / 0.161; T stereo direct 90.6% / 9.4% / 0.147
  (views abs_rel 0.047, seam 0.004); + fusion with stereo 81.7% / **5.5%** / **0.078** at 86.4% coverage (abs_rel 0.039);
  + `--fill agreed` 86.0% / 6.3% / 0.094 at 91.8% coverage (best balance); `--fill all` 90.4% / 9.6% / 0.128 (the
  fusion holes are where stereo direct is wrong, so filling them back gains nothing).
- [x] **First real bag** (slamsplat2 2026-12-11, 83-93 s while driving, gen_1_5 mounts from rammp-deployments, scene
  OAK held out): T 0.169 abs_rel vs the held-out OAK (sim T+C 0.161), seam 0.071 (sim 0.025); + fusion 0.135, d1
  0.77 -> 0.87, seam 0.001. Chair mask from pixels that never change across the whole 85 s drive (no segmentation on
  real data). The C calib gate rejected (wanted 3.0 deg / 17 cm; odom scale 0.90), so recorded mounts were used.
- [x] **Fisheye self-calibration** (`scripts/calib_fisheye.py`): per fisheye focal, principal point, k1-k2 and mount
  rotation from same-frame + cross-frame (odometry) epipolar rows, anchored to wrist-OAK depth points. Sim control (true
  calibration): rays move <= 0.2 deg. Real slamsplat2: same-frame epipolar 1.17 -> 0.15 deg; vs the never-used scene
  OAK, front_left 7.3 -> 1.4 deg, front_right 2.0 -> 1.4, side_left 3.3 -> 0.8. The recorded front_left mount is ~6 deg
  off; focal lengths are 0-2% off the generic camera_info. Pair rows alone are degenerate (rotation vs principal point:
  6-26 deg ray swings on real, 0.6-2.5 deg on sim) - the cross-frame and OAK rows are what pin it.
- [x] **Real T on the self-calibrated clip** (scene OAK held out): abs_rel 0.169 -> **0.118**, within 5% 30% -> 41%,
  within 25% 77% -> 89%, seam 0.071 -> 0.048; FoundationStereo coverage 15% -> ~45% (sim 53%).
- [ ] **Full rig self-calibration** (`scripts/calib_rig.py`: fisheye intrinsics + rotations + translations, both OAK
  mounts, floor rows from OAK depth, scene<->wrist OAK rows; rig mean position pinned). Sim test with a perturbed
  calibration (~1 deg / 2-5 cm, OAK wobble, noisy odom): median ray error vs truth 0.74-0.98 deg before, 0.56-1.46
  after (all) or 0.63-1.53 (rotations + intrinsics only), OAK mounts 0.8 -> 8-10 cm. Self-calibration from a drive
  fixes gross errors (real front_left ~7 deg) but not ~1 deg / few-cm ones: that needs a calibration session
  (ChArUco through each fisheye overlap, measured base_link -> arm_mount). Not applied.
- [ ] **Rig offset vs base_link / odometry scale:** the C calib stage (gate still rejects) proposes the same shift for
  all six fisheyes (+1..9 cm x, -3..9 cm y, 0..-4 cm z) with odom scale 0.90; the gen_1_5 base_link -> arm_mount is
  fitted, not measured, and the fisheyes hang off it. Moves the whole scene vs the chair outline, not its consistency.
  front_right's floor still sits ~8 cm low after self-calibration (mostly leg in view; check).
- [ ] **Real fisheye calibration** was the bottleneck (before self-calibration): per-fisheye floor height at 0.8-2.5 m spans +1.6 to -8 cm
  (front_right lowest), FoundationStereo keeps 15% of pixels vs 53% in sim (rectification off), and all six
  fisheyes publish the same generic camera_info (no per-camera intrinsics anywhere). Next: floor-plane rows in C,
  per-camera intrinsics (focal + k1) in the calib, check odom scale; then re-run stereo.
- [ ] **Camera dropouts:** the wrist OAK dropped 0.5 s (5 frames) at 85.4 s; run_c/match_clip assume every frame has
  every OAK. Tolerate missing cameras instead of cutting around them.
- [ ] **RammpUI PGM edge cut** tears ~40% of the depth beyond 1.5 m (3 cm/px vs grazing floors): the speckled holes.
  Proposal for `RammsPGM.ush`: don't cut between two floor points (render_videos `--floor-h 0.05` shows it), or a
  depth-relative cut. UI-side change, not in the depth.
- [ ] Stereo covers nothing under 0.6 m (z_min) and only fisheye-pair overlaps; speed it up (fewer iters / half res).
- [ ] (history) **Dense stereo to anchor the mono depth.** We already calibrate mono depth with *sparse* stereo (triangulated
  keypoints). Go dense: learned stereo (FoundationStereo / RAFT-Stereo) on the overlapping fisheye view pairs with
  C's calibrated mounts; use stereo depth directly where confident and as dense anchors for T's correction field
  elsewhere (no overlap, blank walls, glare, far range). Targets the remaining shape error (e.g. the rider's leg
  smeared to 3 m, which no smooth correction can fix). Caveats: overlaps are at the distorted lens edges;
  baselines are tens of cm, so error grows ~depth²/baseline. First experiment: dense anchors into T, compare
  against 0.062-0.065.
- [ ] **Left-side depth bias:** after fusion, side_left / rear_left read +2-2.5% far in every view and frame (others
  ~0.5%). Not the mounts (all within ~1 cm / 0.2 deg, common offset). Likely anchoring: with the scene OAK held out only
  the wrist OAK anchors scale, and it sees front/right. Check with both OAKs, and per-camera scale from OAK overlap.
- [ ] Edges still hold ~40% of the remaining >10% outliers (mono depth smears object boundaries).
- [ ] **Multi-view / plane-sweep stereo over time** (cameras x frames with refined poses) as the next step after pairwise.
- [ ] **OAK-pose fallback in C** when the calib gate rejects (outdoor: held-out scene OAK made wrist rotation
  worse, 0.67° -> 4.45°).
- [ ] Down-weight distant OAK anchors in A / AM (OAK stereo noise grows with depth).
- [x] Mask the chair / rider body in the renders (`render_videos.py`; UI export still to do).
- [ ] Temporal TSDF: needs better world poses (C's are ~a voxel off) before it stops carving thin obstacles.
- [ ] **Real data:** snorlax bag -> `snorlax_clip.sh` -> C calib -> T / BM -> `export_ui_bag.py` -> RammpUI render
  (blocked: snorlax offline).
- [ ] RammpUI PGM defaults cut at 3 m and 3 cm/px edge stretch; the fused depth is good past 3 m. Revisit
  for the 360° view (noisy far OAK depth tears at 3 cm/px).

## Setup

`uv sync`; tests: `uv run pytest`. Model environments (DA3, MapAnything, matchers) live in `envs/` on gengar
(`scripts/setup_gengar.sh`).
