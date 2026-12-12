# Fusion options: exploration brief (2026-12-11)

Goal: one consistent, metric, 360 degree point cloud around the wheelchair per frame (and over time), from 6
Kannala-Brandt fisheyes + scene OAK-D + wrist OAK-D + wheel odom + IMU. Offline, quality first. The user
specifically wants **matching between cameras and with the OAK-Ds** exploited. Final target: real robot bags
(snorlax, when it is online) rendered in RammpUI.

## Shared contract (every option)

- Input: a clip (`mcf/dataset.py`). `Clip(root, "frames_wobble.jsonl")` = perturbed poses (sim/synth), as the
  robot would report them; `frames.jsonl` = truth on sim/synth, TF on real clips.
- Mono depth cache: `CLIP/pred/<model>/<i>.npz` (`scripts/predict_clip.py`, run in `envs/<model-env>`):
  `views` (V,H,W) z-depth for the rig views (`mcf/views.py`, order FISHEYES x LAYOUT, 640x400), OAK colour preds.
- Matches: `CLIP/matches/matches.npz` from `scripts/match_clip.py` (DISK + LightGlue; fisheye views and OAK
  colour images, same frame and across frames). Reuse it; add a dense matcher (RoMa/MASt3R) only as an option.
  ONE view layout everywhere: `mcf.views.clip_views(clip)` (nominal meta mounts, independent of the frames
  file); place views per frame with `posed(view, frame.cams[n].base_from_optical)`. Never `rig_views(f.cams)`.
- Output: `CLIP/out/<METHOD>/<i>.npz` with `views` (V,H,W) float16 z-depth, `view_T` (V,4,4) base_from_optical,
  `oak_T_<oak>` (4,4) per OAK, optional `world_from_base`. Method names: `<letter><short>_<model>[_tags]`.
- Score: `scripts/evaluate.py CLIP METHOD` (views vs GT, held-out OAK, seams) and `scripts/eval_poses.py`
  (OAK wobble and base pose recovery). On real clips use `--holdout scene_camera` (or wrist) and score on it.
- Look: `scripts/pointcloud.py CLIP METHOD OUT --all` (PLY + mp4s), `scripts/export_ui_bag.py` (RammpUI bag).

## Data

- `data/synth` / gengar `~/mcf_scratch/synth60`: analytic checkerboard room (exact GT; poor for matching).
- gengar `/mnt/data/mcf/clips/sim_*`: RAMMS-Sim (exact GT, chair body in view, OAK-like noisy depth, wobble).
  `frames_wobble.jsonl` also carries noisy wheel odom and the deliberate fisheye calibration error
  (`meta.json` `perturbation`). Full sim clip format: docstring of `scripts/sim_capture.py`.
  `sim_test` is deprecated (its chair_mask misses the seated rider). Benchmarks: `sim_indoor`, `sim_indoor2`.
- gengar `/mnt/data/mcf/clips/n19`: real, OAKs only (no fisheyes).
- Real fisheye clips: `scripts/snorlax_clip.sh` once snorlax is online.

## Options being explored

| id | idea | owner |
|----|------|-------|
| A  | per-view smooth scale from OAK depth + floor + dense cross-view reprojection; ICP OAK wobble | done (`run_a.py`) |
| AM | A + sparse match constraints: fisheye<->fisheye log-depth ratios at matched pixels; fisheye<->OAK matches = metric anchors at exact pixels; OAK pose by PnP from OAK-fisheye matches (wobble, 6-DoF) | agent |
| T  | triangulate matches (cross-camera stereo with known mounts, temporal with odom, OAK depth at OAK matches) -> sparse metric points per view -> densify: robust per-view fit of mono depth, and/or a depth-completion / prompt-depth model | agent |
| BM | B (MapAnything multi-view, known intrinsics + poses) fed with OAK depth AND T's sparse triangulated depth for the fisheye views; temporal window | agent |
| C  | joint depth-prior bundle adjustment over the clip (poses, mounts, OAK wobble, per-view scales) from matches + odom + IMU | agent (`run_c.py`, `mcf/bundle.py`) |
| +TSDF | temporal fusion of any of the above with refined poses | later |

## Etiquette

**Resource rules (hard; the user asked us not to crash gengar, which other people also use):**
- Every heavy job on gengar goes through `~/mcf_scratch/guard.sh`: `guard.sh --gpu CMD...` for anything on the GPU
  (one mcf GPU job at a time, enforced by a lock: wait your turn, never bypass it), `guard.sh CMD...` for heavy CPU
  jobs (nice + 6 threads). It refuses to start when /home < 6 GB, /mnt/data < 3 GB or RAM available < 10 GB.
- Keep a single job under ~10 GB VRAM and ~12 GB RAM. No parallel fan-out of processes; no `-j` builds.
- Delete intermediates you no longer need (PNG frame dirs after mp4s, temp npz). Each agent: < 4 GB of new disk.
  Write per-frame outputs with `np.savez_compressed` (~4.4x smaller). After scoring a variant keep its
  metrics.json and delete its frame npz unless it is your current best (<= 2 frame-bearing variants per clip).
- Never kill or renice processes you didn't start (other users, other agents, the Unreal editor).

- One RTX 3090 on gengar shared by everyone (the Unreal sim holds ~6 GB). Keep each job < ~10 GB, run
  sequentially, never kill another agent's process. `/mnt/data` has < 10 GB free: big scratch goes to gengar
  `~/mcf_scratch` (~19 GB free). git on gengar: `GIT_CONFIG_GLOBAL=/dev/null`.
- Edit only the files you own; add new modules rather than changing `mcf/align.py`, `run_a.py`, `evaluate.py`
  behaviour (extend with new flags if needed). Commit locally, messages end with
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`; never commit data.
- Report numbers as a row of the shared table: views_gt abs_rel / d05, seam, held-out OAK abs_rel, OAK rot err.
