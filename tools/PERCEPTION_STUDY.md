# Port pose estimation: study, decision, next sim session

Goal: a policy that inserts without ground truth (`ground_truth:=false`).

## Method

- Detector: `datasets/runs/pose480x/weights/best.pt`. Detections for all 9417 frames are cached
  (`cache_detections.py`), so comparisons need no further inference.
- `compare_fusion.py` (full output: `datasets/runs/compare_fusion.txt`):
  7 estimators x 5 observation windows. A window only uses frames up to a given plug-tip height
  above the target entrance (analysis uses GT height; a policy would use its commanded height).
- Detections are associated across frames without GT (clustering in the base frame). GT is used to
  pick which cluster is the target, to derive the camera pose, and for the plane heights.
- Estimator chosen on the 24 training layouts, reported on the 6 held-out ones.

## Results (target port, mm: median / p90 / max)

Window comparison, mean estimator:

| window | train, 72 tracks | missed | held-out, 16 tracks | missed |
|---|---|---|---|---|
| approach only (first 5 s) | 1.18 / 2.56 / 5.17 | 17 | 1.17 / 2.24 / 2.72 | 2 |
| until tip 50 mm | 0.37 / 1.22 / 1.61 | 1 | 0.36 / 1.00 / 1.26 | 1 |
| until tip 20 mm | 0.34 / 1.30 / 1.66 | 1 | 0.36 / 0.96 / 1.27 | 1 |
| until tip 5 mm | 0.31 / 1.28 / 1.67 | 1 | 0.37 / 0.93 / 1.27 | 1 |

- Held-out, until 20 mm: SFP 0.23 / 0.62 / 0.66 (n=11); SC 0.95 / 1.19 / 1.27 (4 found of 5).
  Train SC: 0.91 / 1.44 / 1.66. **SC is clearly worse than SFP.**
- Yaw: median about 0.4 deg, max 2.3 deg (until 20 mm).
- Estimators differ very little (train median 0.34-0.50 mm). The reprojection fit, the most
  complex one, was not better.
- Held-out miss: an SC target that is never inside the center image. Train miss: an SC target
  seen in only 3 frames.
- A cluster more than 8 mm from the target counts as a miss, so listed maxima are capped by that.

## Decision

1. **Fuse multiple frames: mean of the clustered estimates**, updated during the descent and
   frozen when the tip is about 50 mm above the port. Later frames add little.
2. Estimating only during the approach is **not** enough (many misses, errors up to 5 mm).
3. **No crop model and no retraining yet.** Whether ~1 mm (SC up to ~1.7 mm) is good enough
   depends on the insertion tolerance, which is not measured yet.

## Data problems found

- **Timing noise.** The recorder took each transform at "latest", not at the image time. 93% of
  large frame-wide pixel errors in moving frames point along the image motion; the implied lag
  varies, mostly within +-0.3 s. This affects training labels and offline scores. A vision policy
  must look up TF at the image stamp. Fixed in `DataCollectPolicy.py`; verify with `check_sync.py`.
- **Fixed grasp.** All data used one grasp. The tip sat within ~0.5 mm of the same camera-frame
  position (except 1/59 SFP and 4/29 SC trials, 5-18 mm off, cause not examined).
  `docs/qualification_phase.md` says evaluation varies the grasp by ~2 mm and ~0.04 rad, so neither
  a constant tip offset nor the detector's tip accuracy is validated.
  `gen_aic_configs.py --grasp-jitter` now adds that variation (`datasets/configs_v2`).

## Next sim session

Per config: run `sim_loop.sh` **inside** `aic_eval` first, then `model_loop.sh` on the host, both
from `~/AI_Challenge`. Times assume about 7 min per config, as in the last collection.

`sim_loop.sh` prints "starting sim" and then stays quiet while it waits for the model and runs the
trials. That is normal. Start `model_loop.sh` within about 5 minutes (the engine's model timeout).

**A. Smoke test (1 config, ~7 min): run on 2026-12-01.** 3/3 full insertions, sync check PASS on 81
frames, but only 27 frames per trial (1 per sim second instead of 4): images whose transforms had
not arrived yet were skipped. The recorder now queues them until TF catches up (tested only with a
fake 1 Hz TF source). So after the first config of B or C, check that the "Saved N frames" lines in
`<marker dir>/cfg_0000.model.log` show about 107 frames, and run the sync check on that data.

    container$ tools/sim_loop.sh datasets/configs_smoke datasets/smoke_loop
    host$      tools/model_loop.sh datasets/configs_smoke datasets/smoke_loop datasets/smoke
    host$      pixi run --manifest-path ~/ws_aic/src/aic/pixi.toml python $PWD/tools/check_sync.py datasets/smoke

**B. Insertion tolerance (21 configs, ~2.5 h).** Same layouts as the first 21 earlier runs, whose
scores are the zero-error baseline. SFP gets 6 trials per condition, SC only 3, so SC results
will be coarse.

    container$ tools/sim_loop.sh datasets/configs_sweep datasets/sweep_loop
    host$      POLICY=PerturbPolicy tools/model_loop.sh datasets/configs_sweep datasets/sweep_loop datasets/sweep
    host$      pixi run --manifest-path ~/ws_aic/src/aic/pixi.toml python $PWD/tools/analyze_sweep.py \
                   --sweep-data datasets/sweep --sweep-marks datasets/sweep_loop --base-marks datasets/loop

**C. Clean data with grasp variation (30 configs, ~3.5 h).**

    container$ tools/sim_loop.sh datasets/configs_v2 datasets/loop_v2
    host$      tools/model_loop.sh datasets/configs_v2 datasets/loop_v2 datasets/collected_v2

**Intermittent arm crash.** In sweep cfg_0000 trial 3 (SC, 0.5 mm) the arm left the approach path,
hit the enclosure (3447 N) and ended 0.86 m away. Unperturbed earlier runs did the same in
cfg_0016 and cfg_0024 trial 3 (final distance 0.59 and 0.50 m), so it is not attributed to the
injected error. Cause not established. `analyze_sweep.py` lists such trials separately; rerun
them afterwards if a condition is left with too few trials.

## Results of B (2026-12-01)

63 trials; 2 arm crashes and 4 trials with a failed baseline excluded. All 6811 recorded frames
pass the sync check, 0 dropped. Full insertions (`datasets/runs/analyze_sweep.txt`):

| injected error | SFP | SC |
|---|---|---|
| 0.5 mm | 4/6 | 1/2 |
| 1.0 mm | 2/6 | 0/3 |
| 1.5 to 3.0 mm | 0/17 | 0/6 |
| yaw 3 deg | 2/6 | 0/3 |
| yaw 6 deg | 0/6 | 0/2 |

- Blocked plugs stop at the port face: SFP tip about 46 mm above the port link origin (inserted:
  -1 mm), SC about 13.5 mm (inserted: 0 mm). So a blocked insertion is clearly distinguishable.
- Rough prediction from this curve and the fusion errors (`tools/tolerance_report.py`; port
  position error only): SFP about 0.74-0.77 full insertion, SC about 0.12-0.27. Based on very few
  trials per point. Yaw error and plug-tip error are not included and would be additional.

**Decision:** open-loop aiming from vision is not enough, mainly for SC, and evaluation's grasp
variation (~2 mm, ~2.3 deg) is itself beyond the measured tolerance unless the tip is estimated.
Next: add a force/height-triggered contact search to the controller (it can absorb port and tip
error together) and test it with GT against the same injected errors, paired with B. Collect C for
better perception (SC) and tip estimation; retraining alone is not expected to be sufficient.

## Results of C (2026-12-01)

90 trials, 9755 frames, all pass the sync check. GT controller: SFP 59/60 full insertions, SC
21/30 (5 SC trials ended far away with score 0: the arm crash, now 5/30, cause unknown).
Plug tip in camera frame: std across trials 2-3 mm (SC more), constant within a trial, so it has
to be estimated per trial.

The old detector (trained on mistimed labels) on these synced frames, mean estimator, until tip
20 mm: median 2.4 mm (was 0.36 on old data), no track within 1 mm. The error is a consistent
offset (about +2.3 mm in base y, scatter 0.5 mm; different offset in the approach window), which
points at the detector having learned the old timing error. Fix: fine-tune on synced data
(`train_pose.py --finetune`, run `pose480sync`, data `datasets/yolo_pose3` = sweep + C layouts
0-23, held out C layouts 24-29). Output: `datasets/runs/compare_fusion_v2.txt`.

**Retrained (`pose480sync`, fine-tuned 10 epochs on synced data), held-out C layouts 24-29**
(`datasets/runs/compare_fusion_sync.txt`; the old detector on the same layouts is
`compare_fusion_v2_split.txt`). Mean estimator, position error mm median / p90 / max:

| window | old detector | retrained |
|---|---|---|
| approach only (first 5 s) | 1.32 / 1.98 / 2.13 | 0.27 / 0.48 / 0.65 |
| until tip 50 mm | 2.17 / 2.71 / 2.90 | 0.30 / 0.45 / 0.47 |
| until tip 20 mm | 2.34 / 2.79 / 2.98 | 0.30 / 0.40 / 0.44 |

16 of 18 targets found (the 2 missed SC targets are never inside the center image); all found ones
within 0.65 mm. Yaw median 0.5-0.9 deg, max 1.6 deg. So the 2.3 mm bias was the timing artefact:
**the earlier 0.4 mm figures were measured on mistimed data and are now confirmed on synced data.**
Approach-only is now nearly as good as the longer window, so the estimate can be frozen early.
Still GT-assisted: camera pose from GT, target choice, plane heights. Tip estimation not yet evaluated.

**Plug tip from the image** (`tools/eval_tip.py`, `pose480sync`, per-trial median detected tip
pixel, camera-frame depth assumed constant per plug type): xy error median 0.39 mm SFP (p90 0.6-1.0,
max 1.4), SC 0.5 mm (p90 2.3-2.6, max 4.3; SC tip depth varies ~7 mm between trials). Assuming a
fixed tip would leave about 2.3 mm std (the grasp variation). Tip yaw and tip z not evaluated.

**Target selection.** Nearest-to-gripper picks the right module in only 70% (SFP) / 86% (SC) of
trials, so it is not usable when distractors exist. But the official sample config has ONE NIC
card (the target) or a single SC port per trial, and no distractors. Then: class = plug type; for
SFP, port 0 is the port on the +x side (along the port's link x axis) of the pair (94/94, spacing
23 mm). With distractors a board-localisation step would be needed; not built.

## Ground-truth-free pipeline (built 2026-12-01, offline-tested, not yet run in the sim)

`aic_example_policies/ros/vision_geometry.py` (pure numpy) + `VisionSearchPolicy.py` (ROS; weights
`port_pose.pt` = pose480sync, git-ignored). Inputs: detections, `base_link<-center_camera/optical`
at the image stamp, `gripper/tcp`. Port: ray-plane fusion, constant link height, heading ->
orientation (`port_R0` constant, spread < 0.05 deg), SFP port_0 = +x side of the 23 mm pair; tip:
nominal tip-in-gripper pose with xy from the tip pixel. Estimate frozen at tip 50 mm. Constants from
`tools/calibrate_vision.py`. Offline test on recorded frames, robot TF only
(`tools/eval_vision_pipeline.py`, held-out layouts, no-distractor trials as in the official config):

| | SFP | SC |
|---|---|---|
| right port chosen | 26/26 | 13/16 (3 never in view) |
| port position error median / max | 0.13-0.19 / 0.32 mm | 0.08-0.19 / 1.9 mm |
| yaw median | 0.5-0.9 deg | 0.2-0.6 deg |
| tip xy error (nominal tip: 3.4 mm) | 0.55 / p90 1.2 | 0.6 / p90 5.7 (outliers) |

A constant offset of the fused estimate (SFP 0.8 mm in base y, same on train and held-out) is
calibrated out (`PORT_BIAS_MM`). With distractor cards the target choice is wrong in about half of
trials (no board model); the official config has none. SC tip outliers: the SC plug sits 20-30 mm
off nominal in a few trials (cause not examined).

Next: install, run in the sim with `AIC_VISION_DEBUG_GT=1` (ground_truth:=true, control does not use
GT; errors vs GT are logged at the freeze), then with ground_truth:=false (needs `GT` option in
`sim_loop.sh`, line 35, edit only while no sim_loop is running).

## Contact search (written 2026-12-01, not yet run in the sim)

`ContactSearchPolicy.py`: QualPolicy, plus on a stall (command keeps descending, gripper does not,
gripper >= 12 mm behind the command, tip above seated height) it holds a light press and spirals in
xy (radius 4 mm, pitch 0.8 mm, 4 mm/s), then resumes the descent when the gripper drops 2 mm. The
stall signal was chosen from sweep tip heights (free descent follows the command within about
5-10 mm). Press 20 mm, lateral stiffness 200 and the yaw wiggle (off) are untuned guesses, set by
`AIC_SEARCH_*` env variables. Per-step `control.csv` is logged for tuning (check force, free-motion
lag, whether the tip really slides). A toy model (not physics) only checked the state machine: it
recovered 1-3 mm offsets and gave up at 3.8 and 6 mm.

Tuning round 1 (cfg 1,3,5; press 20, kxy 200, pitch 0.8, 4 mm/s): SFP 1.5 and 2.0 mm inserted
(0/11 without search), SFP 3.0 mm, SFP yaw 6, SFP 0.5 mm (layout also failed in B) and all three SC
trials gave up. Free descent trails the command by only about 1 mm; stall detection fires after
about 1 s. The press of 20 mm gave about 10 N (force coefficient about 500 N/m, not 150), peak load
up to 28 N once (no penalty). A failed search also lowers the score by about 13 points (plug ends
displaced: 25 instead of 38). Gripper follows the spiral at gain 0.7-0.8 in SFP; in SC it seemed to
stick. Round 2: press 8 mm, kxy 500, pitch 0.5 mm, 3 mm/s via env variables (no reinstall).

Tuning round 2 (press 8, kxy 500, pitch 0.5, 3 mm/s; `search_tune2`): 6/9 full insertions. New:
SFP 0.5 and 3.0 mm, SC 2.0 mm. Still failing: SFP yaw 6 deg, SC yaw 3 deg (search is xy only), SC
1.0 mm (gave up; peak load 19 N and the -12 force penalty). Round 3: press 5, yaw wiggle 4 deg,
force back-off at 12 N (`AIC_SEARCH_FORCE_LIMIT_N`, 2 mm per step).

Tuning round 3 (press 5, yaw 4 deg, force limit 12; `search_tune3`): 5/9 full, no force penalty.
SC 2.0 mm regressed: the plug slid in on the chamfer and stopped 5 mm up, below the old SC
re-search height of 6 mm. Yaw wiggle of 4 deg did not fix SFP yaw 6 or SC yaw 3. Fix: re-search
heights now SFP 8 mm, SC 2.5 mm. Full paired run uses press 8, kxy 500, pitch 0.5, 3 mm/s,
yaw 5 deg, force limit 12 N (data `datasets/search`, marks `datasets/search_loop`).

Test, paired with B (same seeded errors), after C. Install both new policy files first.

    container$ tools/sim_loop.sh datasets/configs_sweep datasets/search_loop
    host$      POLICY=SearchPerturbPolicy tools/model_loop.sh datasets/configs_sweep datasets/search_loop datasets/search
    host$      pixi run --manifest-path ~/ws_aic/src/aic/pixi.toml python $PWD/tools/analyze_sweep.py \
                   --sweep-data datasets/search --sweep-marks datasets/search_loop --base-marks datasets/loop

Tune on the first few configs (START resumes) before running all 21. The zero-error runs must also
be checked, since the search must not disturb insertions that already work.

## After the session

- Tolerance comfortably above the fusion error -> build the vision policy (fusion + QualPolicy
  control). Otherwise improve perception first (retrain on clean data, then a crop model; SC first).
- Evaluate the current detector on C (clean, unseen layouts), including tip error under grasp
  variation, to decide how to estimate the tip. `reconstruct_labels.py` must produce `.all.json`
  for the new data first, and its assumptions should be re-checked with jittered grasps.
- Still open: target selection without GT, targets outside the center image (other cameras or a
  search motion), and confirming camera TF with `ground_truth:=false`.
