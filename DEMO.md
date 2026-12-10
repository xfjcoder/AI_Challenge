# Demo instructions

Goal: show the ground-truth-free policy running in Gazebo on three trials (SFP, SFP, SC), once with ground truth (teacher)
and once without, then run the submission image like the real evaluation. Slides: see the deck shared with this repo.

## Before you start
- Two terminals: **C** = inside the `aic_eval` container (distrobox), **H** = on the host.
- The weights (`aic_example_policies/aic_example_policies/ros/port_pose.pt`) must exist. They are not in git.
- Copy the policy files into the sim workspace and reinstall, once per change (host):
  ```bash
  cd ~/AI_Challenge
  for f in ContactSearchPolicy.py VisionSearchPolicy.py vision_geometry.py QualPolicy.py; do
    cp aic_example_policies/aic_example_policies/ros/$f ~/ws_aic/src/aic/aic_example_policies/aic_example_policies/ros/$f; done
  cd ~/ws_aic/src/aic && pixi reinstall ros-kilted-aic-example-policies
  ```
- No other sim or `aic_model` process may be running (`pgrep -fa "gz sim|aic_model"` should print nothing).

## Demo 1: with ground truth (teacher)
1. **C**: start the sim with the Gazebo window and ground truth on:
   ```bash
   cd ~/AI_Challenge
   /entrypoint.sh ground_truth:=true gazebo_gui:=true start_aic_engine:=true \
       aic_engine_config_file:=$PWD/configs/example_three_trials.yaml model_discovery_timeout_seconds:=300
   ```
2. **H**: when the log says it waits for `aic_model`, start the policy:
   ```bash
   cd ~/ws_aic/src/aic
   pixi run ros2 run aic_model aic_model --ros-args -p use_sim_time:=true \
       -p policy:=aic_example_policies.ros.ContactSearchPolicy
   ```
3. Watch the three trials (about 10 minutes). Expected scores: 75, 75, 75, total about 280.

## Demo 2: without ground truth (what we submit)
1. Stop both (Ctrl-C), wait until `pgrep -fa "gz sim|aic_model"` prints nothing.
2. **C**: same command with `ground_truth:=false`.
3. **H**: same command with `policy:=aic_example_policies.ros.VisionSearchPolicy`.
4. Expected: SFP 75 and 75, SC about 40 (partial insertion), total about 240. The SC plug goes into the port mouth and stalls.
   Point out: the search wiggle at the port, the force back-off, and that no ground-truth topic is used.

## Demo 3: the submission image
On the host (not in the container), from the repo root:
```bash
docker compose -f docker/docker-compose.yaml build model      # needs the .pt weights on disk
docker compose -f docker/docker-compose.yaml up               # eval + model, ground_truth:=false
docker compose -f docker/docker-compose.nogpu.yaml up         # if there is no NVIDIA GPU
```
The score appears in the eval container log and in `~/aic_results/scoring.yaml`.
Tear down with `docker compose -f docker/docker-compose.yaml down`.

## Talking points
1. The official eval uses `ground_truth:=false`; the teacher is only for measuring.
2. Pipeline: detect (YOLO) -> fuse over frames (0.15 mm) -> approach and freeze -> stall, press, spiral search.
3. Results: SFP 85 to 90 % full, SC about 40 points (no full SC insertion in about 270 trials).
4. Why SC fails: it needs the true plug tilt (1 to 2.5 deg, random grasp), which cameras and force readings cannot measure
   (ablations table in `SOLUTION.md`).
5. Everything we tried is listed in `SOLUTION.md`; queue files in `tools/dispatch/` reproduce each experiment.

## If something goes wrong
- `aic_model` not found by the engine: the model must start after the engine prints it is waiting (30 s discover limit in the real eval).
- Sim hangs or stale processes: stop everything, `pkill -f "gz sim"` inside the container, start again.
- `no known GPU vendor found` from docker: use `docker/docker-compose.nogpu.yaml`.
- Disk full: the engine writes 1 to 2 GB per trial to `~/aic_results`; delete old `bag_*` folders.
