# Ground-truth-free cable insertion (SFP / SC)

Policy: `aic_example_policies.ros.VisionSearchPolicy` (no ground truth, camera + robot TF + wrist force only).
Submission image: `docker/vision_search/` (see `docker/docker-compose.yaml`; `docker-compose.nogpu.yaml` for machines without an NVIDIA GPU).

## How it works
1. **Detect** (`port_pose.pt`, YOLO11n-pose, CPU): sfp_port, sc_port and plug_tip with two keypoints each (entrance and +20 mm / +15 mm along x).
2. **Fuse** (`vision_geometry.py`, `PortTracker`): back-project entrances onto the known entrance height, cluster over frames,
   subtract the measured constant bias. Port error about 0.15 mm; yaw scan at the start if the port is out of view.
3. **Approach** (`QualPolicy` motion), estimate frozen at 50 mm tip height, open-loop descent.
4. **Contact search** (`ContactSearchPolicy`): detect the stall, press lightly, spiral search, force back-off below the 20 N penalty
   threshold, drop detection.

## Results (no ground truth, 8-config sets, grasp jitter as in the official eval)
- SFP: about 85-90 % full insertions (75 points).  SC: about 40 points (partial insertion), **no full SC insertion**.
- SC root cause: the plug tilt of 1-2.5 deg (random grasp roll/pitch) plus tip position accuracy. With the true plug tilt and tip pose
  SC reaches 8/8; the tilt cannot be measured from the cameras or the wrist force/torque (offline checks, tilt regressor, feedback rocking).

## Experiments (all queues in `tools/dispatch/`, analysis tools in `tools/`)
- Detector variants, stereo (center + side camera) tip, tip depth, freeze height: no reliable gain.
- SC search variants (spiral, raster, swing, tilt dither, 21-point tilt scan, feedback rocking, harder press, 19 N limit): SC full 0.
- Ground-truth ablations (`AIC_VISION_ABLATE`) located the SC cause; one weak SFP position needs the true tip position.
- Plug rotation in the gripper is an exact linear function of the 6 random grasp parameters (`tools/tilt_labels.py`).

## Run
Host side: `tools/host_daemon.sh`; container side: `tools/sim_daemon.sh`; queues are files in `tools/dispatch/` (`STOP` ends the daemons).
Environment knobs are documented at the top of `ContactSearchPolicy.py` and `VisionSearchPolicy.py`; the submission uses the defaults.
