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

## All approaches we tried

Numbers are from 8-config sets (3 trials each, grasp jitter as in the official eval, no ground truth unless marked). Run-to-run noise on a set mean is up to about 30 points.

### Perception
| Approach | Result |
|---|---|
| YOLO11n-pose, 3 classes (sfp_port, sc_port, plug_tip), CPU, imgsz 480 | **Used.** Fused port error about 0.15 mm (SFP/SC) |
| Multi-frame fusion with clustering and measured constant bias | **Used.** Removes single-frame noise and wrong-port outliers |
| Yaw sweep at the start when no port is visible | **Used.** Not-found trials set c: 3-4 -> 0 |
| Larger input / other image sizes (416, 640, 800) | No gain over 480 |
| v4 detector (fine-tuned on 60 more layouts) | Worse live (set b 216 vs 229, set d 167 vs 220); not used |
| Stereo plug tip (center + left + right camera triangulation) | Offline tip error 1.2 -> 0.7 mm (SC); end to end no reliable gain; option `AIC_STEREO_WEIGHTS` |
| Stereo tip depth (`AIC_STEREO_Z=1`) | Fixed one weak SFP position (4/4), over sets b/c/d SFP 39/48 vs 42/48; inconclusive, off |
| Keep measuring down to 30 / 20 mm (`AIC_FREEZE_MM`) | SC 0/8 both; no gain |
| Relative servoing (tip pixel minus port pixel per frame) | Worse than the frozen estimate (2.2-3.5 mm vs 1.6-1.9 mm); dropped |
| Plug tilt from keypoint axis, stereo axis, torque, crop CNN regressor | Not measurable: axis error 1.4-4.6 deg, torque R2 0.05, CNN = mean baseline with 30 SC grasps |

### Contact search (SC and SFP)
| Approach | Result |
|---|---|
| Stall detection, light press, spiral search, 12 N force back-off, drop detection | **Used.** SFP 85-90 % full |
| Raster rows, swing (lateral), different stiffnesses, harder press (18 mm), no search | SC full 0/8 each |
| Tilt dither +-1.5 deg about x or y, constant +-2 deg tilt, 21-point tilt scan | SC 0/16 |
| Constant pitch correction +-1.7 deg (no GT) | SC 0/15, SFP worse |
| Feedback rocking (hill climb of tilt and xy on the wrist side load) | SC 0/16; the side load is flat (about 12) at every tilt |
| Back off only above 19 N (scoring penalty is above 20 N for more than 1 s) | SC 0/16 |

### Ground-truth ablations (teacher ablations, set b; to find the cause, not usable at eval)
| True quantity given to the policy | SC full |
|---|---|
| port pose only | 0/23 |
| plug tip pose and rotation | 2/8 |
| plug tip position only (nominal rotation) | 0/5 |
| plug rotation (tilt) only | 3/8 |
| plug yaw only / tilt about one axis only | 0/8 each |
| stereo tip + true rotation | 4/8 |
| port and plug tip pose and rotation | 8/8 (mean 270) |

So SC needs the true plug tilt (random per grasp, 1-2.5 deg, an exact linear function of the 6 grasp parameters) **and** an accurate tip position.

### Other findings
- SFP failures (about 16 %) concentrate on the second SFP trial (`sfp_port_1`); one position (rail 4) fails 0/9 and is fixed by the true tip position.
- The center camera sees plug and port together from the start to about 20 mm above the port; below that the plug hides the port front.
- The eval trial limit is 180 s; our SC trials use about 65 s.

## Run
Host side: `tools/host_daemon.sh`; container side: `tools/sim_daemon.sh`; queues are files in `tools/dispatch/` (`STOP` ends the daemons).
Environment knobs are documented at the top of `ContactSearchPolicy.py` and `VisionSearchPolicy.py`; the submission uses the defaults.
