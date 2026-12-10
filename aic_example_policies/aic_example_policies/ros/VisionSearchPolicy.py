"""Insertion without ground truth: detector + robot TF only, then QualPolicy's descent with the
contact search of ContactSearchPolicy.

What replaces the ground-truth frames of QualPolicy:
  * port pose: fused detections of the target port (vision_geometry.PortTracker), the port link
    height is constant per port type, the orientation follows from the estimated heading
  * plug tip pose: gripper/tcp (robot TF) times a nominal tip-in-gripper pose whose xy comes from
    the detected tip pixel (vision_geometry.tip_in_tcp)
Only these frames are read: base_link <- center_camera/optical, base_link <- gripper/tcp.

The estimate is refined while the arm approaches and frozen when the tip is FREEZE_HEIGHT above the
port; the contact search absorbs what is left. With AIC_VISION_DEBUG_GT=1 (ground_truth:=true runs
only) the estimate is compared with the ground-truth frames and the errors are logged; the control
never uses them.

Env: AIC_YOLO_WEIGHTS (default port_pose.pt next to this file), plus the AIC_SEARCH_* settings of
ContactSearchPolicy.
"""

import math
import os

import numpy as np
import cv2
from geometry_msgs.msg import Point, Pose, Quaternion, Transform, Vector3
from rclpy.time import Time
from tf2_ros import TransformException
from transforms3d.quaternions import mat2quat
from ultralytics import YOLO

from aic_example_policies.ros import vision_geometry as vg
from aic_example_policies.ros.ContactSearchPolicy import ContactSearchPolicy

CAMERA = "center_camera/optical"
TCP = "gripper/tcp"
FREEZE_HEIGHT = 1e-3 * float(os.environ.get("AIC_FREEZE_MM", "50"))  # m, tip above port link origin
MIN_FRAMES_BEFORE_MOVING = 1.0  # s, stand still and look first
MAX_LOOK_SEC = 20.0
# No port seen after SCAN_AFTER_SEC: slide the gripper sideways (base y, +12 then -12 cm, 3 cm/s) to look at the rest of
# the board. The board may sit anywhere in a band about 24 cm wide (y -0.22..0.02), the start view only
# covers its near part (ports out of view had base y 0.42-0.47, found ones 0.09-0.37). Rising does not help.
SCAN_AFTER_SEC = 3.0
SCAN_MAX = 0.12  # m
SCAN_STEP = 0.0015  # m per 0.05 s (3 cm/s)
DETECT_PERIOD_SEC = 0.2
# AIC_SCAN_MODE=yaw (default): turn the tool about the vertical axis in place, +YAW_SWEEP_DEG then to -YAW_SWEEP_DEG
# (the wrist camera swings over the board, nothing is dragged), back to the start orientation once a port is found;
# AIC_SCAN_MODE=slide: the older sideways slide of the whole arm
TIP_LOG = os.environ.get("AIC_TIP_LOG", "0") == "1"
TIP_LOG_PERIOD_SEC = 1.0  # after the freeze: one detection per second, only for the log
SCAN_MODE = os.environ.get("AIC_SCAN_MODE", "yaw")
YAW_SWEEP_DEG, YAW_RATE_DEG_S = 40.0, 15.0
STABLE_N, STABLE_XY_M, STABLE_HEADING_DEG, STABLE_GIVE_UP_SEC = 5, 0.001, 1.5, 9.0
IMGSZ, CONF = 480, 0.25


def to_msg(m):
    q = mat2quat(m[:3, :3])
    return Transform(translation=Vector3(x=float(m[0, 3]), y=float(m[1, 3]), z=float(m[2, 3])),
                     rotation=Quaternion(w=float(q[0]), x=float(q[1]), y=float(q[2]), z=float(q[3])))


def to_mat(t):
    return vg.transform([t.translation.x, t.translation.y, t.translation.z],
                        [t.rotation.w, t.rotation.x, t.rotation.y, t.rotation.z])


class VisionSearchPolicy(ContactSearchPolicy):
    def __init__(self, parent_node):
        super().__init__(parent_node)
        weights = os.environ.get("AIC_YOLO_WEIGHTS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "port_pose.pt"))
        self._model = YOLO(weights)
        self._debug_gt = os.environ.get("AIC_VISION_DEBUG_GT") == "1"
        # AIC_STEREO_WEIGHTS: detector for the plug tip in all three wrist cameras; the tip is triangulated
        # (center + left + right rays) instead of intersected with a nominal depth. Ports still use the center detector.
        sw = os.environ.get("AIC_STEREO_WEIGHTS", "")
        self._side_model = YOLO(sw) if sw else None
        self._stereo_z = os.environ.get("AIC_STEREO_Z", "0") == "1"
        # constant correction of the nominal plug tilt: rotation of the tip about the port link y (PITCH) / x (ROLL) axis, deg
        self._tip_pitch = math.radians(float(os.environ.get("AIC_TIP_PITCH_DEG", "0")))
        self._tip_roll = math.radians(float(os.environ.get("AIC_TIP_ROLL_DEG", "0")))
        # experiments only (ground_truth:=true): tip_gt = true plug tip pose, tip_rot_gt = vision position + true rotation
        self._ablate = set(x for x in os.environ.get("AIC_VISION_ABLATE", "").split(",") if x)  # comma list
        self.get_logger().info(f"VisionSearchPolicy: weights {weights}")

    def _lookup(self, target, source, when=None):
        return self._parent_node._tf_buffer.lookup_transform(target, source, Time() if when is None else when).transform

    # ---- perception ------------------------------------------------------------------------
    def _reset(self, task):
        self._typ = task.plug_type.lower()
        self._port_name = task.port_name
        self._port = vg.PortTracker(self._typ)
        self._tip = vg.TipTracker()
        self._frozen = False
        self._last_stamp, self._last_det_t = None, -1e9
        self._ref_xy = None
        self._n_frames = 0
        self._last_log_t = -1e9
        self._port_tf = None
        self._tip3d = []  # triangulated tip in gripper/tcp, one per frame

    def _detect_tip(self, model, image):
        rgb = np.frombuffer(image.data, dtype=np.uint8).reshape(image.height, image.width, 3)
        r = model.predict(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), imgsz=IMGSZ, conf=CONF, device="cpu", verbose=False)[0]
        best = None
        for c, cf, k in zip(r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.keypoints.xy.cpu().numpy()):
            if int(c) == vg.TIP_CLASS and (best is None or cf > best[0]):
                best = (float(cf), k.reshape(-1)[:2])
        return None if best is None else best[1]

    def _stereo_tip(self, obs, Tc, center_px, stamp):
        """Tip point in gripper/tcp from the rays of the three cameras (None if a camera misses it)."""
        pts = [(Tc, center_px)]
        for side in ("left", "right"):
            img = getattr(obs, f"{side}_image")
            px = self._detect_tip(self._side_model, img)
            if px is None:
                return None
            pts.append((to_mat(self._lookup("base_link", f"{side}_camera/optical", Time.from_msg(img.header.stamp))), px))
        A, b = np.zeros((3, 3)), np.zeros(3)
        for T, px in pts:
            o = T[:3, 3]
            d = T[:3, :3] @ np.array([(px[0] - vg.CX) / vg.FX, (px[1] - vg.CY) / vg.FX, 1.0])
            d /= np.linalg.norm(d)
            P = np.eye(3) - np.outer(d, d)
            A += P
            b += P @ o
        x = np.linalg.solve(A, b)
        return (np.linalg.inv(to_mat(self._lookup("base_link", TCP, stamp))) @ np.append(x, 1.0))[:3]

    def _detect(self, image):
        rgb = np.frombuffer(image.data, dtype=np.uint8).reshape(image.height, image.width, 3)
        r = self._model.predict(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), imgsz=IMGSZ, conf=CONF, device="cpu", verbose=False)[0]
        cls, conf = r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()
        k = r.keypoints.xy.cpu().numpy()
        return [[int(cls[j]), float(conf[j]), *map(float, k[j].reshape(-1))] for j in range(len(cls))]

    def _snap(self, get_observation, label):
        """Save the center camera image (diagnosis of trials that fail at the start); never affects control."""
        d = os.environ.get("AIC_DATASET_DIR")
        if not d:
            return
        try:
            im = get_observation().center_image
            rgb = np.frombuffer(im.data, dtype=np.uint8).reshape(im.height, im.width, 3)
            os.makedirs(os.path.join(d, "snaps"), exist_ok=True)
            cv2.imwrite(os.path.join(d, "snaps", f"{os.environ.get('AIC_RUN_TAG', 'cfg')}_{self._port_name}_{label}_{int(self._now())}.png"),
                        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        except Exception as e:
            self.get_logger().debug(f"snapshot skipped: {e}")

    def _tip_height(self):
        T = to_mat(self._lookup("base_link", TCP))
        tip = T @ vg.tip_in_tcp(self._typ, np.eye(4), T, None, use_pixel=False)
        return tip[2, 3] - vg.Z_LINK[self._typ]

    def _log_tip(self, dets):
        """AIC_TIP_LOG=1: log the detected tip pixel (jump = plug moved in the gripper) with the tip height; log only."""
        tips = [d for d in dets if d[0] == vg.TIP_CLASS]
        try:
            h = 1e3 * self._tip_height()
        except TransformException:
            h = float("nan")
        if tips:
            d = max(tips, key=lambda d: d[1])
            self.get_logger().info(f"tip px {d[2]:.1f} {d[3]:.1f} conf {d[1]:.2f} height {h:.1f} mm")
        else:
            self.get_logger().info(f"tip px none height {h:.1f} mm")

    def _tick(self, get_observation):
        now = self._now()
        if self._frozen:
            if TIP_LOG and now - self._last_log_t >= TIP_LOG_PERIOD_SEC:
                self._last_log_t = now
                try:
                    self._log_tip(self._detect(get_observation().center_image))
                except Exception as e:
                    self.get_logger().debug(f"tip log skipped: {e}")
            return
        if now - self._last_det_t < DETECT_PERIOD_SEC:
            return
        try:
            obs = get_observation()
            stamp = Time.from_msg(obs.center_image.header.stamp)
            if self._last_stamp is not None and stamp.nanoseconds == self._last_stamp:
                return
            Tc = to_mat(self._lookup("base_link", CAMERA, stamp))
            self._last_stamp, self._last_det_t = stamp.nanoseconds, now
            dets = self._detect(obs.center_image)
        except Exception as e:  # no image yet, or TF has not reached the image time
            self.get_logger().debug(f"perception skipped: {e}")
            return
        if self._ref_xy is None:
            self._ref_xy = vg.ray_plane(Tc, (vg.CX, vg.CY), vg.Z_ENTRANCE[self._typ])[:2]
        self._port.add(self._n_frames, Tc, dets)
        self._tip.add(dets)
        if self._side_model is not None:
            try:
                tips = [d for d in dets if d[0] == vg.TIP_CLASS]
                if tips:
                    cpx = max(tips, key=lambda d: d[1])[2:4]
                    p3 = self._stereo_tip(obs, Tc, cpx, stamp)
                    if p3 is not None:
                        self._tip3d.append(p3)
            except Exception as e:
                self.get_logger().debug(f"stereo tip skipped: {e}")
        if TIP_LOG:
            self._last_log_t = now
            self._log_tip(dets)
        self._n_frames += 1
        try:
            if self._tip_height() < FREEZE_HEIGHT and self._n_frames >= 10:
                self._freeze()
        except TransformException:
            pass

    def _freeze(self):
        self._frozen = True
        self._port_tf = None
        if self._side_model is not None:
            try:
                t0 = vg.tip_in_tcp(self._typ, to_mat(self._lookup(TCP, CAMERA)), np.eye(4), self._tip.pixel())[:2, 3]
                t1 = self._tip_tcp()[:2, 3]
                self.get_logger().info(f"VisionSearchPolicy: stereo tip frames {len(self._tip3d)}, shift vs center-only "
                                       f"({1e3 * (t1[0] - t0[0]):+.2f}, {1e3 * (t1[1] - t0[1]):+.2f}) mm")
            except Exception as e:
                self.get_logger().info(f"stereo tip log failed: {e}")
        est = self._port.target(self._port_name, self._ref_xy)
        self.get_logger().info(f"VisionSearchPolicy: estimate frozen after {self._n_frames} frames: {est}")
        if self._debug_gt and est is not None:
            self._log_gt_error(est)

    def _log_gt_error(self, est):
        try:
            p = to_mat(self._lookup("base_link", self._gt_frames[0]))
            err = 1e3 * (est[0] - p[:2, 3])
            yaw = np.degrees(vg.wrap(est[1] - np.arctan2(p[1, 0], p[0, 0])))
            tip_gt = np.linalg.inv(to_mat(self._lookup("base_link", TCP))) @ to_mat(self._lookup("base_link", self._gt_frames[1]))
            tip_est = self._tip_tcp()
            self.get_logger().info(
                f"VisionSearchPolicy DEBUG vs GT: port error ({err[0]:+.2f}, {err[1]:+.2f}) mm, yaw {yaw:+.2f} deg; "
                f"tip-in-gripper error ({1e3 * (tip_est[0, 3] - tip_gt[0, 3]):+.2f}, {1e3 * (tip_est[1, 3] - tip_gt[1, 3]):+.2f}, "
                f"{1e3 * (tip_est[2, 3] - tip_gt[2, 3]):+.2f}) mm")
        except Exception as e:
            self.get_logger().info(f"VisionSearchPolicy DEBUG vs GT failed: {e}")

    def _on_blocked(self, frames):
        """ground_truth:=true diagnostics: true plug pose in the port frame when the plug stops at the face."""
        if not self._debug_gt:
            return
        try:
            P, Tp = to_mat(self._lookup("base_link", frames[0])), to_mat(self._lookup("base_link", frames[1]))
            rel = np.linalg.inv(P) @ Tp
            R = rel[:3, :3]
            roll, pitch = math.degrees(math.atan2(R[2, 1], R[2, 2])), math.degrees(-math.asin(max(-1.0, min(1.0, R[2, 0]))))
            yaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, R[2, 2]))))
            self.get_logger().info(
                f"VisionSearchPolicy DEBUG at block: plug tip in port frame x {1e3 * rel[0, 3]:+.2f} y {1e3 * rel[1, 3]:+.2f} "
                f"z {1e3 * rel[2, 3]:+.2f} mm, roll {roll:+.2f} pitch {pitch:+.2f} yaw {yaw:+.2f} deg, tilt {tilt:.2f} deg")
        except Exception as e:
            self.get_logger().info(f"VisionSearchPolicy DEBUG at block failed: {e}")

    def _tip_tcp(self):
        cam_in_tcp = to_mat(self._lookup(TCP, CAMERA))  # constant; one lookup avoids a time skew
        t = vg.tip_in_tcp(self._typ, cam_in_tcp, np.eye(4), self._tip.pixel())
        if self._side_model is not None and len(self._tip3d) >= 3:
            a = np.array(self._tip3d)
            m = np.median(a, axis=0)
            keep = np.linalg.norm(a - m, axis=1) < 0.004
            if keep.sum() >= 3:
                c = a[keep].mean(axis=0)
                if np.linalg.norm(c[:2] - t[:2, 3]) < 0.006:  # sanity: must agree with the center-only tip
                    t[:2, 3] = c[:2]
                    if self._stereo_z:
                        t[2, 3] = c[2]
        return t

    # ---- hooks of ContactSearchPolicy -------------------------------------------------------
    def _prepare(self, task, frames, get_observation, move_robot):
        self._reset(task)
        self._gt_frames = frames  # only used by the debug comparison
        if not (self._wait_for_tf("base_link", CAMERA) and self._wait_for_tf("base_link", TCP)):
            self.get_logger().error("VisionSearchPolicy: camera or gripper transform missing")
            return False
        start = self._now()
        self._snap(get_observation, "start")
        shift, angle, hold = 0.0, 0.0, to_mat(self._lookup("base_link", TCP))
        recent, seen = [], -1
        while True:
            self._tick(get_observation)
            waited = self._now() - start
            est = self._port.target(self._port_name, self._ref_xy)
            if est is not None and self._n_frames != seen:  # new frame: keep the last estimates to check they agree
                seen = self._n_frames
                recent = (recent + [est])[-STABLE_N:]
            # start moving once the estimate is stable (a first estimate from 5 frames was off by 90 deg once);
            # after STABLE_GIVE_UP_SEC accept whatever there is
            ready = waited >= MIN_FRAMES_BEFORE_MOVING and est is not None and (self._stable(recent) or waited > STABLE_GIVE_UP_SEC)
            if SCAN_MODE == "yaw":
                step = math.radians(YAW_RATE_DEG_S) * 0.05
                if ready and abs(angle) > 1e-9:  # found: back to the start orientation before the descent
                    angle = math.copysign(max(abs(angle) - step, 0.0), angle)
                    self._yaw_pose(move_robot, hold, angle)
                elif ready:
                    break
                elif est is None and waited > SCAN_AFTER_SEC and shift < 3 * math.radians(YAW_SWEEP_DEG):
                    m = math.radians(YAW_SWEEP_DEG)
                    shift += step
                    angle = shift if shift <= m else 2 * m - shift
                    self._yaw_pose(move_robot, hold, angle)
            else:
                if ready:
                    break
                if est is None and waited > SCAN_AFTER_SEC and shift < 3 * SCAN_MAX:  # only while nothing is detected
                    shift = self._scan(move_robot, hold, shift)
            if waited > MAX_LOOK_SEC:
                self._snap(get_observation, "notfound")
                self.get_logger().error(f"VisionSearchPolicy: target port not found after {waited:.1f} s "
                                        f"({self._n_frames} frames, {len(self._port.clusters)} clusters)")
                return False
            self.sleep_for(0.05)
        est = self._port.target(self._port_name, self._ref_xy)
        self.get_logger().info(f"VisionSearchPolicy: first estimate {est} from {self._n_frames} frames")
        return True

    @staticmethod
    def _stable(recent):
        if len(recent) < STABLE_N:
            return False
        xy = np.array([e[0] for e in recent])
        dh = [abs(vg.wrap(e[1] - recent[-1][1])) for e in recent]
        return float(np.ptp(xy, axis=0).max()) < STABLE_XY_M and math.degrees(max(dh)) < STABLE_HEADING_DEG

    def _yaw_pose(self, move_robot, hold, angle):
        """Hold the position of `hold`, turn the tool by `angle` about the base z axis."""
        R = vg.rz(angle) @ hold[:3, :3]
        q = mat2quat(R)
        pose = Pose(position=Point(x=float(hold[0, 3]), y=float(hold[1, 3]), z=float(hold[2, 3])),
                    orientation=Quaternion(w=float(q[0]), x=float(q[1]), y=float(q[2]), z=float(q[3])))
        self.set_pose_target(move_robot, pose, stiffness=[100] * 6)

    def _scan(self, move_robot, hold, travelled):
        """Nothing detected yet: slide the gripper along base y at constant height and orientation, first
        +SCAN_MAX, then through the start to -SCAN_MAX (set c: SFP ports out of view at base y -19 cm)."""
        travelled += SCAN_STEP
        shift = travelled if travelled <= SCAN_MAX else 2 * SCAN_MAX - travelled
        q = mat2quat(hold[:3, :3])
        pose = Pose(position=Point(x=float(hold[0, 3]), y=float(hold[1, 3] + shift), z=float(hold[2, 3])),
                    orientation=Quaternion(w=float(q[0]), x=float(q[1]), y=float(q[2]), z=float(q[3])))
        self.set_pose_target(move_robot, pose, stiffness=[100] * 6)
        return travelled

    def _transforms(self, frames):
        est = self._port.target(self._port_name, self._ref_xy)
        if est is None:
            raise TransformException("no port estimate")
        xy, heading, _ = est
        port = np.eye(4)
        port[:3, :3] = vg.port_link_rotation(self._typ, heading)
        port[:3, 3] = [xy[0], xy[1], vg.Z_LINK[self._typ]]
        if self._ablate & {"port_gt", "port_xy_gt", "port_yaw_gt"}:  # experiments only (ground_truth:=true)
            g = to_mat(self._lookup("base_link", frames[0]))
            if self._ablate & {"port_gt", "port_xy_gt"}:
                port[:3, 3] = g[:3, 3]
            if self._ablate & {"port_gt", "port_yaw_gt"}:
                port[:3, :3] = g[:3, :3]
        tcp = self._lookup("base_link", TCP)
        tip = to_mat(tcp) @ self._tip_tcp()
        if self._tip_pitch or self._tip_roll:
            Rp = port[:3, :3]
            c, s_ = math.cos(self._tip_pitch), math.sin(self._tip_pitch)
            Ry = np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]])
            c, s_ = math.cos(self._tip_roll), math.sin(self._tip_roll)
            Rx = np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]])
            tip[:3, :3] = Rp @ Rx @ Ry @ Rp.T @ tip[:3, :3]
        if self._ablate:
            gt = to_mat(self._lookup("base_link", frames[1]))
            if "tip_gt" in self._ablate:
                tip = gt
            elif "tip_rot_gt" in self._ablate:
                tip[:3, :3] = gt[:3, :3]
            elif "tip_pos_gt" in self._ablate:  # true tip position, nominal rotation
                tip[:3, 3] = gt[:3, 3]
            elif "tip_z_gt" in self._ablate:  # true tip height only
                tip[2, 3] = gt[2, 3]
            elif self._ablate & {"tip_roll_gt", "tip_pitch_gt"}:
                # true tilt about only the port x axis (roll) or y axis (pitch): the other tilt and the yaw stay nominal
                Rp = port[:3, :3]
                rel = Rp.T @ gt[:3, :3] @ tip[:3, :3].T @ Rp  # true-vs-nominal rotation error in the port frame
                roll_e = math.atan2(rel[2, 1], rel[2, 2])
                pitch_e = -math.asin(max(-1.0, min(1.0, rel[2, 0])))
                if "tip_roll_gt" in self._ablate:
                    c, s_ = math.cos(roll_e), math.sin(roll_e)
                    C = np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]])
                else:
                    c, s_ = math.cos(pitch_e), math.sin(pitch_e)
                    C = np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]])
                tip[:3, :3] = Rp @ C @ Rp.T @ tip[:3, :3]
            elif self._ablate & {"tip_yaw_gt", "tip_tilt_gt"}:
                # split the rotation error D = R_true R_nominal^T into a yaw about base z and a remaining tilt
                D = gt[:3, :3] @ tip[:3, :3].T
                yaw = math.atan2(D[1, 0], D[0, 0])
                Dz = vg.rz(yaw)
                tip[:3, :3] = (Dz if "tip_yaw_gt" in self._ablate else Dz.T @ D) @ tip[:3, :3]
        return [to_msg(port), to_msg(tip), tcp]
