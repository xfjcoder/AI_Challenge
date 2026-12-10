"""QualPolicy plus a contact search: when the plug stops on the port face, hold a light press and
move it in an outward spiral until it drops in, then finish the descent.

Signals used by the search itself need no ground truth: the gripper pose (robot TF) and the
commanded pose. The port pose and plug tip still come from the same TF frames as in QualPolicy.

Stall (plug blocked): over STALL_WINDOW_SEC the command went down by STALL_CMD_DROP or more but
the gripper by less than STALL_TCP_DROP, the gripper is STALL_MIN_LAG above the command (rules out
the start of the descent, where the arm has not caught up yet), and the tip is above the seated
height.
Drop (found the hole): the gripper falls DROP_DEPTH below where it was blocked.

Tunables (env, for sim experiments): AIC_SEARCH_PRESS_MM (how far below the blocked height the
command is held), AIC_SEARCH_KXY (lateral stiffness while searching), AIC_SEARCH_RADIUS_MM,
AIC_SEARCH_PITCH_MM, AIC_SEARCH_SPEED_MMS, AIC_SEARCH_BUDGET_SEC, AIC_SEARCH_FORCE_LIMIT_N, AIC_SEARCH_YAW_DEG (yaw
wiggle amplitude, 0 = off).

If the trial directory is known (recording subclasses), every control step is written to
<trial dir>/control.csv for tuning.
"""

import collections
import math
import os

from tf2_ros import TransformException
from rclpy.time import Time
from transforms3d._gohlketransforms import quaternion_multiply
from geometry_msgs.msg import Quaternion

from aic_example_policies.ros.QualPolicy import QualPolicy

Z_START, Z_END, Z_STEP, DT = 0.20, -0.015, 0.0005, 0.05
STIFF_DESCENT = [100.0, 100.0, 150.0, 50.0, 50.0, 50.0]
STALL_WINDOW_SEC = 1.0
STALL_CMD_DROP = 0.006
STALL_TCP_DROP = 0.0015
STALL_MIN_LAG = 0.012  # free descent trails the command by about 5-10 mm
DROP_DEPTH = 0.002
RESUME_LEAD = 0.008  # after a drop, restart the command this far below the tip
# Search only while the tip is this far above the port link origin. A seated plug also stalls
# (measured: blocked SFP 45.7 mm, seated -1 mm; blocked SC 13.5 mm, seated 0 mm).
MIN_BLOCKED_HEIGHT = {"sfp": 0.008, "sc": 0.0025}
FORCE_LIMIT_N = 12.0  # default; back the press off above this (scoring penalises > 20 N for > 1 s)
FORCE_BACKOFF = 0.002  # per control step while above the limit
YAW_PERIOD_SEC = 2.0
MAX_SEARCH_STEP_SEC = 0.2  # a slow control step must not make the spiral jump


# a stall higher than this above the port is not contact with the port (seen: arm stuck at 25 cm, spiral in the air)
MAX_BLOCKED_HEIGHT = 0.10


def _raster_point(walked, half, row):
    """Point (x, y) after walking `walked` m along the raster path and whether the path is finished.
    Rows run along y between -half and +half, row k at x = k*row, centre row first, then +1, -1, +2, -2..."""
    n = int(half / row + 1e-9)
    ks = [0] + [v for k in range(1, n + 1) for v in (k, -k)]
    pts, up = [(0.0, 0.0), (0.0, half), (0.0, -half)], False
    for k in ks[1:]:
        pts.append((k * row, -half if not up else half))
        pts.append((k * row, half if not up else -half))
        up = not up
    for a, b in zip(pts, pts[1:]):
        seg = math.dist(a, b)
        if walked <= seg:
            f = walked / seg if seg > 0 else 0.0
            return a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), False
        walked -= seg
    return pts[-1][0], pts[-1][1], True


def _env(name, default):
    return float(os.environ.get(name, default))


class ContactSearchPolicy(QualPolicy):
    def __init__(self, parent_node):
        super().__init__(parent_node)
        self._press = 1e-3 * _env("AIC_SEARCH_PRESS_MM", 20.0)
        self._kxy = _env("AIC_SEARCH_KXY", 200.0)
        self._radius = 1e-3 * _env("AIC_SEARCH_RADIUS_MM", 4.0)
        self._pitch = 1e-3 * _env("AIC_SEARCH_PITCH_MM", 0.8)
        self._speed = 1e-3 * _env("AIC_SEARCH_SPEED_MMS", 4.0)
        self._krot = _env("AIC_SEARCH_KROT", STIFF_DESCENT[3])  # tilt stiffness while searching: low lets the plug self-align
        self._budget = _env("AIC_SEARCH_BUDGET_SEC", 45.0)
        self._force_limit = _env("AIC_SEARCH_FORCE_LIMIT_N", FORCE_LIMIT_N)
        self._base = (self._press * 1e3, self._budget, self._force_limit)
        self._yaw_amp = math.radians(_env("AIC_SEARCH_YAW_DEG", 0.0))
        # yaw-first: for this long after the plug stops, only sweep the yaw at the planned xy, then spiral
        # AIC_SEARCH_MODE=raster: straight rows along base y (SC: the two ferrules lie along y), row spacing
        # AIC_SEARCH_ROW_MM, length +-radius, centre row first; default spiral
        self._mode = os.environ.get("AIC_SEARCH_MODE", "spiral")
        self._row = 1e-3 * _env("AIC_SEARCH_ROW_MM", 1.0)
        # AIC_SEARCH_MODE=swing: lateral swing across the port (along the port link y axis rotated by AIC_SWING_DIR_DEG),
        # amplitude AIC_SWING_AMP_MM at AIC_SWING_HZ, plus a slow perpendicular drift AIC_SWING_PERP_MM (period 20 s)
        self._swing_amp = 1e-3 * _env("AIC_SWING_AMP_MM", 3.0)
        self._swing_hz = _env("AIC_SWING_HZ", 0.5)
        self._swing_perp = 1e-3 * _env("AIC_SWING_PERP_MM", 1.5)
        self._swing_dir = math.radians(_env("AIC_SWING_DIR_DEG", 90.0))
        # AIC_SEARCH_MODE=dither: no lateral motion; tilt the tool about a horizontal axis (AIC_TILT_AXIS_DEG from the port
        # link x axis) by AIC_TILT_DEG (constant) + AIC_DITHER_DEG * sin(2 pi AIC_DITHER_HZ t)
        self._tilt = math.radians(_env("AIC_TILT_DEG", 0.0))
        self._dither = math.radians(_env("AIC_DITHER_DEG", 1.5))
        self._dither_hz = _env("AIC_DITHER_HZ", 1.0)
        self._tilt_axis = math.radians(_env("AIC_TILT_AXIS_DEG", 90.0))
        # AIC_SEARCH_MODE=tiltscan: hold the tip position and step the tool tilt through a grid (tilt about the port x / y
        # axis, AIC_TILT_SPACING_DEG apart, up to AIC_TILT_RADIUS_DEG, nearest to the nominal first), AIC_TILT_STEP_SEC each;
        # the pivot is the plug tip. The usual drop detection ends the search when the plug goes in.
        sp, rad = _env("AIC_TILT_SPACING_DEG", 1.5), _env("AIC_TILT_RADIUS_DEG", 3.0)
        n = int(rad / sp + 1e-6)
        self._tilt_grid = sorted(((i * sp, j * sp) for i in range(-n, n + 1) for j in range(-n, n + 1)
                                  if math.hypot(i, j) * sp <= rad + 1e-6), key=lambda t: (math.hypot(*t), math.atan2(t[1], t[0])))
        self._tilt_step = _env("AIC_TILT_STEP_SEC", 3.0)
        self._ft_log = os.environ.get("AIC_FT_LOG", "0") == "1"
        # AIC_SEARCH_MODE=feel: coordinate hill climb on the wrist wrench. Coordinates: tilt about the port x / y axis and
        # lateral x / y of the tip. Each is probed +- (AIC_FEEL_STEP_SEC per probe, last 40% averaged); the setting with the
        # lowest side load J = |f_xy| + AIC_FEEL_TW * |torque_xy| is kept. Steps shrink x0.75 after each full cycle.
        self._feel_tilt = math.radians(_env("AIC_FEEL_TILT_DEG", 0.6))
        self._feel_xy = 1e-3 * _env("AIC_FEEL_XY_MM", 0.5)
        self._feel_step = _env("AIC_FEEL_STEP_SEC", 0.9)
        self._feel_tw = _env("AIC_FEEL_TW", 20.0)
        self._feel = None
        # AIC_SEARCH_MODE=square (experiment): land AIC_SQUARE_MM beside the port mouth (direction AIC_SQUARE_DIR_DEG from the
        # port x axis) on the flat housing face, press with a soft wrist (AIC_SQUARE_KROT) for AIC_SQUARE_HOLD_SEC so the plug
        # squares itself, log the true plug tilt (needs AIC_VISION_DEBUG_GT=1), then hold that tool orientation and slide to the mouth.
        self._sq_mm = 1e-3 * _env("AIC_SQUARE_MM", 5.0)
        self._sq_dir = math.radians(_env("AIC_SQUARE_DIR_DEG", 0.0))
        self._sq_krot = _env("AIC_SQUARE_KROT", 5.0)
        self._sq_hold = _env("AIC_SQUARE_HOLD_SEC", 3.0)
        self._sq_speed = 1e-3 * _env("AIC_SQUARE_SPEED_MMS", 1.0)
        self._ft_last = 0.0
        self._yawfirst = _env("AIC_SEARCH_YAWFIRST_SEC", 0.0)
        self._yaw_period = _env("AIC_SEARCH_YAW_PERIOD_SEC", YAW_PERIOD_SEC)
        self.get_logger().info(
            f"ContactSearchPolicy: press {self._press * 1e3:.1f} mm, kxy {self._kxy:.0f}, radius "
            f"{self._radius * 1e3:.1f} mm, pitch {self._pitch * 1e3:.1f} mm, speed "
            f"{self._speed * 1e3:.1f} mm/s, budget {self._budget:.0f} s, yaw {math.degrees(self._yaw_amp):.1f} deg"
        )

    def _now(self):
        return self.time_now().nanoseconds * 1e-9

    def _transforms(self, frames):
        return [self._parent_node._tf_buffer.lookup_transform("base_link", f, Time()).transform for f in frames]

    # Hooks for subclasses that replace the ground-truth port and plug poses (VisionSearchPolicy).
    def _prepare(self, task, frames, get_observation, move_robot):
        """Called once before the approach; False aborts the trial."""
        return self._wait_for_tf("base_link", frames[0]) and self._wait_for_tf("base_link", frames[1])

    def _tick(self, get_observation):
        """Called every control step before the transforms are read."""

    def _on_blocked(self, frames):
        """Hook for diagnostics when the plug stops at the port face (default: nothing)."""

    def _log_ft(self, get_observation, frames, searching, height, g):
        """AIC_FT_LOG=1 (ground_truth:=true): wrench and the true tip pose in the port frame, to model.log."""
        try:
            w = get_observation().wrist_wrench.wrench
            P = self._parent_node._tf_buffer.lookup_transform("base_link", frames[0], Time()).transform
            Q = self._parent_node._tf_buffer.lookup_transform("base_link", frames[1], Time()).transform
            import numpy as np
            def M(t):
                q = t.rotation
                x, y, z, wq = q.x, q.y, q.z, q.w
                R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * wq), 2 * (x * z + y * wq)],
                              [2 * (x * y + z * wq), 1 - 2 * (x * x + z * z), 2 * (y * z - x * wq)],
                              [2 * (x * z - y * wq), 2 * (y * z + x * wq), 1 - 2 * (x * x + y * y)]])
                m = np.eye(4)
                m[:3, :3] = R
                m[:3, 3] = [t.translation.x, t.translation.y, t.translation.z]
                return m
            rel = np.linalg.inv(M(P)) @ M(Q)
            self.get_logger().info(
                "FTLOG %.2f %d %.4f %.2f %.2f %.2f %.3f %.3f %.3f %s" % (
                    self._now(), searching, height, w.force.x, w.force.y, w.force.z, w.torque.x, w.torque.y, w.torque.z,
                    " ".join("%.5f" % v for v in np.concatenate([rel[:3, 3], rel[:3, :3].reshape(-1)]))))
        except Exception as e:
            self.get_logger().info(f"FTLOG failed: {e}")

    def _side_load(self, get_observation):
        try:
            w = get_observation().wrist_wrench.wrench
            return math.hypot(w.force.x, w.force.y) + self._feel_tw * math.hypot(w.torque.x, w.torque.y)
        except Exception:
            return None

    def _force(self, get_observation):
        try:
            f = get_observation().wrist_wrench.wrench.force
            return (f.x, f.y, f.z)
        except Exception:
            return None

    def insert_cable(self, task, get_observation, move_robot, send_feedback):
        self.get_logger().info(f"--- Task {task.id}: CONTACT SEARCH START ---")
        self._tip_x_error_integrator = 0.0
        self._tip_y_error_integrator = 0.0
        frames = [
            f"task_board/{task.target_module_name}/{task.port_name}_link",
            f"{task.cable_name}/{task.plug_name}_link",
            "gripper/tcp",
        ]
        if not self._prepare(task, frames, get_observation, move_robot):
            return False

        send_feedback("Approaching...")
        for t in range(100):  # identical to QualPolicy phase 1
            try:
                self._tick(get_observation)
                p, tip, g = self._transforms(frames)
                pose, _, _ = self.calc_gripper_pose(p, tip, g, Z_START, position_fraction=t / 100.0)
                self.set_pose_target(move_robot, pose, stiffness=[100] * 6)
            except TransformException as e:
                self.get_logger().warn(f"approach: {e}")
            self.sleep_for(DT)

        send_feedback("Inserting...")
        self._descend(task, frames, get_observation, move_robot)
        self.get_logger().info(f"--- Task {task.id}: FINISHED ---")
        send_feedback("Done!")
        self.sleep_for(1.0)
        return True

    def _descend(self, task, frames, get_observation, move_robot):
        min_height = MIN_BLOCKED_HEIGHT.get(task.plug_type.lower(), 0.020)
        t = task.plug_type.upper()  # per plug type overrides, e.g. AIC_SEARCH_BUDGET_SEC_SC=0 (no search = plain descent)
        self._press = 1e-3 * _env("AIC_SEARCH_PRESS_MM_" + t, self._base[0])
        self._budget = _env("AIC_SEARCH_BUDGET_SEC_" + t, self._base[1])
        self._force_limit = _env("AIC_SEARCH_FORCE_LIMIT_N_" + t, self._base[2])
        mode = os.environ.get("AIC_SEARCH_MODE_" + task.plug_type.upper(), self._mode)  # per plug type, e.g. AIC_SEARCH_MODE_SC
        log = self._open_log()
        z_offset = Z_START
        history = collections.deque()  # (time, commanded z, gripper z) while descending
        searching = False
        searched = False  # once true the xy integrator stays frozen, so it cannot undo the offset
        theta, used, blocked_z, last = 0.0, 0.0, 0.0, self._now()
        center = [0.0, 0.0]
        offset = [0.0, 0.0]
        sq_on = mode == "square"
        sq_q, sq_logged = None, set()
        force0 = self._force(get_observation)
        try:
            while z_offset > Z_END:
                try:
                    self._tick(get_observation)
                    p, tip, g = self._transforms(frames)
                except TransformException as e:
                    self.get_logger().warn(f"descent: {e}")
                    self.sleep_for(DT)
                    continue
                now = self._now()
                dt, last = min(now - last, MAX_SEARCH_STEP_SEC), now
                height = tip.translation.z - p.translation.z
                saved = (self._tip_x_error_integrator, self._tip_y_error_integrator)
                pose, _, _ = self.calc_gripper_pose(p, tip, g, z_offset)
                if searched or sq_on:
                    self._tip_x_error_integrator, self._tip_y_error_integrator = saved
                if sq_on and not searching and not searched:
                    q = p.rotation
                    hd = math.atan2(2 * (q.x * q.y + q.w * q.z), 1 - 2 * (q.y * q.y + q.z * q.z)) + self._sq_dir
                    offset = [self._sq_mm * math.cos(hd), self._sq_mm * math.sin(hd)]

                force = self._force(get_observation)
                load = math.dist(force, force0) if force and force0 else 0.0

                yaw = 0.0
                tilt_q = None
                if searching:
                    used += dt
                    if mode == "raster":
                        walked = max(0.0, used - self._yawfirst) * self._speed
                        dx, dy, done = _raster_point(walked, self._radius, self._row)
                        r = self._radius + 1e-3 if done else 0.0
                        offset = [center[0] + dx, center[1] + dy]
                    elif mode == "swing":
                        q = p.rotation
                        ang = math.atan2(2 * (q.x * q.y + q.w * q.z), 1 - 2 * (q.y * q.y + q.z * q.z)) + self._swing_dir
                        a = self._swing_amp * math.sin(2 * math.pi * self._swing_hz * used)
                        b = self._swing_perp * math.sin(2 * math.pi * used / 20.0)
                        r = 0.0
                        offset = [center[0] + a * math.cos(ang) - b * math.sin(ang),
                                  center[1] + a * math.sin(ang) + b * math.cos(ang)]
                    elif mode == "tiltscan":
                        r = 0.0
                        q = p.rotation
                        hd = math.atan2(2 * (q.x * q.y + q.w * q.z), 1 - 2 * (q.y * q.y + q.z * q.z))
                        a, b = self._tilt_grid[min(int(used / self._tilt_step), len(self._tilt_grid) - 1)]
                        a, b = math.radians(a), math.radians(b)
                        # tilt vector in the port frame (a about its x axis, b about its y axis) -> base frame axis-angle
                        ax, ay = a * math.cos(hd) - b * math.sin(hd), a * math.sin(hd) + b * math.cos(hd)
                        th = math.hypot(ax, ay)
                        if th > 1e-9:
                            ux, uy = ax / th, ay / th
                            tilt_q = [math.cos(th / 2), math.sin(th / 2) * ux, math.sin(th / 2) * uy, 0.0]
                            lx, ly, lz = (tip.translation.x - g.translation.x, tip.translation.y - g.translation.y,
                                          tip.translation.z - g.translation.z)
                            # Rodrigues: rotate the lever arm tcp->tip, keep the tip where it is
                            c, sn = math.cos(th), math.sin(th)
                            dot = ux * lx + uy * ly
                            rx = lx * c + (uy * lz) * sn + ux * dot * (1 - c)
                            ry = ly * c - (ux * lz) * sn + uy * dot * (1 - c)
                            offset = [center[0] - (rx - lx), center[1] - (ry - ly)]
                        else:
                            offset = list(center)
                    elif mode == "square":
                        r = 0.0
                        if used < self._sq_hold:
                            offset = list(center)
                            for tl in (0.2, 1.0, 2.0, self._sq_hold - 0.2):
                                if used >= tl and tl not in sq_logged:
                                    sq_logged.add(tl)
                                    self.get_logger().info(f"square: hold {used:.1f} s")
                                    self._on_blocked(frames)
                        else:
                            if sq_q is None:
                                sq_q = [g.rotation.w, g.rotation.x, g.rotation.y, g.rotation.z]
                                self.get_logger().info("square: orientation locked, sliding to the mouth")
                            s_ = min(1.0, (used - self._sq_hold) * self._sq_speed / max(math.hypot(*center), 1e-6))
                            offset = [center[0] * (1 - s_), center[1] * (1 - s_)]
                            if s_ >= 1.0 and "end" not in sq_logged:
                                sq_logged.add("end")
                                self.get_logger().info("square: at the mouth")
                                self._on_blocked(frames)
                    elif mode == "feel":
                        r = 0.0
                        q = p.rotation
                        hd = math.atan2(2 * (q.x * q.y + q.w * q.z), 1 - 2 * (q.y * q.y + q.z * q.z))
                        fs = self._feel
                        if fs is None:
                            fs = self._feel = {"v": [0.0, 0.0, 0.0, 0.0], "i": 0, "ph": 0, "t0": used, "acc": [], "res": {},
                                               "st": [self._feel_tilt, self._feel_tilt, self._feel_xy, self._feel_xy], "cyc": 0}
                        # phase 0: base setting, 1: +, 2: -  (per coordinate)
                        cand = list(fs["v"])
                        if fs["ph"] == 1:
                            cand[fs["i"]] += fs["st"][fs["i"]]
                        elif fs["ph"] == 2:
                            cand[fs["i"]] -= fs["st"][fs["i"]]
                        lim = [math.radians(3.0)] * 2 + [3e-3] * 2
                        cand = [max(-l, min(l, c)) for c, l in zip(cand, lim)]
                        el = used - fs["t0"]
                        if el > 0.6 * self._feel_step:
                            j = self._side_load(get_observation)
                            if j is not None:
                                fs["acc"].append(j)
                        if el >= self._feel_step:
                            fs["res"][fs["ph"]] = (sum(fs["acc"]) / len(fs["acc"]) if fs["acc"] else float("inf"), cand)
                            fs["acc"], fs["t0"] = [], used
                            if fs["ph"] < 2:
                                fs["ph"] += 1
                            else:
                                best = min(fs["res"].values(), key=lambda x: x[0])
                                fs["v"] = list(best[1])
                                fs["res"], fs["ph"] = {}, 0
                                fs["i"] = (fs["i"] + 1) % 4
                                if fs["i"] == 0:
                                    fs["cyc"] += 1
                                    fs["st"] = [x * 0.75 for x in fs["st"]]
                                    self.get_logger().info(
                                        f"feel: cycle {fs['cyc']} tilt ({math.degrees(fs['v'][0]):+.2f}, {math.degrees(fs['v'][1]):+.2f}) deg "
                                        f"xy ({fs['v'][2] * 1e3:+.2f}, {fs['v'][3] * 1e3:+.2f}) mm J {best[0]:.2f}")
                        a, b = cand[0], cand[1]
                        ax, ay = a * math.cos(hd) - b * math.sin(hd), a * math.sin(hd) + b * math.cos(hd)
                        th = math.hypot(ax, ay)
                        lat = [cand[2] * math.cos(hd) - cand[3] * math.sin(hd), cand[2] * math.sin(hd) + cand[3] * math.cos(hd)]
                        offset = [center[0] + lat[0], center[1] + lat[1]]
                        if th > 1e-9:
                            ux, uy = ax / th, ay / th
                            tilt_q = [math.cos(th / 2), math.sin(th / 2) * ux, math.sin(th / 2) * uy, 0.0]
                            lx, ly, lz = (tip.translation.x - g.translation.x, tip.translation.y - g.translation.y,
                                          tip.translation.z - g.translation.z)
                            c, sn = math.cos(th), math.sin(th)
                            dot = ux * lx + uy * ly
                            rx = lx * c + (uy * lz) * sn + ux * dot * (1 - c)
                            ry = ly * c - (ux * lz) * sn + uy * dot * (1 - c)
                            offset = [offset[0] - (rx - lx), offset[1] - (ry - ly)]
                    elif mode == "dither":
                        r = 0.0
                        offset = list(center)
                        q = p.rotation
                        ang = math.atan2(2 * (q.x * q.y + q.w * q.z), 1 - 2 * (q.y * q.y + q.z * q.z)) + self._tilt_axis
                        th = self._tilt + self._dither * math.sin(2 * math.pi * self._dither_hz * used)
                        qt = [math.cos(th / 2), math.sin(th / 2) * math.cos(ang), math.sin(th / 2) * math.sin(ang), 0.0]
                        tilt_q = qt
                    else:
                        r = self._pitch * theta / (2 * math.pi)
                        # constant speed along an Archimedean spiral (after the optional yaw-only phase)
                        if used > self._yawfirst:
                            theta += self._speed * dt / max(r, self._pitch / 2)
                        r = self._pitch * theta / (2 * math.pi)
                        offset = [center[0] + r * math.cos(theta), center[1] + r * math.sin(theta)]
                    yaw = self._yaw_amp * math.sin(2 * math.pi * used / self._yaw_period)
                    if load > self._force_limit:
                        z_offset += FORCE_BACKOFF
                    if g.translation.z < blocked_z - DROP_DEPTH:
                        self.get_logger().info(
                            f"search: drop after {used:.1f} s at offset "
                            f"({offset[0] * 1e3:+.2f}, {offset[1] * 1e3:+.2f}) mm"
                        )
                        searching = False
                        z_offset = min(z_offset, height - RESUME_LEAD)
                        history.clear()
                    elif r > self._radius or used > self._budget:
                        self.get_logger().info(f"search: gave up after {used:.1f} s, radius {r * 1e3:.1f} mm")
                        searching = False
                        offset = list(center)
                        used = self._budget  # no further searches this trial
                        history.clear()

                pose.position.x += offset[0]
                pose.position.y += offset[1]
                if yaw:
                    q = pose.orientation
                    w, x, y, z = quaternion_multiply(
                        [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)], [q.w, q.x, q.y, q.z]
                    )
                    pose.orientation = Quaternion(w=float(w), x=float(x), y=float(y), z=float(z))
                if tilt_q is not None:
                    q = pose.orientation
                    w, x, y, z = quaternion_multiply(tilt_q, [q.w, q.x, q.y, q.z])
                    pose.orientation = Quaternion(w=float(w), x=float(x), y=float(y), z=float(z))
                if sq_q is not None and searching and mode == "square":
                    pose.orientation = Quaternion(w=float(sq_q[0]), x=float(sq_q[1]), y=float(sq_q[2]), z=float(sq_q[3]))
                stiffness = list(STIFF_DESCENT)
                if searching:
                    stiffness[0] = stiffness[1] = self._kxy
                    stiffness[3] = stiffness[4] = self._krot
                    if mode == "square" and sq_q is None:
                        stiffness[3] = stiffness[4] = self._sq_krot
                self.set_pose_target(move_robot, pose, stiffness=stiffness)

                if self._ft_log and height < 0.03 and now - self._ft_last > 0.1:
                    self._ft_last = now
                    self._log_ft(get_observation, frames, int(searching), height, g)

                if log:
                    log.write(
                        f"{now:.3f},{int(searching)},{z_offset:.5f},{height:.5f},"
                        f"{pose.position.x:.5f},{pose.position.y:.5f},{pose.position.z:.5f},"
                        f"{g.translation.x:.5f},{g.translation.y:.5f},{g.translation.z:.5f},"
                        f"{offset[0]:.5f},{offset[1]:.5f},{load:.2f}\n"
                    )

                if not searching:
                    history.append((now, pose.position.z, g.translation.z))
                    # keep the newest sample that is at least one window old at the front
                    while len(history) > 1 and now - history[1][0] >= STALL_WINDOW_SEC:
                        history.popleft()
                    t0, cmd0, tcp0 = history[0]
                    if (
                        now - t0 >= STALL_WINDOW_SEC
                        and cmd0 - pose.position.z >= STALL_CMD_DROP
                        and tcp0 - g.translation.z < STALL_TCP_DROP
                        and g.translation.z - pose.position.z >= STALL_MIN_LAG
                        and min_height < height < MAX_BLOCKED_HEIGHT
                        and used < self._budget
                    ):
                        self.get_logger().info(f"search: blocked at tip height {height * 1e3:.1f} mm")
                        self._on_blocked(frames)
                        searching = searched = True
                        self._feel = None
                        blocked_z = g.translation.z
                        center, theta = list(offset), 0.0
                        z_offset = height - self._press
                    else:
                        z_offset -= Z_STEP
                self.sleep_for(DT)
        finally:
            if log:
                log.close()

    def _open_log(self):
        ctx = getattr(self, "_ctx", None)
        if not ctx:
            return None
        f = open(os.path.join(ctx["dir"], "control.csv"), "w")
        f.write("t,searching,z_offset,tip_height,cmd_x,cmd_y,cmd_z,tcp_x,tcp_y,tcp_z,off_x,off_y,load_n\n")
        return f
