import time
import numpy as np
import cv2
import os
from rclpy.duration import Duration
from rclpy.time import Time
from tf2_ros import TransformException
from transforms3d._gohlketransforms import quaternion_multiply, quaternion_inverse
from transforms3d.quaternions import quat2mat, qmult, qinverse
from geometry_msgs.msg import Point, Pose, Quaternion, Vector3, Wrench

from aic_model.policy import (
    Policy,
    GetObservationCallback,
    MoveRobotCallback,
    SendFeedbackCallback,
)
from aic_model_interfaces.msg import Observation
from aic_task_interfaces.msg import Task

class VisionPolicy(Policy):
    def __init__(self, parent_node):
        super().__init__(parent_node)
        self.get_logger().info("VisionPolicy: MASTER SNIPER Edition Initialized")
        
        # Basler acA2440-20gc Intrinsics
        self.fx, self.fy = 1236.631668, 1236.631469
        self.cx, self.cy = 576.0, 512.0
        
        # Load Templates
        self.templates = {}
        try:
            self.templates['sfp'] = cv2.imread('sfp_template.png', 0)
            self.templates['sc'] = cv2.imread('sc_template.png', 0)
        except:
            self.get_logger().error("Templates not found!")

    def find_port_pixel(self, img_msg, port_type: str, expected_px, anchor_px, debug_name=None):
        """Strict ROI search to avoid floor cables."""
        try:
            img_np = np.frombuffer(img_msg.data, dtype=np.uint8).reshape(img_msg.height, img_msg.width, 3)
            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
            tpl_key = 'sc' if 'sc' in port_type.lower() else 'sfp'
            template = self.templates.get(tpl_key)
            if template is None or expected_px is None: return None, 0
            
            # GATED ROI: 180x180 centered on GT expectation
            gate_half = 90
            u_e, v_e = expected_px
            y_min, y_max = max(0, int(v_e - gate_half)), min(1024, int(v_e + gate_half))
            x_min, x_max = max(0, int(u_e - gate_half)), min(1152, int(u_e + gate_half))
            roi = gray[y_min:y_max, x_min:x_max]
            
            best_pixel, max_score = None, -1
            # Check scales to handle height and port size changes
            for scale in [1.0, 1.4, 1.8, 2.2, 2.5]:
                scaled_tpl = cv2.resize(template, None, fx=scale, fy=scale)
                if scaled_tpl.shape[0] >= roi.shape[0] or scaled_tpl.shape[1] >= roi.shape[1]: continue
                res = cv2.matchTemplate(roi, scaled_tpl, cv2.TM_CCOEFF_NORMED)
                _, score, _, loc = cv2.minMaxLoc(res)
                if score > max_score:
                    max_score, th, tw = score, scaled_tpl.shape[0], scaled_tpl.shape[1]
                    best_pixel = (loc[0] + x_min + tw//2, loc[1] + y_min + th//2)

            if debug_name:
                dbg = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
                cv2.drawMarker(dbg, anchor_px, (0, 0, 255), cv2.MARKER_CROSS, 40, 2)
                if best_pixel and max_score > 0.4:
                    cv2.circle(dbg, best_pixel, 20, (0, 255, 0), 2)
                cv2.imwrite(f"debug_{debug_name}.png", dbg)

            return best_pixel, max_score
        except: return None, 0

    def get_ground_pos(self, u, v, z_board):
        r_cam = np.array([(u - self.cx) / self.fx, (v - self.cy) / self.fy, 1.0])
        try:
            c_tf = self._parent_node._tf_buffer.lookup_transform("base_link", "center_camera/optical", Time()).transform
            R_base_cam = quat2mat([c_tf.rotation.w, c_tf.rotation.x, c_tf.rotation.y, c_tf.rotation.z])
            r_base = np.dot(R_base_cam, r_cam)
            P_cam_base = np.array([c_tf.translation.x, c_tf.translation.y, c_tf.translation.z])
            t = (z_board - P_cam_base[2]) / r_base[2]
            return P_cam_base + t * r_base
        except: return None

    def project_to_pixel(self, p_base):
        try:
            c_tf = self._parent_node._tf_buffer.lookup_transform("base_link", "center_camera/optical", Time()).transform
            R_inv = quat2mat([c_tf.rotation.w, c_tf.rotation.x, c_tf.rotation.y, c_tf.rotation.z]).T
            T = np.array([c_tf.translation.x, c_tf.translation.y, c_tf.translation.z])
            p_cam = np.dot(R_inv, p_base - T)
            if p_cam[2] <= 0: return None
            u = (self.fx * p_cam[0] / p_cam[2]) + self.cx
            v = (self.fy * p_cam[1] / p_cam[2]) + self.cy
            return (int(u), int(v))
        except: return None

    def _get_tf(self, target, source):
        try: return self._parent_node._tf_buffer.lookup_transform(target, source, Time()).transform
        except: return None

    def insert_cable(
        self,
        task: Task,
        get_observation: GetObservationCallback,
        move_robot: MoveRobotCallback,
        send_feedback: SendFeedbackCallback,
    ):
        self.get_logger().info(f"--- MISSION {task.id} ---")
        port_f = f"task_board/{task.target_module_name}/{task.port_name}_link"
        # Search for tip frame in current simulation
        tip_f = f"{task.cable_name}/{task.plug_name}_link"
        if not self._get_tf("base_link", tip_f):
            # Fallback to cable_0/ if name changed
            tip_f = "cable_0/sfp_tip_link" if 'sfp' in task.plug_type.lower() else "cable_0/sc_tip_link"
        
        while not self._get_tf("base_link", port_f): self.sleep_for(0.1)
        p_tf = self._get_tf("base_link", port_f)
        
        # 1. DYNAMIC ANCHOR CALIBRATION
        t_c_t = self._get_tf("center_camera/optical", tip_f)
        p_t_cam = np.array([t_c_t.translation.x, t_c_t.translation.y, t_c_t.translation.z])
        u_gold = (self.fx * p_t_cam[0] / p_t_cam[2]) + self.cx
        v_gold = (self.fy * p_t_cam[1] / p_t_cam[2]) + self.cy
        current_anchor = (int(u_gold), int(v_gold))
        self.get_logger().info(f"Master Anchor Locked: {current_anchor}")

        # 2. SETUP GEOMETRY
        t_g_t = self._get_tf("gripper/tcp", tip_f)
        p_t_rel = np.array([t_g_t.translation.x, t_g_t.translation.y, t_g_t.translation.z])
        q_diff = quaternion_multiply([p_tf.rotation.w, p_tf.rotation.x, p_tf.rotation.y, p_tf.rotation.z], 
                                     quaternion_inverse([t_g_t.rotation.w, t_g_t.rotation.x, t_g_t.rotation.y, t_g_t.rotation.z]))
        target_q_wxyz = qmult(q_diff, [1.0, 0.0, 0.0, 0.0]) 
        target_q = Quaternion(w=target_q_wxyz[0], x=target_q_wxyz[1], y=target_q_wxyz[2], z=target_q_wxyz[3])
        off_tip_world = np.dot(quat2mat(target_q_wxyz), p_t_rel)

        # Stage 1: Move Gripper over Port
        send_feedback("Stage 1: Direct approach...")
        curr_xy = np.array([p_tf.translation.x - off_tip_world[0], p_tf.translation.y - off_tip_world[1]])
        staging_pose = Pose(position=Point(x=curr_xy[0], y=curr_xy[1], z=p_tf.translation.z - off_tip_world[2] + 0.15), orientation=target_q)
        for _ in range(40): self.set_pose_target(move_robot, staging_pose); self.sleep_for(0.05)
        self.sleep_for(1.5)

        # Stage 2: PRECISION VISION TRACKING (Gain = 0.9)
        send_feedback("Stage 2: Bulls-eye centering...")
        for i, height in enumerate(np.linspace(0.15, 0.04, 20)):
            obs = get_observation()
            p_e = self.project_to_pixel(np.array([p_tf.translation.x, p_tf.translation.y, p_tf.translation.z]))
            p_a, score = self.find_port_pixel(obs.center_image, task.port_type, expected_px=p_e, anchor_px=current_anchor, debug_name=f"{task.id}_S{i}")
            
            if p_a and score > 0.4:
                p_ground_act = self.get_ground_pos(p_a[0], p_a[1], p_tf.translation.z)
                p_ground_gold = self.get_ground_pos(current_anchor[0], current_anchor[1], p_tf.translation.z)
                if p_ground_act is not None and p_ground_gold is not None:
                    curr_xy += (p_ground_act[:2] - p_ground_gold[:2]) * 0.9

            staging_pose.position.x, staging_pose.position.y = curr_xy[0], curr_xy[1]
            staging_pose.position.z = p_tf.translation.z - off_tip_world[2] + height
            self.set_pose_target(move_robot, staging_pose, stiffness=[150, 150, 150, 50, 50, 50])
            self.sleep_for(0.3)

        # Stage 3: THE DEEP PUSH WITH SPIRAL SEARCH
        send_feedback("Stage 3: Deep Seating...")
        target_z = -0.085 
        search_angle = 0.0
        for z in np.linspace(0.04, target_z, 160):
            obs = get_observation()
            if obs:
                try:
                    f_z = abs(obs.wrist_wrench.wrench.force.z)
                    if f_z > 13.0 and z > -0.01:
                        search_angle += 0.6
                        # 1.0mm spiral nudge
                        curr_xy[0] += 0.0010 * np.cos(search_angle)
                        curr_xy[1] += 0.0010 * np.sin(search_angle)
                        self.get_logger().warn(f"Resistance {f_z:.1f}N: Feeling for hole...")
                except: pass
            
            try:
                p_live = self._get_tf("base_link", port_f)
                cmd = Pose(position=Point(x=curr_xy[0], y=curr_xy[1], z=p_live.translation.z - off_tip_world[2] + z), orientation=target_q)
                self.set_pose_target(move_robot, cmd, stiffness=[100, 100, 500, 60, 60, 60])
            except: pass
            self.sleep_for(0.04)

        return True
