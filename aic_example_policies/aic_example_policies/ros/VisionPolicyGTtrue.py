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
        self.get_logger().info("VisionPolicy: MASTER SNIPER v2 (Evaluation Ready) Initialized")
        
        # Basler acA2440-20gc Intrinsics
        self.fx, self.fy = 1236.631668, 1236.631469
        self.cx, self.cy = 576.0, 512.0
        
        # Calibration Caches
        self.anchor_pixel = None  # (u, v) of the tip
        self.q_tip_to_grip = None
        self.port_bias = None
        
        # Load Templates
        self.templates = {}
        try:
            self.templates['sfp'] = cv2.imread('sfp_template.png', 0)
            self.templates['sc'] = cv2.imread('sc_template.png', 0)
        except:
            self.get_logger().error("Templates not found!")

    def find_port_pixel(self, img_msg, port_type: str, expected_px=None, debug_name=None):
        """Precision ROI search with taskboard gating."""
        try:
            img_np = np.frombuffer(img_msg.data, dtype=np.uint8).reshape(img_msg.height, img_msg.width, 3)
            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
            tpl_key = 'sc' if 'sc' in port_type.lower() else 'sfp'
            template = self.templates.get(tpl_key)
            if template is None: return None, 0
            
            # ROI Management: Restrict to taskboard area (bottom-center)
            if expected_px:
                gate_half = 150
                u_e, v_e = expected_px
                y_min, y_max = max(200, int(v_e - gate_half)), min(1024, int(v_e + gate_half))
                x_min, x_max = max(100, int(u_e - gate_half)), min(1152, int(u_e + gate_half))
            else:
                x_min, y_min, x_max, y_max = 100, 300, 1052, 1024
            
            roi = gray[y_min:y_max, x_min:x_max]
            
            best_pixel, max_score = None, -1
            for scale in [1.0, 1.4, 1.8, 2.2]:
                scaled_tpl = cv2.resize(template, None, fx=scale, fy=scale)
                if scaled_tpl.shape[0] >= roi.shape[0] or scaled_tpl.shape[1] >= roi.shape[1]: continue
                res = cv2.matchTemplate(roi, scaled_tpl, cv2.TM_CCOEFF_NORMED)
                _, score, _, loc = cv2.minMaxLoc(res)
                
                if score > max_score:
                    max_score, th, tw = score, scaled_tpl.shape[0], scaled_tpl.shape[1]
                    u_sub, v_sub = loc[0], loc[1]
                    if 0 < loc[0] < res.shape[1]-1 and 0 < loc[1] < res.shape[0]-1:
                        dx = (res[loc[1], loc[0]+1] - res[loc[1], loc[0]-1]) / 2
                        dy = (res[loc[1]+1, loc[0]] - res[loc[1]-1, loc[0]]) / 2
                        u_sub += dx
                        v_sub += dy
                    best_pixel = (u_sub + x_min + tw/2.0, v_sub + y_min + th/2.0)

            if debug_name:
                dbg = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
                if self.anchor_pixel:
                    cv2.drawMarker(dbg, (int(self.anchor_pixel[0]), int(self.anchor_pixel[1])), (0, 0, 255), cv2.MARKER_CROSS, 40, 2)
                if best_pixel and max_score > 0.4:
                    cv2.circle(dbg, (int(best_pixel[0]), int(best_pixel[1])), 20, (0, 255, 0), 2)
                cv2.imwrite(f"debug_{debug_name}.png", dbg)

            return best_pixel, max_score
        except: return None, 0

    def get_world_delta(self, du_pix, dv_pix, current_height_to_board):
        """Converts pixel error to world meters using camera-to-board distance."""
        try:
            dx_cam = (du_pix * current_height_to_board) / self.fx
            dy_cam = (dv_pix * current_height_to_board) / self.fy
            c_tf = self._parent_node._tf_buffer.lookup_transform("base_link", "center_camera/optical", Time()).transform
            R_base_cam = quat2mat([c_tf.rotation.w, c_tf.rotation.x, c_tf.rotation.y, c_tf.rotation.z])
            delta_world = np.dot(R_base_cam, np.array([dx_cam, dy_cam, 0.0]))
            return delta_world[:2]
        except: return np.array([0.0, 0.0])

    def insert_cable(
        self,
        task: Task,
        get_observation: GetObservationCallback,
        move_robot: MoveRobotCallback,
        send_feedback: SendFeedbackCallback,
    ):
        self.get_logger().info(f"--- SNIPER MISSION {task.id} ---")
        
        # 1. ONE-TIME CALIBRATION
        tip_f, grip_f = f"{task.cable_name}/{task.plug_name}_link", "gripper/tcp"
        port_f = f"task_board/{task.target_module_name}/{task.port_name}_link"
        try:
            # 1a. Averaged Tip Calibration
            u_list, v_list = [], []
            for _ in range(10):
                t = self._parent_node._tf_buffer.lookup_transform("center_camera/optical", tip_f, Time()).transform
                u_list.append((self.fx * t.translation.x / t.translation.z) + self.cx)
                v_list.append((self.fy * t.translation.y / t.translation.z) + self.cy)
                self.sleep_for(0.05)
            self.anchor_pixel = (np.mean(u_list), np.mean(v_list))
            
            t_c_t = self._parent_node._tf_buffer.lookup_transform("center_camera/optical", tip_f, Time()).transform
            t_c_g = self._parent_node._tf_buffer.lookup_transform("center_camera/optical", grip_f, Time()).transform
            self.q_tip_to_grip = quaternion_multiply(quaternion_inverse([t_c_t.rotation.w, t_c_t.rotation.x, t_c_t.rotation.y, t_c_t.rotation.z]), 
                                                     [t_c_g.rotation.w, t_c_g.rotation.x, t_c_g.rotation.y, t_c_g.rotation.z])
            self.get_logger().info(f"Step 1/2 Done. Anchor: {self.anchor_pixel}")
        except Exception as e:
            self.get_logger().error(f"Calibration failed: {e}"); return False

        # 2. SETUP PORT TF
        p_tf = self._parent_node._tf_buffer.lookup_transform("base_link", port_f, Time()).transform
        q_port = [p_tf.rotation.w, p_tf.rotation.x, p_tf.rotation.y, p_tf.rotation.z]
        target_q_raw = quaternion_multiply(q_port, self.q_tip_to_grip)
        target_q = Quaternion(w=target_q_raw[0], x=target_q_raw[1], y=target_q_raw[2], z=target_q_raw[3])

        # 3. SMOOTH APPROACH (Prevent Jerking)
        send_feedback("Stage 1: Smooth Approach...")
        try:
            c_tf_base = self._parent_node._tf_buffer.lookup_transform("base_link", grip_f, Time()).transform
            start_p = np.array([c_tf_base.translation.x, c_tf_base.translation.y, c_tf_base.translation.z])
            target_p = np.array([p_tf.translation.x, p_tf.translation.y, p_tf.translation.z + 0.15])
            for t in np.linspace(0, 1, 80): # 4-second move
                interp_p = start_p + (target_p - start_p) * t
                cmd = Pose(position=Point(x=interp_p[0], y=interp_p[1], z=interp_p[2]), orientation=target_q)
                self.set_pose_target(move_robot, cmd, stiffness=[100]*6)
                self.sleep_for(0.05)
        except: pass

        # 4. PRECISION VISUAL ALIGNMENT
        send_feedback("Stage 2: Precision Visual Alignment...")
        curr_xy = np.array([p_tf.translation.x, p_tf.translation.y])
        self.port_bias = None 
        
        for i, height in enumerate(np.linspace(0.15, 0.03, 35)):
            self.sleep_for(0.4) 
            obs = get_observation()
            
            if self.port_bias is None:
                try:
                    t_c_p = self._parent_node._tf_buffer.lookup_transform("center_camera/optical", port_f, Time()).transform
                    u_gt = (self.fx * t_c_p.translation.x / t_c_p.translation.z) + self.cx
                    v_gt = (self.fy * t_c_p.translation.y / t_c_p.translation.z) + self.cy
                    p_match, score = self.find_port_pixel(obs.center_image, task.port_type, expected_px=(int(u_gt), int(v_gt)))
                    if p_match and score > 0.5:
                        self.port_bias = (u_gt - p_match[0], v_gt - p_match[1])
                        self.get_logger().info(f"Sniper Bias Locked: {self.port_bias}")
                    else: self.port_bias = (0, 0)
                except: self.port_bias = (0, 0)

            p_a, score = self.find_port_pixel(obs.center_image, task.port_type, expected_px=self.anchor_pixel, debug_name=f"{task.id}_S{i}")
            if p_a and score > 0.4:
                u_real, v_real = p_a[0] + self.port_bias[0], p_a[1] + self.port_bias[1]
                du, dv = u_real - self.anchor_pixel[0], v_real - self.anchor_pixel[1]
                
                c_tf = self._parent_node._tf_buffer.lookup_transform("base_link", "center_camera/optical", Time()).transform
                z_dist = c_tf.translation.z - p_tf.translation.z
                gain = 0.6 if height > 0.08 else 0.35
                curr_xy += self.get_world_delta(du, dv, z_dist) * gain
            
            cmd = Pose(position=Point(x=curr_xy[0], y=curr_xy[1], z=p_tf.translation.z + height), orientation=target_q)
            self.set_pose_target(move_robot, cmd, stiffness=[150]*3 + [50]*3)

        # 5. ADMITTANCE-GUIDED PUSH
        send_feedback("Stage 3: Admittance Seating...")
        for z in np.linspace(0.03, -0.065, 120):
            obs = get_observation()
            if obs:
                fx, fy = obs.wrist_wrench.wrench.force.x, obs.wrist_wrench.wrench.force.y
                sens = 0.0004 if 'sc' in task.port_type.lower() else 0.0002
                if abs(fx) > 4.0: curr_xy[0] -= sens * np.sign(fx)
                if abs(fy) > 4.0: curr_xy[1] -= sens * np.sign(fy)
                wiggle = 0.0005 * np.sin(z * 220)
            cmd = Pose(position=Point(x=curr_xy[0] + wiggle, y=curr_xy[1], z=p_tf.translation.z + z), orientation=target_q)
            self.set_pose_target(move_robot, cmd, stiffness=[100, 100, 450, 60, 60, 60])
            self.sleep_for(0.04)
        return True
