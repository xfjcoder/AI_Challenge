import time
import numpy as np
import cv2
import os
from rclpy.duration import Duration
from rclpy.time import Time
from tf2_ros import TransformException
from transforms3d._gohlketransforms import quaternion_multiply, quaternion_inverse
from transforms3d.quaternions import quat2mat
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
        self.get_logger().info("VisionPolicy: PRECISION TEMPLATE Edition Initialized")
        
        # Camera Intrinsics
        self.fx, self.fy = 1236.631668, 1236.631469
        self.cx, self.cy = 576.0, 512.0
        
        # Load Templates
        self.templates = {}
        try:
            self.templates['sfp'] = cv2.imread('sfp_template.png', 0)
            self.templates['sc'] = cv2.imread('sc_template.png', 0)
            if self.templates['sfp'] is None or self.templates['sc'] is None:
                self.get_logger().error("Templates found but failed to load! Check file permissions.")
        except:
            self.get_logger().error("Templates not found!")

    def find_port_with_template(self, img_msg, port_type: str, step_name: str = None):
        """Uses multi-scale template matching to find the port."""
        try:
            img_np = np.frombuffer(img_msg.data, dtype=np.uint8).reshape(img_msg.height, img_msg.width, 3)
            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
            
            tpl_key = 'sc' if 'sc' in port_type.lower() else 'sfp'
            template = self.templates.get(tpl_key)
            if template is None: return None
            
            # ROI: Focus on center 60%
            roi = gray[250:770, 280:870]
            
            # Multi-scale check (0.9 to 1.1) to handle small height variations
            best_match = None
            max_score = -1
            
            for scale in [0.95, 1.0, 1.05]:
                scaled_tpl = cv2.resize(template, None, fx=scale, fy=scale)
                res = cv2.matchTemplate(roi, scaled_tpl, cv2.TM_CCOEFF_NORMED)
                _, score, _, loc = cv2.minMaxLoc(res)
                
                if score > max_score:
                    max_score = score
                    th, tw = scaled_tpl.shape
                    best_match = (loc[0] + 280 + tw//2, loc[1] + 250 + th//2)

            if max_score > 0.45: # Lowered threshold for robustness
                if step_name:
                    dbg = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
                    cv2.circle(dbg, best_match, 20, (0, 255, 0), 2)
                    cv2.imwrite(f"dbg_{step_name}.png", dbg)
                return best_match
            
            return None
        except: return None

    def _get_tf(self, target, source):
        try: return self._parent_node._tf_buffer.lookup_transform(target, source, Time()).transform
        except: return None

    def rotate_vec(self, vec, q_wxyz):
        return np.dot(quat2mat(q_wxyz), vec)

    def insert_cable(
        self,
        task: Task,
        get_observation: GetObservationCallback,
        move_robot: MoveRobotCallback,
        send_feedback: SendFeedbackCallback,
    ):
        self.get_logger().info(f"--- PRECISION VISION: {task.id} ---")
        
        port_f = f"task_board/{task.target_module_name}/{task.port_name}_link"
        while not self._get_tf("base_link", port_f): self.sleep_for(0.1)
        p_tf = self._get_tf("base_link", port_f)
        t_tf = self._get_tf("base_link", f"{task.cable_name}/{task.plug_name}_link")
        g_tf = self._get_tf("base_link", "gripper/tcp")

        # Alignment orientation
        q_diff = quaternion_multiply([p_tf.rotation.w, p_tf.rotation.x, p_tf.rotation.y, p_tf.rotation.z], 
                                     quaternion_inverse([t_tf.rotation.w, t_tf.rotation.x, t_tf.rotation.y, t_tf.rotation.z]))
        target_q_raw = quaternion_multiply(q_diff, [g_tf.rotation.w, g_tf.rotation.x, g_tf.rotation.y, g_tf.rotation.z])
        target_q = Quaternion(w=target_q_raw[0], x=target_q_raw[1], y=target_q_raw[2], z=target_q_raw[3])
        off = [g_tf.translation.x - t_tf.translation.x, g_tf.translation.y - t_tf.translation.y, g_tf.translation.z - t_tf.translation.z]

        # 1. STAGE AT EXACT 12CM HEIGHT (Matches unified_capture 'G' key)
        send_feedback("Moving to 12cm Vision Stage...")
        staging_pose = Pose(position=Point(x=p_tf.translation.x+off[0], y=p_tf.translation.y+off[1], z=p_tf.translation.z+off[2]+0.12), orientation=target_q)
        for _ in range(40): self.set_pose_target(move_robot, staging_pose); self.sleep_for(0.05)
        self.sleep_for(2.5)

        # 2. PRECISION LOCK
        for step in range(10):
            obs = get_observation()
            pixel = self.find_port_with_template(obs.center_image, task.port_type, f"{task.id}_S{step}")
            if not pixel:
                self.get_logger().warn("Template not found. Adjusting...")
                self.sleep_for(0.5); continue
            
            #err_u, err_v = pixel[0] - self.cx, pixel[1] - self.cy

            # Shift target center by ~20 pixels to correct the physical -X offset
            target_u = self.cx + 20  # Try +20 or -20 depending on camera orientation
            target_v = self.cy 
            err_u, err_v = pixel[0] - target_u, pixel[1] - target_v

            self.get_logger().info(f"Step {step}: Err({err_u:.1f}, {err_v:.1f})")
            if abs(err_u) < 0.8 and abs(err_v) < 0.8: break

            # Move (12cm height + 5cm wrist = 17cm distance)
            mpp = 0.17 / self.fx
            try:
                q_c = self._get_tf("base_link", "center_camera/optical")
                move_base = self.rotate_vec([err_u * mpp, err_v * mpp, 0], [q_c.w, q_c.x, q_c.y, q_c.z])
                staging_pose.position.x += move_base[0] * 1.0
                staging_pose.position.y += move_base[1] * 1.0
                self.set_pose_target(move_robot, staging_pose)
            except: pass
            self.sleep_for(1.2)

        #3. DEEP INSERTION
        # send_feedback("Alignment Locked. Inserting DEEP...")
        # target_z = -0.06 if 'sfp' in task.port_name.lower() else -0.04
        # for z in np.linspace(0.12, target_z, 150):
            # try:
                # p_cur = self._get_tf("base_link", port_f)
                # cmd = Pose(position=Point(x=staging_pose.position.x, y=staging_pose.position.y, z=p_cur.translation.z+off[2]+z), orientation=target_q)
                # self.set_pose_target(move_robot, cmd, stiffness=[150, 150, 300, 50, 50, 50])
            # except: pass
            # self.sleep_for(0.04)

        # 3. COMPLIANT DEEP INSERTION
        send_feedback("Alignment Locked. Inserting softly...")
        target_z = -0.06 if 'sfp' in task.port_name.lower() else -0.04
        
        radius = 0.0
        angle = 0.0
        
        for z in np.linspace(0.12, target_z, 150):
            try:
                p_cur = self._get_tf("base_link", port_f)
                
                # Tiny spiral to slide into the hole if vision was off by 1mm
                if z < 0.01: 
                    radius += 0.0001
                    angle += 0.5
                    
                cmd = Pose(
                    position=Point(
                        x=staging_pose.position.x + radius * np.cos(angle), 
                        y=staging_pose.position.y + radius * np.sin(angle), 
                        z=p_cur.translation.z+off[2]+z
                    ), 
                    orientation=target_q
                )
                
                # LOWER Z-STIFFNESS (30) to avoid force penalties!
                self.set_pose_target(move_robot, cmd, stiffness=[150, 150, 30, 50, 50, 50])
            except: pass
            self.sleep_for(0.04)

        return True
