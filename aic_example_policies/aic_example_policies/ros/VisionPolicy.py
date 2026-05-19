import time
import numpy as np
import cv2
import os
from rclpy.duration import Duration
from rclpy.time import Time
from tf2_ros import TransformException
from transforms3d._gohlketransforms import quaternion_multiply, quaternion_inverse
from transforms3d.quaternions import quat2mat, qmult, qinverse, mat2quat
from geometry_msgs.msg import Point, Pose, Quaternion, Vector3, Wrench
from aic_control_interfaces.msg import JointMotionUpdate, TrajectoryGenerationMode
from trajectory_msgs.msg import JointTrajectoryPoint
from std_msgs.msg import Header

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
        self.get_logger().info("VisionPolicy: VERTICAL SNIPER v26 Initialized")
        
        # Basler acA2440-20gc Intrinsics
        self.fx, self.fy = 1236.631668, 1236.631469
        self.cx, self.cy = 576.0, 512.0
        
        # Color Ranges
        self.SC_LOWER, self.SC_UPPER = np.array([100, 130, 40]), np.array([135, 255, 255])
        self.SFP_LOWER, self.SFP_UPPER = np.array([0, 0, 160]), np.array([180, 50, 255])

        self.tip_vector = None 
        self.q_tip_to_grip = None

    def calibrate_posture(self, task: Task):
        """Measures exact Hand-to-Tip relation."""
        try:
            tip_f = f"{task.cable_name}/{task.plug_name}_link"
            t_tcp = self._parent_node._tf_buffer.lookup_transform("base_link", "gripper/tcp", Time()).transform
            t_tip = self._parent_node._tf_buffer.lookup_transform("base_link", tip_f, Time()).transform
            
            p_base = np.array([t_tip.translation.x - t_tcp.translation.x, 
                              t_tip.translation.y - t_tcp.translation.y, 
                              t_tip.translation.z - t_tcp.translation.z])
            R_base_tcp = quat2mat([t_tcp.rotation.w, t_tcp.rotation.x, t_tcp.rotation.y, t_tcp.rotation.z])
            self.tip_vector = np.dot(R_base_tcp.T, p_base)
            
            q_tip = [t_tip.rotation.w, t_tip.rotation.x, t_tip.rotation.y, t_tip.rotation.z]
            q_grip = [t_tcp.rotation.w, t_tcp.rotation.x, t_tcp.rotation.y, t_tcp.rotation.z]
            self.q_tip_to_grip = qmult(qinverse(q_tip), q_grip)
            self.get_logger().info("Posture calibrated successfully.")
        except:
            is_sc = 'sc' in task.port_type.lower()
            self.tip_vector = np.array([0.0, -0.015, 0.18]) if is_sc else np.array([0.0, -0.02, 0.17])
            self.q_tip_to_grip = [1.0, 0.0, 0.0, 0.0]
            self.get_logger().warn("GT Off: Using standard fallback.")

    def get_dynamic_anchor(self):
        try:
            t_base_tcp = self._parent_node._tf_buffer.lookup_transform("base_link", "gripper/tcp", Time()).transform
            R_base_tcp = quat2mat([t_base_tcp.rotation.w, t_base_tcp.rotation.x, t_base_tcp.rotation.y, t_base_tcp.rotation.z])
            P_base_tcp = np.array([t_base_tcp.translation.x, t_base_tcp.translation.y, t_base_tcp.translation.z])
            p_tip_base = np.dot(R_base_tcp, self.tip_vector) + P_base_tcp
            t_base_cam = self._parent_node._tf_buffer.lookup_transform("base_link", "center_camera/optical", Time()).transform
            R_base_cam = quat2mat([t_base_cam.rotation.w, t_base_cam.rotation.x, t_base_cam.rotation.y, t_base_cam.rotation.z])
            P_base_cam = np.array([t_base_cam.translation.x, t_base_cam.translation.y, t_base_cam.translation.z])
            p_tip_cam = np.dot(R_base_cam.T, p_tip_base - P_base_cam)
            u = (self.fx * p_tip_cam[0] / p_tip_cam[2]) + self.cx
            v = (self.fy * p_tip_cam[1] / p_tip_cam[2]) + self.cy
            return (u, v)
        except: return (self.cx, self.cy)

    def find_port(self, img_msg, port_type, anchor_px):
        try:
            img_np = np.frombuffer(img_msg.data, dtype=np.uint8).reshape(img_msg.height, img_msg.width, 3)
            # TASKBOARD ROI
            roi_x, roi_y = 100, 300
            roi = img_np[300:1024, 100:1052]
            
            hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
            is_sc = 'sc' in port_type.lower()
            lower, upper = (self.SC_LOWER, self.SC_UPPER) if is_sc else (self.SFP_LOWER, self.SFP_UPPER)
            mask = cv2.inRange(hsv, lower, upper)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            best_center, max_score = None, -1
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if 20 < area < 25000:
                    M = cv2.moments(cnt)
                    if M["m00"] != 0:
                        cx, cy = int(M["m10"] / M["m00"]) + roi_x, int(M["m01"] / M["m00"]) + roi_y
                        dist = np.sqrt((cx - anchor_px[0])**2 + (cy - anchor_px[1])**2)
                        score = area / (dist + 5.0)
                        if score > max_score:
                            max_score, best_center = score, (cx, cy)
            return best_center
        except: return None

    def insert_cable(self, task, get_observation, move_robot, send_feedback):
        self.get_logger().info(f"--- START SUBMISSION MISSION {task.id} ---")
        
        # 1. POSTURE CALIBRATION (CABLE VERTICAL)
        self.calibrate_posture(task)
        q_tip_vert = [0.0, 0.7071, 0.7071, 0.0] # Plug Body Vertical Down
        q_grip_raw = qmult(q_tip_vert, self.q_tip_to_grip)
        target_q = Quaternion(w=q_grip_raw[0], x=q_grip_raw[1], y=q_grip_raw[2], z=q_grip_raw[3])
        
        # Capture Spawn State
        obs_init = get_observation()
        spawn_joints = obs_init.joint_states.position
        
        send_feedback("Aligning Plug Vertical...")
        # Move ONLY the wrist to align vertical at spawn position
        pose_init = self._parent_node._tf_buffer.lookup_transform("base_link", "gripper/tcp", Time()).transform
        self.set_pose_target(move_robot, Pose(position=pose_init.translation, orientation=target_q), stiffness=[200.0]*6)
        self.sleep_for(2.0)

        # 2. LOCALIZED HORIZONTAL SCOUT
        send_feedback("Horizontal Scouting...")
        found_center = None
        current_joints = list(spawn_joints)
        # Sweep base joint -45 to +45 degrees from spawn
        for offset in [0.0, 0.25, -0.25, 0.5, -0.5, 0.75, -0.75]:
            q_scan = list(current_joints)
            q_scan[0] = spawn_joints[0] + offset
            
            update = JointMotionUpdate()
            update.target_state = JointTrajectoryPoint(positions=[float(x) for x in q_scan])
            update.target_stiffness = [250.0] * 6
            update.trajectory_generation_mode.mode = TrajectoryGenerationMode.MODE_POSITION
            move_robot(joint_motion_update=update)
            self.sleep_for(1.2)
            
            obs = get_observation()
            p_a = self.find_port(obs.center_image, task.port_type, (self.cx, self.cy))
            if p_a:
                found_center = p_a; break
        
        if not found_center: return False

        # 3. VERTICAL CENTERING
        send_feedback("Centering Target...")
        c_tf = self._parent_node._tf_buffer.lookup_transform("base_link", "gripper/tcp", Time()).transform
        curr_xy = np.array([c_tf.translation.x, c_tf.translation.y])
        curr_z = c_tf.translation.z

        for _ in range(8):
            self.sleep_for(0.8)
            obs = get_observation()
            anchor = self.get_dynamic_anchor()
            p_a = self.find_port(obs.center_image, task.port_type, anchor)
            if p_a:
                du, dv = anchor[0] - p_a[0], anchor[1] - p_a[1]
                if abs(du) < 3 and abs(dv) < 3: break
                
                h_cam = self._parent_node._tf_buffer.lookup_transform("base_link", "center_camera/optical", Time()).transform.translation.z
                dx_c, dy_c = (du * h_cam) / self.fx, (dv * h_cam) / self.fy
                cam_tf = self._parent_node._tf_buffer.lookup_transform("base_link", "center_camera/optical", Time()).transform
                R_bc = quat2mat([cam_tf.rotation.w, cam_tf.rotation.x, cam_tf.rotation.y, cam_tf.rotation.z])
                d_world = np.dot(R_bc, [dx_c, dy_c, 0.0])
                curr_xy += np.clip(d_world[:2], -0.04, 0.04) * 0.4
            
            self.set_pose_target(move_robot, Pose(position=Point(x=curr_xy[0], y=curr_xy[1], z=curr_z), orientation=target_q), 
                                 stiffness=[200.0]*6)

        # 4. PRECISION DESCENT
        send_feedback("Inserting...")
        for height in np.linspace(curr_z, 0.03, 20):
            self.sleep_for(0.5)
            obs = get_observation()
            anchor = self.get_dynamic_anchor()
            p_a = self.find_port(obs.center_image, task.port_type, anchor)
            if p_a:
                du, dv = anchor[0] - p_a[0], anchor[1] - p_a[1]
                h_cam = self._parent_node._tf_buffer.lookup_transform("base_link", "center_camera/optical", Time()).transform.translation.z
                dx_c, dy_c = (du * h_cam) / self.fx, (dv * h_cam) / self.fy
                cam_tf = self._parent_node._tf_buffer.lookup_transform("base_link", "center_camera/optical", Time()).transform
                R_bc = quat2mat([cam_tf.rotation.w, cam_tf.rotation.x, cam_tf.rotation.y, cam_tf.rotation.z])
                d_world = np.dot(R_bc, [dx_c, dy_c, 0.0])
                curr_xy += np.clip(d_world[:2], -0.02, 0.02) * 0.3
            
            self.set_pose_target(move_robot, Pose(position=Point(x=curr_xy[0], y=curr_xy[1], z=height), orientation=target_q),
                                 stiffness=[150]*3 + [70]*3)

        # 5. FORCE SEATING
        for z in np.linspace(0.03, -0.065, 80):
            obs = get_observation()
            if obs and abs(obs.wrist_wrench.wrench.force.z) > 35.0: break
            self.set_pose_target(move_robot, Pose(position=Point(x=curr_xy[0], y=curr_xy[1], z=z), orientation=target_q),
                                 stiffness=[100, 100, 500, 60, 60, 60])
            self.sleep_for(0.04)
        return True
