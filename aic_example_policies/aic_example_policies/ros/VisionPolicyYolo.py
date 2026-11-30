import time
import numpy as np
import cv2
import os
from ultralytics import YOLO
from cv_bridge import CvBridge
from rclpy.duration import Duration
from rclpy.time import Time
from tf2_ros import TransformException
from transforms3d._gohlketransforms import quaternion_multiply, quaternion_inverse
from transforms3d.quaternions import quat2mat, qmult, qinverse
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
        self.get_logger().info("VisionPolicy: HYBRID SNIPER v8 (Precision Scan) Initialized")
        
        # Basler Intrinsics
        self.fx, self.fy = 1236.631668, 1236.631469
        self.cx, self.cy = 576.0, 512.0
        
        # 1. HARDCODED CONSTANTS
        self.SFP_ANCHOR = (575.0, 624.0)
        self.SC_ANCHOR = (574.0, 727.0)
        self.SAFE_HOME = [-0.1597, -1.3542, -1.6648, -1.6933, 1.5710, 1.4110]
        
        # 2. YOLO SETUP (Class-Agnostic)
        self.bridge = CvBridge()
        self.model_path = os.environ.get("AIC_YOLO_WEIGHTS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "best.pt"))
        try:
            self.model = YOLO(self.model_path)
        except:
            self.get_logger().error(f"YOLO model error!")

        # 3. TEMPLATES (Confirmation)
        self.templates = {}
        try:
            self.templates['sfp'] = cv2.imread('sfp_template.png', 0)
            self.templates['sc'] = cv2.imread('sc_template.png', 0)
        except:
            self.get_logger().error("Templates not found!")

    def set_joints(self, move_robot, q, duration=2.5):
        """Ultra-stable joint movement."""
        update = JointMotionUpdate()
        update.target_state = JointTrajectoryPoint(positions=[float(x) for x in q])
        update.target_stiffness = [200.0] * 6
        update.target_damping = [40.0] * 6
        update.trajectory_generation_mode.mode = TrajectoryGenerationMode.MODE_POSITION
        move_robot(joint_motion_update=update)
        self.sleep_for(duration)

    def find_port_yolo(self, img_msg):
        """Find ANY port using YOLO."""
        try:
            cv_image = self.bridge.imgmsg_to_cv2(img_msg, "bgr8")
            results = self.model.predict(cv_image, conf=0.45, verbose=False)
            if len(results) == 0 or len(results[0].boxes) == 0:
                return []
            
            ports = []
            for box in results[0].boxes:
                xyxy = box.xyxy[0].cpu().numpy()
                center = ((xyxy[0] + xyxy[2]) / 2.0, (xyxy[1] + xyxy[3]) / 2.0)
                ports.append({'center': center, 'box': xyxy, 'conf': float(box.conf[0])})
            return ports
        except: return []

    def confirm_port_type(self, img_msg, port_type, port_data):
        """Confirm the YOLO box matches our target port type."""
        try:
            img_np = np.frombuffer(img_msg.data, dtype=np.uint8).reshape(img_msg.height, img_msg.width, 3)
            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
            template = self.templates.get('sc' if 'sc' in port_type.lower() else 'sfp')
            if template is None: return 0
            
            # Crop to YOLO box
            box = port_data['box']
            roi = gray[max(0,int(box[1]-20)):min(1024,int(box[3]+20)), max(0,int(box[0]-20)):min(1152,int(box[2]+20))]
            
            max_score = -1
            for scale in [0.8, 1.1, 1.4, 1.7, 2.0]:
                scaled_tpl = cv2.resize(template, None, fx=scale, fy=scale)
                if scaled_tpl.shape[0] >= roi.shape[0] or scaled_tpl.shape[1] >= roi.shape[1]: continue
                res = cv2.matchTemplate(roi, scaled_tpl, cv2.TM_CCOEFF_NORMED)
                _, score, _, _ = cv2.minMaxLoc(res)
                max_score = max(max_score, score)
            return max_score
        except: return 0

    def find_port_sniper(self, img_msg, port_type: str, expected_px):
        """Precision ROI Template search."""
        try:
            img_np = np.frombuffer(img_msg.data, dtype=np.uint8).reshape(img_msg.height, img_msg.width, 3)
            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
            template = self.templates.get('sc' if 'sc' in port_type.lower() else 'sfp')
            
            gate_half = 140
            u_e, v_e = expected_px
            roi = gray[max(0,int(v_e-gate_half)):min(1024,int(v_e+gate_half)), max(0,int(u_e-gate_half)):min(1152,int(u_e+gate_half))]
            
            best_pixel, max_score = None, -1
            for scale in [1.0, 1.4, 1.8, 2.2, 2.6]:
                scaled_tpl = cv2.resize(template, None, fx=scale, fy=scale)
                if scaled_tpl.shape[0] >= roi.shape[0] or scaled_tpl.shape[1] >= roi.shape[1]: continue
                res = cv2.matchTemplate(roi, scaled_tpl, cv2.TM_CCOEFF_NORMED)
                _, score, _, loc = cv2.minMaxLoc(res)
                if score > max_score:
                    max_score, th, tw = score, scaled_tpl.shape[0], scaled_tpl.shape[1]
                    best_pixel = (loc[0] + max(0,int(u_e-gate_half)) + tw/2.0, loc[1] + max(0,int(v_e-gate_half)) + th/2.0)
            return best_pixel, max_score
        except: return None, 0

    def get_world_delta(self, du_pix, dv_pix, h_cam):
        """Converts pixel error to Base Link meters."""
        try:
            dx_cam = (du_pix * h_cam) / self.fx
            dy_cam = (dv_pix * h_cam) / self.fy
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
        self.get_logger().info(f"--- EVAL MISSION {task.id}: HYBRID v8 START ---")
        is_sc = 'sc' in task.port_type.lower()
        anchor_px = self.SC_ANCHOR if is_sc else self.SFP_ANCHOR
        
        # 1. PHASE 0: SAFE HOME
        send_feedback("Homing...")
        self.set_joints(move_robot, self.SAFE_HOME)
        
        # 2. PHASE 1: PRECISION YOLO SWEEP
        send_feedback("YOLO Scanning...")
        found_port_center = None
        # Tiny 3-degree steps for perfect coverage
        for base_rot in [0.0, 0.1, -0.1, 0.2, -0.2, 0.35, -0.35, 0.5, -0.5]:
            q_scan = list(self.SAFE_HOME)
            q_scan[0] += base_rot
            self.set_joints(move_robot, q_scan, duration=1.5)
            self.sleep_for(0.8) # Full settle
            
            obs = get_observation()
            candidates = self.find_port_yolo(obs.center_image)
            for port in candidates:
                # Use Template to confirm type
                score = self.confirm_port_type(obs.center_image, task.port_type, port)
                if score > 0.45:
                    found_port_center = port['center']
                    self.get_logger().info(f"Target Confirmed (score {score:.2f})")
                    break
            if found_port_center: break
        
        if not found_port_center:
            self.get_logger().error("Target not found!"); return False

        # 3. PHASE 2: HIGH CENTERING (Zero Error)
        send_feedback("Stage 1: Centering target...")
        c_tf = self._parent_node._tf_buffer.lookup_transform("base_link", "center_camera/optical", Time()).transform
        curr_xy = np.array([c_tf.translation.x, c_tf.translation.y])
        curr_q = self._parent_node._tf_buffer.lookup_transform("base_link", "gripper/tcp", Time()).transform.rotation
        
        for _ in range(5):
            self.sleep_for(0.8)
            obs = get_observation()
            candidates = self.find_port_yolo(obs.center_image)
            if candidates:
                # Follow the highest confidence box
                p_a = candidates[0]['center']
                du, dv = anchor_px[0] - p_a[0], anchor_px[1] - p_a[1]
                curr_xy += self.get_world_delta(du, dv, c_tf.translation.z) * 0.75
            target_pose = Pose(position=Point(x=curr_xy[0], y=curr_xy[1], z=curr_pos[2] if 'curr_pos' in locals() else c_tf.translation.z), orientation=curr_q)
            self.set_pose_target(move_robot, target_pose, stiffness=[150]*6)

        # 4. PHASE 3: SNIPER DESCENT
        send_feedback("Stage 2: Precision Descent...")
        for i, height in enumerate(np.linspace(c_tf.translation.z - 1.14, 0.03, 35)):
            self.sleep_for(0.5)
            obs = get_observation()
            p_a, score = self.find_port_sniper(obs.center_image, task.port_type, expected_px=anchor_px)
            if p_a and score > 0.4:
                du, dv = anchor_px[0] - p_a[0], anchor_px[1] - p_a[1]
                curr_xy += self.get_world_delta(du, dv, height + 0.35) * 0.5
            cmd = Pose(position=Point(x=curr_xy[0], y=curr_xy[1], z=1.14 + height), orientation=curr_q)
            self.set_pose_target(move_robot, cmd, stiffness=[150]*3 + [50]*3)

        # 5. PHASE 4: TACTILE FINISH
        send_feedback("Stage 3: Seating...")
        for z in np.linspace(0.03, -0.065, 120):
            obs = get_observation()
            if obs and abs(obs.wrist_wrench.wrench.force.z) > 35.0: break
            cmd = Pose(position=Point(x=curr_xy[0], y=curr_xy[1], z=1.14 + z), orientation=curr_q)
            self.set_pose_target(move_robot, cmd, stiffness=[100, 100, 500, 60, 60, 60])
            self.sleep_for(0.04)
            
        return True
