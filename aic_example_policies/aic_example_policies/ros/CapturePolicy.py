import time
import numpy as np
import cv2
import os
from rclpy.duration import Duration
from rclpy.time import Time
from tf2_ros import TransformException
from transforms3d.quaternions import quat2mat, quaternion_multiply, quaternion_inverse
from geometry_msgs.msg import Point, Pose, Quaternion

from aic_model.policy import (
    Policy,
    GetObservationCallback,
    MoveRobotCallback,
    SendFeedbackCallback,
)
from aic_model_interfaces.msg import Observation
from aic_task_interfaces.msg import Task

class CapturePolicy(Policy):
    def __init__(self, parent_node):
        super().__init__(parent_node)
        self.get_logger().info("CapturePolicy: TF-Assisted Template Generator Initialized")
        # Camera Intrinsics
        self.fx, self.fy = 1236.631668, 1236.631469
        self.cx, self.cy = 576.0, 512.0

    def _get_tf(self, target, source):
        try: return self._parent_node._tf_buffer.lookup_transform(target, source, Time()).transform
        except: return None

    def project_3d_to_2d(self, p_cam):
        """Projects a 3D point in camera frame to pixel coordinates."""
        if p_cam[2] <= 0: return None
        u = (self.fx * p_cam[0] / p_cam[2]) + self.cx
        v = (self.fy * p_cam[1] / p_cam[2]) + self.cy
        return int(u), int(v)

    def insert_cable(
        self,
        task: Task,
        get_observation: GetObservationCallback,
        move_robot: MoveRobotCallback,
        send_feedback: SendFeedbackCallback,
    ):
        name = "sc" if "sc" in task.port_name.lower() else "sfp"
        filename = f"{name}_template.png"
        
        if os.path.exists(filename):
            self.get_logger().info(f"Skipping {name}, file exists.")
            return True

        self.get_logger().info(f"--- CAPTURING {name.upper()} TEMPLATE ---")
        port_f = f"task_board/{task.target_module_name}/{task.port_name}_link"
        while not self._get_tf("base_link", port_f): self.sleep_for(0.2)
        
        # 1. Align and move to 12cm above
        p_tf = self._get_tf("base_link", port_f)
        t_tf = self._get_tf("base_link", f"{task.cable_name}/{task.plug_name}_link")
        g_tf = self._get_tf("base_link", "gripper/tcp")
        
        # Rotation math
        q_diff = quaternion_multiply([p_tf.rotation.w, p_tf.rotation.x, p_tf.rotation.y, p_tf.rotation.z], 
                                     quaternion_inverse([t_tf.rotation.w, t_tf.rotation.x, t_tf.rotation.y, t_tf.rotation.z]))
        target_q_raw = quaternion_multiply(q_diff, [g_tf.rotation.w, g_tf.rotation.x, g_tf.rotation.y, g_tf.rotation.z])
        target_q = Quaternion(w=target_q_raw[0], x=target_q_raw[1], y=target_q_raw[2], z=target_q_raw[3])
        off = [g_tf.translation.x - t_tf.translation.x, g_tf.translation.y - t_tf.translation.y, g_tf.translation.z - t_tf.translation.z]

        staging = Pose(position=Point(x=p_tf.translation.x+off[0], y=p_tf.translation.y+off[1], z=p_tf.translation.z+off[2]+0.12), orientation=target_q)
        for _ in range(40): self.set_pose_target(move_robot, staging); self.sleep_for(0.05)
        self.sleep_for(2.0)

        # 2. TF-Assisted Crop
        obs = get_observation()
        if obs:
            # Find where the port is in the camera frame
            cam_p = self._parent_node._tf_buffer.lookup_transform("center_camera/optical", port_f, Time()).transform
            u, v = self.project_3d_to_2d([cam_p.translation.x, cam_p.translation.y, cam_p.translation.z])
            
            img = np.frombuffer(obs.center_image.data, dtype=np.uint8).reshape(1024, 1152, 3)
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            
            # Crop a 100x100 area around the exact port pixel
            crop = img[v-50:v+50, u-50:u+50]
            if crop.size > 0:
                cv2.imwrite(filename, crop)
                self.get_logger().info(f"SUCCESS: Saved {filename} (at image center {u},{v})")
            else:
                self.get_logger().error("Crop failed! Port might be off-screen.")
        
        return True
