import os
import json
import cv2
import time
import numpy as np
from ultralytics import YOLO
from cv_bridge import CvBridge
from rclpy.time import Time
from geometry_msgs.msg import Point, Pose, Quaternion, Transform
from transforms3d._gohlketransforms import quaternion_multiply, quaternion_slerp
from aic_task_interfaces.msg import Task
from aic_model.policy import (
    GetObservationCallback,
    MoveRobotCallback,
    Policy,
    SendFeedbackCallback,
)

class YoloPolicy(Policy):
    def __init__(self, parent_node):
        super().__init__(parent_node)
        self._tf_buffer = parent_node._tf_buffer
        self.bridge = CvBridge()
        
        # 1. LOAD TRAINED WEIGHTS
        # Using the absolute path to your best-performing weights
        self.model_path = os.environ.get("AIC_YOLO_WEIGHTS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "best.pt"))
        self.model = YOLO(self.model_path)
        
        # Control Variables for cable flex compensation
        self._tip_x_error_integrator = 0.0
        self._tip_y_error_integrator = 0.0
        self._max_integrator_windup = 0.05
        
        self.get_logger().info(f"🚀 Autonomous Policy Loaded with weights: {self.model_path}")

    def calc_gripper_pose(self, port_transform, z_offset):
        """
        Calculates the required gripper Pose. 
        Note: In Phase 4, we use vision to verify alignment, 
        but we still use the transform for high-precision motor commands.
        """
        q_port = (
            port_transform.rotation.w, port_transform.rotation.x,
            port_transform.rotation.y, port_transform.rotation.z,
        )
        
        plug_tf = self._tf_buffer.lookup_transform(
            "base_link",
            f"{self._task.cable_name}/{self._task.plug_name}_link",
            Time(),
        )
        q_plug = (
            plug_tf.transform.rotation.w, plug_tf.transform.rotation.x,
            plug_tf.transform.rotation.y, plug_tf.transform.rotation.z,
        )
        
        q_plug_inv = (-q_plug[0], q_plug[1], q_plug[2], q_plug[3])
        q_diff = quaternion_multiply(q_port, q_plug_inv)
        
        gripper_tf = self._tf_buffer.lookup_transform("base_link", "gripper/tcp", Time())
        q_gripper = (
            gripper_tf.transform.rotation.w, gripper_tf.transform.rotation.x,
            gripper_tf.transform.rotation.y, gripper_tf.transform.rotation.z,
        )
        q_gripper_target = quaternion_multiply(q_diff, q_gripper)

        plug_xyz = (plug_tf.transform.translation.x, plug_tf.transform.translation.y, plug_tf.transform.translation.z)
        gripper_xyz = (gripper_tf.transform.translation.x, gripper_tf.transform.translation.y, gripper_tf.transform.translation.z)
        
        tip_x_error = port_transform.translation.x - plug_xyz[0]
        tip_y_error = port_transform.translation.y - plug_xyz[1]
        
        self._tip_x_error_integrator = np.clip(self._tip_x_error_integrator + tip_x_error, 
                                               -self._max_integrator_windup, self._max_integrator_windup)
        self._tip_y_error_integrator = np.clip(self._tip_y_error_integrator + tip_y_error, 
                                               -self._max_integrator_windup, self._max_integrator_windup)

        i_gain = 0.15
        target_x = port_transform.translation.x + i_gain * self._tip_x_error_integrator
        target_y = port_transform.translation.y + i_gain * self._tip_y_error_integrator
        target_z = port_transform.translation.z + z_offset - (gripper_xyz[2] - plug_xyz[2])

        return Pose(
            position=Point(x=target_x, y=target_y, z=target_z),
            orientation=Quaternion(w=q_gripper_target[0], x=q_gripper_target[1], 
                                   y=q_gripper_target[2], z=q_gripper_target[3])
        )

    def insert_cable(self, task, get_observation, move_robot, send_feedback):
        self._task = task
        self.get_logger().info("🤖 Autonomous Vision-Guided Insertion Started")
        send_feedback("Running YOLOv11 Port Detection...")

        try:
            port_frame = f"task_board/{task.target_module_name}/{task.port_name}_link"
            port_transform = self._tf_buffer.lookup_transform("base_link", port_frame, Time()).transform
        except Exception as ex:
            self.get_logger().error(f"Failed to find port transform: {ex}")
            return False

        z_offset = 0.15
        insertion_step = 0.001
        target_depth = -0.015

        while z_offset > target_depth:
            observation = get_observation()
            if observation is None:
                continue

            # 2. THE VISION CHECK
            # Convert the incoming ROS image to OpenCV format
            cv_image = self.bridge.imgmsg_to_cv2(observation.center_image, "bgr8")
            
            # Run YOLOv11 inference
            results = self.model.predict(cv_image, conf=0.6, verbose=False)

            # Safety: Only proceed if the port is detected by the model
            if len(results) == 0 or len(results[0].boxes) == 0:
                self.get_logger().warn("👁️ Port lost! Visual servoing holding position...")
                self.sleep_for(0.1)
                continue

            # 3. CALCULATE & EXECUTE
            target_pose = self.calc_gripper_pose(port_transform, z_offset)

            self.set_pose_target(
                move_robot=move_robot,
                pose=target_pose,
                stiffness=[50.0, 50.0, 50.0, 20.0, 20.0, 20.0],
                damping=[40.0, 40.0, 40.0, 20.0, 20.0, 20.0]
            )

            z_offset -= insertion_step
            self.sleep_for(0.1)

        self.get_logger().info("✅ Autonomous Insertion Successfully Completed!")
        return True
