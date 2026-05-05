import time
import numpy as np
from rclpy.duration import Duration
from rclpy.time import Time
from tf2_ros import TransformException
from transforms3d._gohlketransforms import quaternion_multiply, quaternion_inverse

from aic_model.policy import (
    Policy,
    GetObservationCallback,
    MoveRobotCallback,
    SendFeedbackCallback,
)
from aic_model_interfaces.msg import Observation
from aic_task_interfaces.msg import Task
from geometry_msgs.msg import Point, Pose, Quaternion, Vector3, Wrench

class QualPolicy(Policy):
    def __init__(self, parent_node):
        super().__init__(parent_node)
        self.get_logger().info("QualPolicy: Baseline Logic Edition Initialized")
        self._tip_x_error_integrator = 0.0
        self._tip_y_error_integrator = 0.0
        self._max_integrator_windup = 0.05
        self._i_gain = 0.15

    def _wait_for_tf(self, target_frame: str, source_frame: str, timeout_sec: float = 10.0) -> bool:
        start = self.time_now()
        timeout = Duration(seconds=timeout_sec)
        while (self.time_now() - start) < timeout:
            try:
                self._parent_node._tf_buffer.lookup_transform(target_frame, source_frame, Time())
                return True
            except TransformException:
                self.sleep_for(0.1)
        return False

    def calc_gripper_pose(self, port_tf, tip_tf, grip_tf, z_offset, position_fraction=1.0):
        # 1. Rotation Alignment
        q_port = [port_tf.rotation.w, port_tf.rotation.x, port_tf.rotation.y, port_tf.rotation.z]
        q_tip = [tip_tf.rotation.w, tip_tf.rotation.x, tip_tf.rotation.y, tip_tf.rotation.z]
        q_grip = [grip_tf.rotation.w, grip_tf.rotation.x, grip_tf.rotation.y, grip_tf.rotation.z]
        
        q_diff = quaternion_multiply(q_port, quaternion_inverse(q_tip))
        target_q_raw = quaternion_multiply(q_diff, q_grip)

        # 2. Integration
        tip_x_error = port_tf.translation.x - tip_tf.translation.x
        tip_y_error = port_tf.translation.y - tip_tf.translation.y
        
        self._tip_x_error_integrator = np.clip(
            self._tip_x_error_integrator + tip_x_error,
            -self._max_integrator_windup,
            self._max_integrator_windup,
        )
        self._tip_y_error_integrator = np.clip(
            self._tip_y_error_integrator + tip_y_error,
            -self._max_integrator_windup,
            self._max_integrator_windup,
        )

        # 3. Position Calculation (Port + IntegratorCorrection - TipToGripOffset)
        # We find the target gripper position that puts the tip at (Port + z_offset)
        # Tip_Target = Port + [integrator_x, integrator_y, z_offset]
        # Grip_Target = Tip_Target + (Grip_Current - Tip_Current)
        
        target_x = port_tf.translation.x + self._i_gain * self._tip_x_error_integrator
        target_y = port_tf.translation.y + self._i_gain * self._tip_y_error_integrator
        
        # Grip to Tip Z offset
        plug_tip_gripper_offset_z = grip_tf.translation.z - tip_tf.translation.z
        target_z = port_tf.translation.z + z_offset + plug_tip_gripper_offset_z

        # Blend with current position for smoothness
        blend_x = position_fraction * target_x + (1.0 - position_fraction) * grip_tf.translation.x
        blend_y = position_fraction * target_y + (1.0 - position_fraction) * grip_tf.translation.y
        blend_z = position_fraction * target_z + (1.0 - position_fraction) * grip_tf.translation.z

        return Pose(
            position=Point(x=blend_x, y=blend_y, z=blend_z),
            orientation=Quaternion(w=target_q_raw[0], x=target_q_raw[1], y=target_q_raw[2], z=target_q_raw[3])
        ), tip_x_error, tip_y_error

    def insert_cable(
        self,
        task: Task,
        get_observation: GetObservationCallback,
        move_robot: MoveRobotCallback,
        send_feedback: SendFeedbackCallback,
    ):
        self.get_logger().info(f"--- Task {task.id}: BASELINE LOGIC START ---")
        self._tip_x_error_integrator = 0.0
        self._tip_y_error_integrator = 0.0
        
        port_f = f"task_board/{task.target_module_name}/{task.port_name}_link"
        tip_f = f"{task.cable_name}/{task.plug_name}_link"
        grip_f = "gripper/tcp"

        if not self._wait_for_tf("base_link", port_f): return False
        if not self._wait_for_tf("base_link", tip_f): return False

        # Phase 1: Smooth Interpolation to Approach Height (20cm above)
        send_feedback("Approaching...")
        for t in range(0, 100):
            try:
                p, tip, g = [self._parent_node._tf_buffer.lookup_transform("base_link", f, Time()).transform for f in [port_f, tip_f, grip_f]]
                interp = t / 100.0
                cmd_pose, _, _ = self.calc_gripper_pose(p, tip, g, 0.20, position_fraction=interp)
                self.set_pose_target(move_robot, cmd_pose, stiffness=[100]*6)
            except: pass
            self.sleep_for(0.05)

        # Phase 2: Steady Descent and Insertion
        send_feedback("Inserting...")
        z_offset = 0.20
        target_z = -0.015 # Descent depth
        
        while z_offset > target_z:
            try:
                p, tip, g = [self._parent_node._tf_buffer.lookup_transform("base_link", f, Time()).transform for f in [port_f, tip_f, grip_f]]
                cmd_pose, ex, ey = self.calc_gripper_pose(p, tip, g, z_offset)

                if int(z_offset*1000) % 10 == 0:
                    self.get_logger().info(f"[DEBUG] Z: {z_offset:.3f} | XY Err: {ex:.4f}, {ey:.4f}")

                # Maintain firm control during push
                self.set_pose_target(move_robot, cmd_pose, 
                                     stiffness=[100.0, 100.0, 150.0, 50.0, 50.0, 50.0])
                
                z_offset -= 0.0005 # 0.5mm steps
            except: pass
            self.sleep_for(0.05)

        self.get_logger().info(f"--- Task {task.id}: FINISHED ---")
        send_feedback("Done!")
        self.sleep_for(1.0)
        return True
