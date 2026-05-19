import rclpy
from rclpy.node import Node
import cv2
import numpy as np
import time
from tf2_ros import Buffer, TransformListener
from rclpy.time import Time
from aic_model_interfaces.msg import Observation
from aic_control_interfaces.msg import MotionUpdate, TrajectoryGenerationMode
from geometry_msgs.msg import Point, Pose, Quaternion
from std_msgs.msg import Header

class QuickCapture(Node):
    def __init__(self):
        super().__init__('quick_capture')
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.target_pub = self.create_publisher(MotionUpdate, '/aic_controller/pose_commands', 10)
        self.obs_sub = self.create_subscription(Observation, 'observations', self.obs_callback, 10)
        self.last_obs = None
        self.initial_z = None
        self.initial_q = None
        self.get_logger().info('QuickCapture (Spawn-Relative) Initialized.')
        
    def obs_callback(self, msg): self.last_obs = msg

    def capture_at_port(self, port_frame, name):
        self.get_logger().info(f'--- TARGETING: {port_frame} ---')
        
        # 1. Capture initial height and orientation once
        while rclpy.ok() and (self.initial_z is None):
            try:
                t_g = self.buffer.lookup_transform('base_link', 'gripper/tcp', Time()).transform
                self.initial_z = t_g.translation.z
                self.initial_q = t_g.rotation
                self.get_logger().info(f'Locked Z-height at {self.initial_z:.3f}m')
            except:
                rclpy.spin_once(self, timeout_sec=0.1)

        while rclpy.ok():
            try:
                now = Time()
                t_p = self.buffer.lookup_transform('base_link', port_frame, now).transform
                t_c = self.buffer.lookup_transform('base_link', 'center_camera/optical', now).transform
                t_g = self.buffer.lookup_transform('base_link', 'gripper/tcp', now).transform
                
                # 2. Camera-to-Target Error in XY
                err_x = t_p.translation.x - t_c.translation.x
                err_y = t_p.translation.y - t_c.translation.y
                
                cmd = MotionUpdate()
                cmd.header = Header(frame_id='base_link', stamp=self.get_clock().now().to_msg())
                
                # Command current Z + Error
                cmd.pose.position = Point(
                    x=t_g.translation.x + err_x,
                    y=t_g.translation.y + err_y,
                    z=self.initial_z
                )
                cmd.pose.orientation = self.initial_q
                
                cmd.target_stiffness = np.diag([100.0, 100.0, 100.0, 50.0, 50.0, 50.0]).flatten().tolist()
                cmd.target_damping = np.diag([35.0]*6).flatten().tolist()
                cmd.trajectory_generation_mode.mode = TrajectoryGenerationMode.MODE_POSITION
                self.target_pub.publish(cmd)

                # 3. Success check
                dist = np.sqrt(err_x**2 + err_y**2)
                if dist < 0.008:
                    self.get_logger().info('Centered. Snapping...')
                    time.sleep(3.0)
                    break
            except: pass
            rclpy.spin_once(self, timeout_sec=0.1)

        # 4. Save templates
        if self.last_obs:
            img = np.frombuffer(self.last_obs.center_image.data, dtype=np.uint8).reshape(1024, 1152, 3)
            img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            # Center crop
            crop = img_bgr[512-80:512+80, 576-80:576+80]
            cv2.imwrite(f'{name}_template.png', crop)
            cv2.imwrite(f'debug_full_{name}.png', img_bgr)
            self.get_logger().info(f'SUCCESS: Saved {name}_template.png')

def main():
    rclpy.init()
    node = QuickCapture()
    node.capture_at_port('task_board/nic_card_mount_0/sfp_port_0_link', 'sfp')
    node.capture_at_port('task_board/sc_port_0/sc_port_link', 'sc')
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__': main()
