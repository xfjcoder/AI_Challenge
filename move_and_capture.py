import rclpy
from rclpy.node import Node
import cv2
import numpy as np
import time
from tf2_ros import Buffer, TransformListener
from rclpy.time import Time
from aic_model_interfaces.msg import Observation
from aic_control_interfaces.msg import MotionUpdate
from geometry_msgs.msg import Pose, Point, Quaternion

class MoveAndCapture(Node):
    def __init__(self):
        super().__init__('move_and_capture')
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        
        self.target_pub = self.create_publisher(MotionUpdate, '/aic_controller/target', 10)
        self.obs_sub = self.create_subscription(Observation, '/observation', self.obs_callback, 10)
        
        self.last_obs = None
        self.get_logger().info('MoveAndCapture Node Started.')

    def obs_callback(self, msg):
        self.last_obs = msg

    def move_to_port(self, port_frame):
        self.get_logger().info(f'Attempting to move to {port_frame}...')
        
        while rclpy.ok():
            try:
                # 1. Get current transforms
                p_tf = self.buffer.lookup_transform('base_link', port_frame, Time()).transform
                g_tf = self.buffer.lookup_transform('base_link', 'gripper/tcp', Time()).transform
                t_tf = self.buffer.lookup_transform('base_link', 'lc_sc_cable/sc_plug_link', Time()).transform # Assume SC cable for staging
                
                # 2. Hand-to-tip offset
                off = [g_tf.translation.x - t_tf.translation.x, 
                       g_tf.translation.y - t_tf.translation.y, 
                       g_tf.translation.z - t_tf.translation.z]

                # 3. Create target (12cm above)
                cmd = MotionUpdate()
                cmd.target_pose.position = Point(x=p_tf.translation.x+off[0], y=p_tf.translation.y+off[1], z=p_tf.translation.z+off[2]+0.12)
                cmd.target_pose.orientation = p_tf.rotation
                cmd.stiffness = [100.0]*6
                cmd.damping = [40.0]*6
                
                self.target_pub.publish(cmd)
                
                # Check if reached
                dist = np.sqrt((g_tf.translation.x - cmd.target_pose.position.x)**2 + 
                               (g_tf.translation.y - cmd.target_pose.position.y)**2)
                if dist < 0.005:
                    self.get_logger().info('Staging area reached.')
                    break
            except Exception as e:
                self.get_logger().warn(f'Waiting for TF: {e}')
            
            time.sleep(0.1)
            rclpy.spin_once(self, timeout_sec=0.1)

    def capture(self, name):
        self.get_logger().info(f'Capturing template for {name}...')
        time.sleep(2.0) # Wait for settling
        
        # Spin to get latest observation
        for _ in range(10): rclpy.spin_once(self, timeout_sec=0.1)
        
        if self.last_obs:
            img = np.frombuffer(self.last_obs.center_image.data, dtype=np.uint8).reshape(1024, 1152, 3)
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            
            # Crop 120x120 from center (576, 512)
            crop = img[452:572, 516:636]
            cv2.imwrite(f'{name}_template.png', crop)
            self.get_logger().info(f'Saved {name}_template.png')
        else:
            self.get_logger().error('No observation received!')

def main():
    rclpy.init()
    node = MoveAndCapture()
    
    # 1. Move to SC port and capture
    node.move_to_port('task_board/sc_mount_0/sc_port_link')
    node.capture('sc')
    
    # 2. Move to SFP port and capture
    node.move_to_port('task_board/nic_card_mount_0/sfp_port_0_link')
    node.capture('sfp')
    
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
