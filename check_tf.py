import rclpy
from rclpy.node import Node
from tf2_ros import Buffer, TransformListener
from rclpy.time import Time
import numpy as np
import time

class CalibProbe(Node):
    def __init__(self):
        super().__init__('calib_probe')
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        
        # Basler acA2440-20gc with Edmunds lens 58-000 Intrinsics
        # These are fixed simulation constants
        self.fx, self.fy = 1236.631668, 1236.631469
        self.cx, self.cy = 576.0, 512.0
        self.get_logger().info('Calibration Probe Node Started.')

    def get_pixel(self, target_frame):
        try:
            # We look up where the plug tip is relative to the camera's optical eye
            now = Time()
            # Note: frame names change based on cable type. 
            # We check for SFP first, then SC.
            t = self.buffer.lookup_transform('center_camera/optical', target_frame, now).transform
            
            # Pinhole Camera Projection:
            # u = (fx * x / z) + cx
            # v = (fy * y / z) + cy
            u = (self.fx * t.translation.x / t.translation.z) + self.cx
            v = (self.fy * t.translation.y / t.translation.z) + self.cy
            
            return (u, v), (t.translation.x, t.translation.y, t.translation.z)
        except Exception as e:
            return None, None

def main():
    rclpy.init()
    node = CalibProbe()
    
    # Common cable tip frames in this challenge
    tips = ['lc_sc_cable/sc_plug_link', 'sfp_sc_cable/sfp_module_link']
    
    print('\n' + '='*40)
    print('   SYSTEMATIC HARDWARE CALIBRATION')
    print('='*40)
    print('Instructions:')
    print('1. Ensure Gazebo simulation is running.')
    print('2. Ensure ground_truth:=true is set.')
    print('3. Move the robot arm to different heights above the board.')
    print('='*40)

    try:
        while rclpy.ok():
            found = False
            for tip in tips:
                px, pos = node.get_pixel(tip)
                if px:
                    print(f'\r[FOUND] {tip}')
                    print(f'   3D Dist (Cam -> Tip): {pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f}')
                    print(f'   GOLDEN PIXEL (U, V) : ({px[0]:.2f}, {px[1]:.2f})')
                    found = True
                    break
            
            if not found:
                print('\r[WAITING] Scanning for cable tip TF...', end='')
                
            rclpy.spin_once(node, timeout_sec=0.5)
            time.sleep(1.0)
            
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
