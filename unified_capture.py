import sys
import time
import threading
import rclpy
import numpy as np
import cv2
from rclpy.node import Node
from aic_control_interfaces.msg import (
    MotionUpdate,
    TrajectoryGenerationMode,
    TargetMode,
)
from aic_control_interfaces.srv import ChangeTargetMode
from aic_model_interfaces.msg import Observation
from geometry_msgs.msg import Point, Pose, Quaternion, Wrench, Vector3
from std_msgs.msg import Header
from tf2_ros import Buffer, TransformListener
from rclpy.time import Time

class UnifiedCaptureNode(Node):
    def __init__(self):
        super().__init__("unified_capture_node")
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        
        self.motion_pub = self.create_publisher(MotionUpdate, "/aic_controller/pose_commands", 10)
        self.mode_client = self.create_client(ChangeTargetMode, "/aic_controller/change_target_mode")
        self.obs_sub = self.create_subscription(Observation, "observations", self.obs_callback, 10)
        
        self.last_img = None
        self.capture_count = 0
        self.get_logger().info("GUI Capture Tool Initialized.")

    def obs_callback(self, msg):
        img = np.frombuffer(msg.center_image.data, dtype=np.uint8).reshape(1024, 1152, 3)
        self.last_img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    def nudge(self, dx, dy, dz):
        try:
            # 1. Get current pose
            t = self.buffer.lookup_transform('base_link', 'gripper/tcp', Time()).transform
            
            # 2. Build target
            cmd = MotionUpdate()
            cmd.header = Header(frame_id='base_link', stamp=self.get_clock().now().to_msg())
            cmd.pose.position = Point(x=t.translation.x + dx, y=t.translation.y + dy, z=t.translation.z + dz)
            cmd.pose.orientation = t.rotation
            
            # Use high stiffness for precise nudges
            cmd.target_stiffness = np.diag([200.0, 200.0, 200.0, 50.0, 50.0, 50.0]).flatten().tolist()
            cmd.target_damping = np.diag([40.0]*6).flatten().tolist()
            cmd.trajectory_generation_mode.mode = TrajectoryGenerationMode.MODE_POSITION
            self.motion_pub.publish(cmd)
        except: pass

    def level_gripper(self):
        try:
            t = self.buffer.lookup_transform('base_link', 'gripper/tcp', Time()).transform
            cmd = MotionUpdate()
            cmd.header = Header(frame_id='base_link', stamp=self.get_clock().now().to_msg())
            cmd.pose.position = t.translation
            # Force "Look Down" orientation [W,X,Y,Z] = [0, 1, 0, 0]
            cmd.pose.orientation = Quaternion(w=0.0, x=1.0, y=0.0, z=0.0)
            cmd.target_stiffness = np.diag([200.0]*6).flatten().tolist()
            cmd.trajectory_generation_mode.mode = TrajectoryGenerationMode.MODE_POSITION
            self.motion_pub.publish(cmd)
            print("[ACTION] Leveling Gripper...")
        except: pass

    def go_to_staging(self):
        try:
            # Move to 12cm above board center
            cmd = MotionUpdate()
            cmd.header = Header(frame_id='base_link', stamp=self.get_clock().now().to_msg())
            cmd.pose.position = Point(x=0.25, y=0.0, z=1.26) # 1.14m + 0.12m
            cmd.pose.orientation = Quaternion(w=0.0, x=1.0, y=0.0, z=0.0)
            cmd.target_stiffness = np.diag([100.0]*6).flatten().tolist()
            cmd.trajectory_generation_mode.mode = TrajectoryGenerationMode.MODE_POSITION
            self.motion_pub.publish(cmd)
            print("[ACTION] Moving to 12cm Staging...")
        except: pass

def main():
    rclpy.init()
    node = UnifiedCaptureNode()
    
    # Ensure Cartesian Mode
    req = ChangeTargetMode.Request()
    req.target_mode.mode = TargetMode.MODE_CARTESIAN
    while not node.mode_client.wait_for_service(1.0): pass
    node.mode_client.call_async(req)
    
    # GUI Thread
    def gui_loop():
        print("\n" + "="*40)
        print("GUI PRECISION CAPTURE TOOL")
        print("="*40)
        print("w/s/a/d : Move XY (0.5cm nudge)")
        print("r/f     : Move Z  (0.5cm nudge)")
        print("L       : Level Gripper (Look straight down)")
        print("c       : CAPTURE TEMPLATE")
        print("ESC     : Quit")
        print("="*40)
        
        while rclpy.ok():
            if node.last_img is not None:
                display = node.last_img.copy()
                # Crosshair
                cv2.line(display, (576, 0), (576, 1024), (0, 0, 255), 2)
                cv2.line(display, (0, 512), (1152, 512), (0, 0, 255), 2)
                # Crop Box - 200x200
                cv2.rectangle(display, (576-100, 512-100), (576+100, 512+100), (0, 255, 0), 2)
                
                cv2.imshow("GUI Capture", cv2.resize(display, (800, 711)))
                key = cv2.waitKey(1) & 0xFF
                
                step = 0.005 # 5mm nudge
                if key == ord('w'): node.nudge(0, -step, 0)
                elif key == ord('s'): node.nudge(0, step, 0)
                elif key == ord('a'): node.nudge(-step, 0, 0)
                elif key == ord('d'): node.nudge(step, 0, 0)
                elif key == ord('r'): node.nudge(0, 0, step)
                elif key == ord('f'): node.nudge(0, 0, -step)
                elif key == ord('l'): node.level_gripper()
                elif key == ord('c'):
                    node.capture_count += 1
                    fn = f"manual_template_{node.capture_count}.png"
                    # Capture 200x200 crop
                    crop = node.last_img[512-100:512+100, 576-100:576+100]
                    cv2.imwrite(fn, crop)
                    print(f"[SAVED] {fn}")
                elif key == 27: # ESC
                    rclpy.shutdown()
            time.sleep(0.01)

    t = threading.Thread(target=gui_loop, daemon=True)
    t.start()
    
    try:
        rclpy.spin(node)
    except: pass
    finally:
        cv2.destroyAllWindows()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
