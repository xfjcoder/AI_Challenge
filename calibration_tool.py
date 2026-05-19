import sys
import time
import threading
import rclpy
import numpy as np
import cv2
from rclpy.node import Node
from tf2_ros import Buffer, TransformListener
from rclpy.time import Time
from aic_control_interfaces.msg import (
    MotionUpdate,
    TrajectoryGenerationMode,
    TargetMode,
)
from aic_control_interfaces.srv import ChangeTargetMode
from aic_model_interfaces.msg import Observation
from geometry_msgs.msg import Point, Pose, Quaternion, Vector3, Wrench
from std_msgs.msg import Header

class CalibrationTool(Node):
    def __init__(self):
        super().__init__("calibration_tool")
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        
        self.motion_pub = self.create_publisher(MotionUpdate, "/aic_controller/pose_commands", 10)
        self.mode_client = self.create_client(ChangeTargetMode, "/aic_controller/change_target_mode")
        self.obs_sub = self.create_subscription(Observation, "/observations", self.obs_callback, 10)
        
        # Basler acA2440-20gc Intrinsics
        self.fx, self.fy = 1236.631668, 1236.631469
        self.cx, self.cy = 576.0, 512.0
        
        self.last_img = None
        self.capture_count = 0
        self.get_logger().info("Unified Calibration Tool: TIP FOCUS Edition.")

    def obs_callback(self, msg):
        try:
            img = np.frombuffer(msg.center_image.data, dtype=np.uint8).reshape(1024, 1152, 3)
            self.last_img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        except: pass

    def nudge(self, dx, dy, dz):
        try:
            t = self.buffer.lookup_transform('base_link', 'gripper/tcp', Time()).transform
            cmd = MotionUpdate()
            cmd.header = Header(frame_id='base_link', stamp=self.get_clock().now().to_msg())
            cmd.pose.position = Point(x=t.translation.x + dx, y=t.translation.y + dy, z=t.translation.z + dz)
            cmd.pose.orientation = t.rotation
            cmd.target_stiffness = np.diag([200.0, 200.0, 200.0, 50.0, 50.0, 50.0]).flatten().tolist()
            cmd.trajectory_generation_mode.mode = TrajectoryGenerationMode.MODE_POSITION
            self.motion_pub.publish(cmd)
        except: pass

    def get_calibration_data(self):
        # Frame names prioritizing the TIP
        tips = [
            'cable_0/sfp_tip_link', 
            'cable_0/sc_tip_link',
            'cable_0/lc_tip_link',
            'cable_0/plug_tip_link'
        ]
        
        h_cam = 0.0
        try:
            t_base_cam = self.buffer.lookup_transform('base_link', 'center_camera/optical', Time()).transform
            h_cam = t_base_cam.translation.z
        except: pass

        for tip in tips:
            try:
                t_cam_tip = self.buffer.lookup_transform('center_camera/optical', tip, Time()).transform
                z = t_cam_tip.translation.z
                if z <= 0: continue
                u = (self.fx * t_cam_tip.translation.x / z) + self.cx
                v = (self.fy * t_cam_tip.translation.y / z) + self.cy
                return (int(u), int(v)), h_cam, tip
            except: pass
            
        return None, h_cam, "WAITING FOR TIP..."

def main():
    rclpy.init()
    node = CalibrationTool()
    
    # Ensure Cartesian Mode
    req = ChangeTargetMode.Request()
    req.target_mode.mode = TargetMode.MODE_CARTESIAN
    if node.mode_client.wait_for_service(3.0):
        node.mode_client.call_async(req)
    
    def gui_loop():
        print("\n" + "="*50)
        print("   UNIFIED CALIBRATION & CAPTURE TOOL (TIP FOCUS)")
        print("="*50)
        print(" w/s/a/d : Move XY")
        print(" r/f     : Move Z")
        print(" L       : (Wait) Robot is ready for nudge")
        print(" c       : CAPTURE TEMPLATE (200x200 crop)")
        print(" ESC     : Quit")
        print("="*50)
        
        while rclpy.ok():
            if node.last_img is not None:
                display = node.last_img.copy()
                golden_px, h, tip_name = node.get_calibration_data()
                
                # Bright HUD
                cv2.rectangle(display, (0,0), (1152, 110), (255,255,255), -1)
                cv2.putText(display, f"CAMERA Z: {h:.3f}m (Board ~1.14m)", (20, 45), 0, 1.0, (0,0,0), 2)
                cv2.putText(display, f"STATUS: {tip_name}", (20, 90), 0, 0.8, (0,0,255), 2)
                
                if golden_px:
                    cv2.drawMarker(display, golden_px, (0, 0, 255), cv2.MARKER_CROSS, 60, 3)
                    cv2.putText(display, f"TIP GOLDEN: {golden_px}", (550, 45), 0, 1.2, (0,0,255), 3)
                
                cv2.imshow("CALIBRATION TOOL", cv2.resize(display, (960, 853)))
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('w'): node.nudge(0, -0.005, 0)
                elif key == ord('s'): node.nudge(0, 0.005, 0)
                elif key == ord('a'): node.nudge(-0.005, 0, 0)
                elif key == ord('d'): node.nudge(0.005, 0, 0)
                elif key == ord('r'): node.nudge(0, 0, 0.005)
                elif key == ord('f'): node.nudge(0, 0, -0.005)
                elif key == ord('c'):
                    fn = f"calib_template_{node.capture_count}.png"
                    crop = node.last_img[512-100:512+100, 576-100:576+100]
                    cv2.imwrite(fn, crop)
                    print(f"[SAVED] {fn} (Tip Pixel: {golden_px})")
                    node.capture_count += 1
                elif key == 27: rclpy.shutdown()
            time.sleep(0.01)

    t = threading.Thread(target=gui_loop, daemon=True)
    t.start()
    try: rclpy.spin(node)
    except: pass
    finally: cv2.destroyAllWindows(); rclpy.shutdown()

if __name__ == "__main__": main()
