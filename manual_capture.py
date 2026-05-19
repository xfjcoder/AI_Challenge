import rclpy
from rclpy.node import Node
import cv2
import numpy as np
import threading
import time
from aic_model_interfaces.msg import Observation

class ManualCapture(Node):
    def __init__(self):
        super().__init__('manual_capture')
        self.obs_sub = self.create_subscription(
            Observation, 
            'observations', 
            self.obs_callback, 
            10
        )
        self.last_img = None
        self.get_logger().info('Manual Capture Node Ready.')

    def obs_callback(self, msg):
        # Center image is 1152x1024 RGB
        img = np.frombuffer(msg.center_image.data, dtype=np.uint8).reshape(1024, 1152, 3)
        self.last_img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

def main():
    rclpy.init()
    node = ManualCapture()
    
    # Run ROS in the background so it never stops updating
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()
    
    print("\n" + "="*40)
    print("ENHANCED MANUAL CAPTURE")
    print("="*40)
    print("1. Use your teleop tool to move the arm.")
    print("2. Look for the 'Live Centering' window.")
    print("3. Align the port inside the RED CROSSHAIR.")
    print("4. Press 's' (on the image window) to Save.")
    print("5. Press 'q' (on the image window) to Quit.")
    print("="*40)

    targets = [('sfp_template.png', 'SFP PORT'), ('sc_template.png', 'SC PORT')]
    
    for filename, label in targets:
        print(f"\n>>> NOW TARGETING: {label}")
        while True:
            if node.last_img is not None:
                # Create a drawing copy
                display = node.last_img.copy()
                
                # DRAW LIVE CROSSHAIR (Red)
                cv2.line(display, (576, 0), (576, 1024), (0, 0, 255), 2)
                cv2.line(display, (0, 512), (1152, 512), (0, 0, 255), 2)
                
                # DRAW CROP BOX (Green) - 140x140
                cv2.rectangle(display, (576-70, 512-70), (576+70, 512+70), (0, 255, 0), 2)
                
                # Text labels
                cv2.putText(display, f"ALIGNING: {label}", (50, 60), 
                            cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 0), 4)
                cv2.putText(display, "Press 's' to Save current view", (50, 120), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)

                # Show a scaled-down version so it fits on screen
                cv2.imshow("Live Centering", cv2.resize(display, (800, 711)))
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('s'):
                    # Capture the high-res crop from the original image
                    crop = node.last_img[512-70:512+70, 576-70:576+70]
                    cv2.imwrite(filename, crop)
                    # Also save a full-size debug image
                    cv2.imwrite(f"debug_full_{filename}", display)
                    print(f"SUCCESS: Saved {filename}")
                    break
                elif key == ord('q'):
                    print("Exiting.")
                    return
            else:
                time.sleep(0.1)

    print("\nAll templates captured. Cleaning up...")
    cv2.destroyAllWindows()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
