import rclpy
from rclpy.node import Node
from tf2_ros import Buffer, TransformListener
import time

def main():
    rclpy.init()
    node = Node('frame_finder')
    buffer = Buffer()
    listener = TransformListener(buffer, node)
    
    print("\n[INFO] Searching for all available TF frames for 3 seconds...")
    time.sleep(3.0)
    
    # Force a few spins to populate the buffer
    for _ in range(10):
        rclpy.spin_once(node, timeout_sec=0.1)
        
    frames_yaml = buffer.all_frames_as_yaml()
    
    print("\n" + "="*50)
    print("   ALL DETECTED TF FRAMES")
    print("="*50)
    if not frames_yaml or frames_yaml == "{}":
        print("NO FRAMES DETECTED! Check if simulation is running.")
    else:
        print(frames_yaml)
    print("="*50)
    
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
