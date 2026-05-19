import rclpy
from rclpy.node import Node
from tf2_ros import Buffer, TransformListener
from rclpy.time import Time

rclpy.init()
node = Node('world_mapper')
buffer = Buffer()
listener = TransformListener(buffer, node)
import time
time.sleep(2.0)
try:
    # 1. Where is the board?
    t = buffer.lookup_transform('base_link', 'task_board/task_board_base_link',
      Time()).transform
    print(f'BOARD SURFACE Z: {t.translation.z:.3f}m')
        
    # 2. Where is the robot camera right now?
    c = buffer.lookup_transform('base_link', 'center_camera/optical',
      Time()).transform
    print(f'CAMERA CURRENT Z: {c.translation.z:.3f}m')
        
    # 3. Calculated Distance:
    print(f'PHYSICAL GAP: {c.translation.z - t.translation.z:.3f}m')
except Exception as e:
    print(f'Error: {e}')
rclpy.shutdown()
