import rclpy
from rclpy.node import Node
from tf2_ros import Buffer, TransformListener
import time

rclpy.init()
node = Node('local_checker')
buffer = Buffer()
listener = TransformListener(buffer, node)
time.sleep(2)
print("--- NODES I CAN SEE ---")
print(node.get_node_names())
print("--- FRAMES I CAN SEE ---")
print(buffer.all_frames_as_yaml())
rclpy.shutdown()
