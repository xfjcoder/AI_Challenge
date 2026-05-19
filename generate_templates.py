import rclpy
from rclpy.node import Node
import cv2
import numpy as np
import os
from aic_model_interfaces.msg import Observation

class TemplateGenerator(Node):
    def __init__(self):
        super().__init__('template_generator')
        self.subscription = self.create_subscription(
            Observation,
            '/observation',
            self.listener_callback,
            10)
        self.get_logger().info('Template Generator started. Waiting for /observation...')

    def listener_callback(self, msg):
        try:
            # Convert ROS Image to OpenCV BGR
            img = np.frombuffer(msg.center_image.data, dtype=np.uint8).reshape(
                msg.center_image.height, msg.center_image.width, 3
            )
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            
            # center of image is (576, 512)
            # SC Template (approx 120x120)
            sc_template = img[452:572, 516:636]
            
            # SFP Template (approx 60x60)
            sfp_template = img[482:542, 546:606]
            
            cv2.imwrite('sc_template.png', sc_template)
            cv2.imwrite('sfp_template.png', sfp_template)
            
            self.get_logger().info('Success! Templates saved to current directory.')
            self.get_logger().info('Check sc_template.png and sfp_template.png')
            
            # Exit after successful capture
            os._exit(0)
        except Exception as e:
            self.get_logger().error(f'Failed to process image: {e}')

def main(args=None):
    rclpy.init(args=args)
    template_generator = TemplateGenerator()
    rclpy.spin(template_generator)
    template_generator.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
