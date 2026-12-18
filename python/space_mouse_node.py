#!/usr/bin/env python3
"""Publish SpaceMouse XYZ and roll/pitch/yaw as sensor_msgs/Joy."""
import sys
sys.path.append('/opt/python')
import pyspacemouse as psm
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Joy


class SpaceMouse(Node):
    def __init__(self):
        super().__init__('spacemouse_joy')
        rate = self.declare_parameter('rate', 2000).value
        depth = self.declare_parameter('queue_size', 1).value
        if rate <= 0 or depth < 1:
            raise ValueError('rate and queue_size must be positive')
        self.pub = self.create_publisher(Joy, 'sp_joy', depth)
        self.device = psm.open(callback=self.callback)
        self.timer = self.create_timer(1.0 / rate, self.poll)

    def poll(self):
        self.device.read()

    def callback(self, data):
        msg = Joy()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.axes = list(map(float, (data.x, data.y, data.z, data.roll, data.pitch, data.yaw)))
        msg.buttons = list(map(int, data.buttons))
        self.pub.publish(msg)


if __name__ == '__main__':
    rclpy.init()
    node = SpaceMouse()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.device.close()
        node.destroy_node()
        rclpy.try_shutdown()
