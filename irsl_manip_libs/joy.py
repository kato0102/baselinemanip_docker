"""Nonblocking Joy subscription for Choreonoid/Jupyter sessions."""
from threading import Thread

import rclpy
from rclpy.executors import SingleThreadedExecutor, ExternalShutdownException
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Joy


class JoyListener:
    def __init__(self, topic, callback):
        if not rclpy.ok():
            rclpy.init(args=[])
        self.node = rclpy.create_node('irsl_joy')
        self.sub = self.node.create_subscription(Joy, topic, callback, qos_profile_sensor_data)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.thread = Thread(target=self._spin, daemon=True)
        self.thread.start()

    def _spin(self):
        try:
            self.executor.spin()
        except ExternalShutdownException:
            pass

    def close(self):
        self.executor.shutdown()
        self.thread.join()
        self.node.destroy_node()
