"""ROS 2 CDR relay. Only import in the ROS process."""
import os
import signal
from pathlib import Path

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.signals import SignalHandlerOptions
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.serialization import deserialize_message, serialize_message

from .irsl_iceoryx2 import PubIce, SubIce


class sendToROS(PubIce):
    def __init__(self, ice_name, msg_class):
        super().__init__(ice_name)
        self.msg_class = msg_class

    def sendMsg(self, msg):
        self.sendData(serialize_message(msg))


class recvFromROS(SubIce):
    def __init__(self, ice_name, msg_class):
        super().__init__(ice_name)
        self.msg_class = msg_class

    def _decode(self, buf):
        if buf is not None:
            return deserialize_message(buf.getvalue(), self.msg_class)

    def getMsg(self):
        return self._decode(self.getData())

    def getLastMsg(self):
        return self._decode(self.getLastData())


class PublisherRelay:
    def attach(self, node):
        self.pub = node.create_publisher(self.msg_class, self.topic_name, 1)
        self.timer = node.create_timer(node.get_parameter('poll_period').value, self.publish)

    def publish(self):
        msg = self.getLastMsg()
        if msg is not None:
            self.pub.publish(msg)


class SubscriberRelay:
    def attach(self, node):
        # BEST_EFFORT subscribers also accept RELIABLE publishers.
        qos = QoSProfile(depth=self.queue_size, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.sub = node.create_subscription(self.msg_class, self.topic_name, self.sendMsg, qos)


class relayToROS(PublisherRelay, recvFromROS):
    def __init__(self, ice_name, topic_name, msg_class):
        super().__init__(ice_name, msg_class)
        self.topic_name = topic_name


class relayFromROS(SubscriberRelay, sendToROS):
    def __init__(self, ice_name, topic_name, msg_class, queue_size=1):
        super().__init__(ice_name, msg_class)
        self.topic_name = topic_name
        self.queue_size = queue_size


def spin_relays(name, create_relays):
    # Stop spinning before invalidating the context, even on SIGTERM.
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    node = rclpy.create_node(name)
    try:
        node.declare_parameter('poll_period', 0.0004)
        relays = create_relays()
        for relay in relays:
            relay.attach(node)
        node.get_logger().info('Iceoryx2 relays ready')
        if os.getenv('IRSL_RELAY_READY'):
            Path(os.environ['IRSL_RELAY_READY']).touch()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
