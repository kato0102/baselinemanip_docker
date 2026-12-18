"""NumPy adapters for the ROS side of the Iceoryx2 bridge."""
from .irsl_iceoryx2 import recvNumpy, sendNumpy
from .relay_node import PublisherRelay, SubscriberRelay


class relayToROS(PublisherRelay, recvNumpy):
    def __init__(self, ice_name, topic_name, msg_class, function_array_to_msg):
        super().__init__(ice_name)
        self.topic_name = topic_name
        self.msg_class = msg_class
        self.array_to_msg = function_array_to_msg

    def getLastMsg(self):
        ary = self.getLastAry()
        if ary is not None:
            return self.array_to_msg(ary)


class relayFromROS(SubscriberRelay, sendNumpy):
    def __init__(self, ice_name, topic_name, msg_class, function_msg_to_array, queue_size=1):
        super().__init__(ice_name)
        self.topic_name = topic_name
        self.msg_class = msg_class
        self.msg_to_array = function_msg_to_array
        self.queue_size = queue_size

    def sendMsg(self, msg):
        ary = self.msg_to_array(msg)
        if ary is not None:
            self.sendAry(ary)
