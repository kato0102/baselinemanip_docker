import sys
sys.path.append('/opt/python')

import numpy as np
from rclpy.duration import Duration
from irsl_manip_libs.relay_node import spin_relays
from irsl_manip_libs.relay_numpy_node import relayFromROS, relayToROS
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from sensor_msgs.msg import Image, JointState

from cv_bridge import CvBridge


def array_to_jointtraj(ary, joint_names, duration=1.0):
    """numpy → JointTrajectory"""
    traj = JointTrajectory()
    traj.joint_names = joint_names

    point = JointTrajectoryPoint()
    if ary.shape != (len(joint_names),) or not np.all(np.isfinite(ary)):
        raise ValueError(f"Invalid trajectory for {joint_names}: {ary}")
    point.positions = ary.astype(float).tolist()
    point.time_from_start = Duration(seconds=duration).to_msg()

    traj.points = [point]
    return traj

def image_msg_to_array(msg):
    bridge = CvBridge()
    cv_img = bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
    #print('img')
    return cv_img

STATE_JOINT_ORDER = [
    "JOINT0",
    "JOINT1",
    "JOINT2",
    "JOINT3",
    "JOINT4",
    "JOINT5",
    "JOINT6",
    "GRIPPER",
]
def joint_states_msg_to_array(msg):
    # name → index
    name_to_idx = {name: i for i, name in enumerate(msg.name)}
    #
    vals = []
    for n in STATE_JOINT_ORDER:
        if n in name_to_idx:
            vals.append(msg.position[name_to_idx[n]])
        else:
            # 念のため無いときは0で埋める
            vals.append(0.0)
    #print('traj')
    #
    return np.asarray(vals, dtype="float32")


##
##
##

# hand_image
def create_relays():
    r_hand_image = relayFromROS(
        'ice_hand_image',
        '/AssembleRobot/Camera0/color/image_raw',
        Image,
        image_msg_to_array,
    )

    # joint_states
    r_joint_states = relayFromROS(
        'ice_joint_states',
        '/AssembleRobot/joint_states',
        JointState,
        joint_states_msg_to_array,
    )


    ##
    ##
    ##
    ARM_JOINT_NAMES  = [
        "JOINT0",
        "JOINT1",
        "JOINT2",
        "JOINT3",
        "JOINT4",
        "JOINT5",
        "JOINT6",
    ]
    _duration = 0.4
    r_arm_cmd_out = relayToROS(
        'ice_arm_cmd_out',
        '/AssembleRobot/trajectory_controller/joint_trajectory',
        JointTrajectory,
        lambda ary: array_to_jointtraj(ary, ARM_JOINT_NAMES, _duration)
    )

    GRIPPER_JOINT_NAMES = ["GRIPPER"]
    r_gripper_cmd_out = relayToROS(
        'ice_gripper_cmd_out',
        '/AssembleRobot/gripper_controller/joint_trajectory',
        JointTrajectory,
        lambda ary: array_to_jointtraj(ary, GRIPPER_JOINT_NAMES, _duration)
    )

    ##
    return [
        r_hand_image,
        r_joint_states,
        r_arm_cmd_out,
        r_gripper_cmd_out,
    ]


if __name__ == "__main__":
    spin_relays("assemble_relay", create_relays)
