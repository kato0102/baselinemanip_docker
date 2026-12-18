import sys
sys.path.append('/opt/python')

import numpy as np
from rclpy.duration import Duration
from irsl_manip_libs.relay_node import spin_relays
from irsl_manip_libs.relay_numpy_node import relayFromROS, relayToROS
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from sensor_msgs.msg import Image, JointState
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from control_msgs.msg import JointTrajectoryControllerState
from cv_bridge import CvBridge


def twist_array_to_msg(ary):
    if ary.shape != (3,) or not np.all(np.isfinite(ary)):
        raise ValueError(f"Invalid twist: {ary}")
    msg = Twist()
    msg.linear.x = float(ary[0])
    msg.linear.y = float(ary[1])
    msg.angular.z = float(ary[2])
    return msg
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
def odom_msg_to_array(msg):
    ary =np.array((msg.twist.twist.linear.x,
                   msg.twist.twist.linear.y,
                   msg.twist.twist.angular.z), dtype='float32')
    return ary

def image_msg_to_array(msg):
    bridge = CvBridge()
    cv_img = bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
    return cv_img

# ★ hand_camera 用（内容は head_camera と同じく OpenCV BGR画像に変換）
def hand_image_msg_to_array(msg):
    bridge = CvBridge()
    cv_img = bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
    return cv_img



STATE_JOINT_ORDER = [
    "arm_flex_joint",
    "arm_lift_joint",
    "arm_roll_joint",
    "wrist_flex_joint",
    "wrist_roll_joint",
    "head_pan_joint",
    "head_tilt_joint",
    "hand_motor_joint",
]

def joint_states_msg_to_array(msg):
    # name → index
    name_to_idx = {name: i for i, name in enumerate(msg.name)}

    vals = []
    for n in STATE_JOINT_ORDER:
        if n in name_to_idx:
            vals.append(msg.position[name_to_idx[n]])
        else:
            # 念のため無いときは0で埋める
            vals.append(0.0)

    return np.asarray(vals, dtype="float32")


# ★ JointTrajectoryControllerState → [actual, desired, error] を結合
def jtc_state_msg_to_array(msg):
    actual = np.asarray(msg.feedback.positions, dtype="float32")
    desired = np.asarray(msg.reference.positions, dtype="float32")
    error = np.asarray(msg.error.positions, dtype="float32")
    return np.concatenate([actual, desired, error], axis=0)
def jointtraj_msg_to_array(msg):
    """JointTrajectory → numpy に変換（positions のみ使用）
       今回は points[0] のみ利用（HSRは1ポイント指令がほとんど）
    """
    if len(msg.points) == 0:
        return None
    p = msg.points[0]
    return np.asarray(p.positions, dtype='float32')

def create_relays():
    r_twist = relayToROS('ice_twist', '/hsrb/command_velocity', Twist, twist_array_to_msg)
    r_odom  = relayFromROS('ice_odom', '/hsrb/odom', Odometry, odom_msg_to_array)
    r_image = relayFromROS('ice_image', '/hsrb/head_rgbd_sensor/rgb/image_rect_color', Image, image_msg_to_array)
    r_hand_image = relayFromROS(
        'ice_hand_image',
        '/hsrb/hand_camera/image_raw',
        Image,
        hand_image_msg_to_array,
    )

    # joint_states
    r_joint_states = relayFromROS(
        'ice_joint_states',
        '/hsrb/joint_states',
        JointState,
        joint_states_msg_to_array,
    )

    # head_trajectory_controller/controller_state
    r_head_state = relayFromROS(
        'ice_head_state',
        '/hsrb/head_trajectory_controller/controller_state',
        JointTrajectoryControllerState,
        jtc_state_msg_to_array,
    )

    # arm_trajectory_controller/controller_state
    r_arm_state = relayFromROS(
        'ice_arm_state',
        '/hsrb/arm_trajectory_controller/controller_state',
        JointTrajectoryControllerState,
        jtc_state_msg_to_array,
    )
    r_arm_cmd = relayFromROS(
        'ice_arm_cmd',
        '/hsrb/arm_trajectory_controller/joint_trajectory',
        JointTrajectory,
        jointtraj_msg_to_array
    )
    ARM_JOINT_NAMES = ['arm_flex_joint','arm_lift_joint',  'arm_roll_joint',
                       'wrist_flex_joint', 'wrist_roll_joint']

    r_arm_cmd_out = relayToROS(
        'ice_arm_cmd_out',
        '/hsrb/arm_trajectory_controller/joint_trajectory',
        JointTrajectory,
        lambda ary: array_to_jointtraj(ary, ARM_JOINT_NAMES)
    )
    r_head_cmd = relayFromROS(
        'ice_head_cmd',
        '/hsrb/head_trajectory_controller/joint_trajectory',
        JointTrajectory,
        jointtraj_msg_to_array
    )

    HEAD_JOINT_NAMES = ['head_pan_joint', 'head_tilt_joint']

    r_head_cmd_out = relayToROS(
        'ice_head_cmd_out',
        '/hsrb/head_trajectory_controller/joint_trajectory',
        JointTrajectory,
        lambda ary: array_to_jointtraj(ary, HEAD_JOINT_NAMES)
    )
    r_gripper_cmd = relayFromROS(
        'ice_gripper_cmd',
        '/hsrb/gripper_controller/joint_trajectory',
        JointTrajectory,
        jointtraj_msg_to_array
    )

    GRIPPER_JOINT_NAMES = ['hand_motor_joint']

    r_gripper_cmd_out = relayToROS(
        'ice_gripper_cmd_out',
        '/hsrb/gripper_controller/joint_trajectory',
        JointTrajectory,
        lambda ary: array_to_jointtraj(ary, GRIPPER_JOINT_NAMES)
    )
    return [
        r_twist,
        r_odom,
        r_image,
        r_hand_image,
        r_joint_states,
        r_head_state,
        r_arm_state,
        r_arm_cmd,
        r_arm_cmd_out,
        r_head_cmd,
        r_head_cmd_out,
        r_gripper_cmd,
        r_gripper_cmd_out,
    ]


if __name__ == "__main__":
    spin_relays("hsr_relay", create_relays)
