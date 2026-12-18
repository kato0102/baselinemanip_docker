import sys
sys.path.append('/opt/python')
from irsl_manip_libs.rosbag2_utils import read_bag, run_cli
import pickle

_namespace_ = 'AssembleRobot'
name_arm_state  = f'/{_namespace_}/trajectory_controller/controller_state'
name_gripper_state  = f'/{_namespace_}/gripper_controller/controller_state'
name_joint_state = f'/{_namespace_}/joint_states'

#name_cam_hand       = '/usb_cam/image_raw'
name_cam_hand       = f'/{_namespace_}/Camera0/color/image_raw'

#
# determine time steps with this message
#
main_topic = name_cam_hand

use_topics = (
    name_arm_state,
    name_gripper_state,
    name_joint_state,
    name_cam_hand,
)

def twist_to_data(twist):
    ## numpy version
    return np.array((twist.linear.x, twist.linear.y, twist.angular.z), dtype='float32')
    ## list version
    #return (twist.linear.x, twist.linear.y, twist.angular.z,)

def odom_to_data(odom):
    return twist_to_data(odom.twist.twist)

### camera
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
import numpy as np
#bgr
# def _from_rosImage(msg):
#     bridge = CvBridge()
#     cv_img = bridge.imgmsg_to_cv2(msg)
#     ##
#     #return cv_img.tolist()
#     ## numpy version
#     return cv_img
def _from_rosImage(msg):
    bridge = CvBridge()
    cv_img = bridge.imgmsg_to_cv2(msg, desired_encoding='rgb8')
    ##
    #return cv_img.tolist()
    ## numpy version
    return cv_img
state_names = [
    "JOINT0",
    "JOINT1",
    "JOINT2",
    "JOINT3",
    "JOINT4",
    "JOINT5",
    "JOINT6",
    "GRIPPER",
    ]

action_names = [
    "JOINT0",
    "JOINT1",
    "JOINT2",
    "JOINT3",
    "JOINT4",
    "JOINT5",
    "JOINT6",
    "GRIPPER",
    ]
##
def makeStatePos(msg_joint_state):
    data = {}
    for n, p in zip(msg_joint_state.name,  msg_joint_state.position):
        data[n] = p
    res = []
    for n in state_names:
        res.append(data[n])
    return np.array(res)
def makeStateTrq(msg_joint_state):
    data = {}
    for n, p in zip(msg_joint_state.name,  msg_joint_state.effort):
        data[n] = p
    res = []
    for n in state_names:
        res.append(data[n])
    return np.array(res)
def makeAction(msg_arm_traj, msg_grip_traj):
    data = {}
    for n, p in zip(msg_arm_traj.joint_names, msg_arm_traj.reference.positions):
        data[n] = p
    for n, p in zip(msg_grip_traj.joint_names, msg_grip_traj.reference.positions):
        data[n] = p
    res = []
    for n in action_names:
        res.append(data[n])
    ## hot fix for gripper
    #idx = msg_joint_state.name.index("hand_motor_joint")
    #res.append(msg_joint_state.position[idx])
    return np.array(res)

def mainFunction(bag_file, pkl_name, rate=60.0, max_skew=None, remap=None):
    final_msgs = read_bag(bag_file, use_topics, main_topic, rate, max_skew, remap)
    ### convert msgs -> np.array
    arrays = {}
    sz = len(final_msgs['T'])
    print(sz)
    arrays['state_pos']   = []
    arrays['state_trq']   = []
    arrays['action_pos']  = []
    arrays['hand_image']  = []
    arrays['reward']=[]
    arrays['T'] = []
    for idx in range(sz):
        state_pos = makeStatePos(
            final_msgs[name_joint_state][idx][1],
        )
        state_trq = makeStateTrq(
            final_msgs[name_joint_state][idx][1],
        )
        action = makeAction(
            final_msgs[name_arm_state][idx][1],
            final_msgs[name_gripper_state][idx][1],
        )
        hand_image = _from_rosImage( final_msgs[name_cam_hand][idx][1] )
        arrays['state_pos' ].append(state_pos)
        arrays['state_trq' ].append(state_trq)
        arrays['action_pos'].append(action)
        arrays['hand_image'].append(hand_image)
        arrays['reward'].append(0.0)
        arrays['T'].append(final_msgs['T'][idx][0])
    with open(pkl_name, 'wb') as f:
        pickle.dump(arrays, f)

    return arrays
