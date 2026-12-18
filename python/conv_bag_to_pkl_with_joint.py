# %autoindent
#
# under ROS environment
#
import sys
sys.path.append('/opt/python')
from irsl_manip_libs.rosbag2_utils import read_bag, run_cli
import pickle

name_arm_state  = '/hsrb/arm_trajectory_controller/controller_state'
name_head_state = '/hsrb/head_trajectory_controller/controller_state'
name_odom       = '/hsrb/odom'
name_wrench     = '/hsrb/wrist_wrench/raw'
name_joint_state = '/hsrb/joint_states'
name_command_twist = '/hsrb/command_velocity'

name_cam_head_rgb   = '/hsrb/head_rgbd_sensor/rgb/image_rect_color' ## main-camera
hame_cam_head_depth = '/hsrb/head_rgbd_sensor/depth_registered/image_rect_raw'
name_cam_hand       = '/hsrb/hand_camera/image_raw'

#
# determine time steps with this message
#
main_topic = name_cam_head_rgb

use_topics = (
    name_command_twist,
    name_arm_state,
    name_head_state,
    name_odom,
    # name_wrench,
    name_joint_state,
    name_cam_head_rgb,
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
    "arm_flex_joint",
    "arm_lift_joint",
    "arm_roll_joint",
    "wrist_flex_joint",
    "wrist_roll_joint",
    ##
    "head_pan_joint",
    "head_tilt_joint",
    "hand_motor_joint",
    ##
    #"base_roll_joint",
    ]

action_names = [
    "arm_flex_joint",
    "arm_lift_joint",
    "arm_roll_joint",
    "wrist_flex_joint",
    "wrist_roll_joint",
    "head_pan_joint",
    "head_tilt_joint",
    ]
##
def makeState(msg_joint_state):
    data = {}
    for n, p in zip(msg_joint_state.name,  msg_joint_state.position):
        data[n] = p
    res = []
    for n in state_names:
        res.append(data[n])
    return np.array(res)

def makeAction(msg_arm_traj, msg_head_traj, msg_joint_state):
    data = {}
    for n, p in zip(msg_arm_traj.joint_names, msg_arm_traj.reference.positions):
        data[n] = p
    for n, p in zip(msg_head_traj.joint_names, msg_head_traj.reference.positions):
        data[n] = p
    res = []
    for n in action_names:
        res.append(data[n])
    ## hot fix for gripper
    idx = msg_joint_state.name.index("hand_motor_joint")
    res.append(msg_joint_state.position[idx])
    return np.array(res)

def mainFunction(bag_file, pkl_name, rate=60.0, max_skew=None, remap=None):
    final_msgs = read_bag(bag_file, use_topics, main_topic, rate, max_skew, remap)
    ### convert msgs -> np.array
    arrays = {}
    sz = len(final_msgs['T'])
    print(sz)
    arrays['state_pos']   = []
    arrays['action_pos']  = []
    arrays['state_odom']  = []
    arrays['action_odom'] = []
    arrays['head_image']  = []
    arrays['hand_image']  = []
    arrays['reward']=[]
    arrays['T'] = []
    for idx in range(sz):
        state = makeState(
            final_msgs[name_joint_state][idx][1],
        )
        action = makeAction(
            final_msgs[name_arm_state][idx][1],
            final_msgs[name_head_state][idx][1],
            final_msgs[name_joint_state][idx][1],
        )
        state_odom = odom_to_data( final_msgs[name_odom][idx][1] )
        action_odom = twist_to_data( final_msgs[name_command_twist][idx][1] )
        head_image = _from_rosImage( final_msgs[name_cam_head_rgb][idx][1] )
        hand_image = _from_rosImage( final_msgs[name_cam_hand][idx][1] )
        arrays['state_pos' ].append(state)
        arrays['action_pos'].append(action)
        arrays['state_odom' ].append(state_odom)
        arrays['action_odom'].append(action_odom)
        arrays['head_image'].append(head_image)
        arrays['hand_image'].append(hand_image)
        arrays['reward'].append(0.0)
        arrays['T'].append(final_msgs['T'][idx][0])
    with open(pkl_name, 'wb') as f:
        pickle.dump(arrays, f)

    return arrays

if __name__ == "__main__":
    run_cli(mainFunction)
