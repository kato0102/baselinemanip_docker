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
main_topic = name_command_twist

use_topics = (
    name_command_twist,
    # name_arm_state,
    # name_head_state,
    name_odom,
    # name_wrench,
    # name_joint_state,
    name_cam_head_rgb,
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

def _from_rosImage(msg):
    bridge = CvBridge()
    cv_img = bridge.imgmsg_to_cv2(msg)
    ##
    #return cv_img.tolist()
    ## numpy version
    return cv_img

def mainFunction(bag_file, pkl_name, max_skew=None, remap=None):
    final_msgs = read_bag(bag_file, use_topics, main_topic, max_skew=max_skew, remap=remap)
    for key, convert in ((name_command_twist, twist_to_data), (name_odom, odom_to_data),
                         (name_cam_head_rgb, _from_rosImage)):
        final_msgs[key] = [(t, convert(msg), idx) for t, msg, idx in final_msgs[key]]
    with open(pkl_name, 'wb') as f:
        pickle.dump(final_msgs, f)
    return final_msgs


if __name__ == "__main__":
    run_cli(mainFunction)
