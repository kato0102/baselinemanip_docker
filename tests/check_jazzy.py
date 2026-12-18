"""Run only in an isolated container. No hardware or live topics required."""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import rclpy
import rosbag2_py as bag
from control_msgs.msg import JointTrajectoryControllerState
from cv_bridge import CvBridge
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.serialization import serialize_message
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory

from irsl_manip_libs.rosbag2_utils import synchronized, recordings
from project_research.train import lib_bag_to_pkl as arm
from python import conv_bag_to_pkl_with_joint as hsr, convert_bag_to_pickle as old


def write_bag(path, storage, robot):
    writer = bag.SequentialWriter()
    writer.open(bag.StorageOptions(uri=str(path), storage_id=storage), bag.ConverterOptions('', ''))
    names = robot.state_names
    joints = JointState(name=names, position=list(map(float, range(8))), effort=[2.] * 8)
    image = CvBridge().cv2_to_imgmsg(np.full((48, 64, 3), [1, 2, 3], np.uint8), 'bgr8')
    messages = {robot.name_joint_state: joints, robot.name_cam_hand: image}
    if robot == arm:
        controllers = {arm.name_arm_state: names[:7], arm.name_gripper_state: names[7:]}
    else:
        controllers = {hsr.name_arm_state: names[:5], hsr.name_head_state: names[5:7]}
        twist = Twist()
        twist.linear.x = 0.5
        messages.update({hsr.name_cam_head_rgb: image, hsr.name_command_twist: twist,
                         hsr.name_odom: Odometry()})
    for topic, group in controllers.items():
        state = JointTrajectoryControllerState(joint_names=group)
        state.reference.positions = [3.] * len(group)
        messages[topic] = state
    for i, (topic, msg) in enumerate(messages.items()):
        kind = type(msg).__module__.split('.')[0] + '/msg/' + type(msg).__name__
        writer.create_topic(bag.TopicMetadata(id=i + 1, name=topic, type=kind,
                                              serialization_format='cdr'))
        for sec in (1, 2, 3):
            if hasattr(msg, 'header'):
                msg.header.stamp.sec = sec
            writer.write(topic, serialize_message(msg), sec * 10**9)
    del writer


def check_data(tmp):
    for storage in ('sqlite3', 'mcap'):
        for robot in (arm, hsr):
            path = tmp / (storage + ('_arm' if robot == arm else '_hsr'))
            write_bag(path, storage, robot)
            assert list(recordings(path)) == [path]
            out = robot.mainFunction(path, str(path) + '.pkl')
            assert out['T'] == [1., 2., 3.]
            np.testing.assert_equal(out['state_pos'][0], np.arange(8))
            np.testing.assert_equal(out['hand_image'][0][0, 0], [3, 2, 1])
            if robot == arm:
                np.testing.assert_equal(out['state_trq'][1], [2.] * 8)
                np.testing.assert_equal(out['action_pos'][1], [3.] * 8)
            else:
                np.testing.assert_equal(out['action_pos'][1], [3.] * 7 + [7.])
                np.testing.assert_equal(out['action_odom'][1], [.5, 0, 0])
                single = next(path.glob('*.db3' if storage == 'sqlite3' else '*.mcap'))
                legacy = old.mainFunction(single, tmp / 'legacy.pkl')
                assert legacy['T'][1] == (2., 2.)
                np.testing.assert_equal(legacy[old.name_cam_head_rgb][0][1][0, 0], [1, 2, 3])
    for bad in ([], [(10**9, 1)]):
        try:
            synchronized({'a': [(1, 1)], 'b': bad}, 'a', max_skew=.01)
        except ValueError:
            continue
        raise AssertionError('Missing/skewed data accepted')


def ml(script, *args):
    return subprocess.Popen(['/irsl_venv/bin/python', script, *args],
                            env=dict(os.environ, PYTHONPATH='/opt/python:/userdir'))


def check_joy():
    from types import SimpleNamespace
    from unittest.mock import patch
    from irsl_manip_libs.joy import JoyListener
    from python.space_mouse_node import SpaceMouse

    received = []
    rclpy.init()
    with patch('python.space_mouse_node.psm.open') as mock_open:
        node = SpaceMouse()
        listener = JoyListener('sp_joy', received.append)
        try:
            sample = SimpleNamespace(x=1, y=2, z=3, roll=4, pitch=5, yaw=6, buttons=[0, 1])
            for _ in range(100):
                mock_open.call_args.kwargs['callback'](sample)
                if received:
                    break
                time.sleep(.02)
            assert list(received[0].axes) == [1, 2, 3, 4, 5, 6]
            assert list(received[0].buttons) == [0, 1]
        finally:
            listener.close()
            node.destroy_node()
            rclpy.shutdown()


def check_bridge(script):
    rclpy.init()
    node = rclpy.create_node('mock_robot')
    incoming = []
    pub = node.create_publisher(JointState, '/mock/input', 1)
    node.create_subscription(JointTrajectory, '/mock/output', incoming.append, 1)
    robot = arm if script.startswith('project') else hsr
    frame = CvBridge().cv2_to_imgmsg(np.full((40, 60, 3), [1, 2, 3], np.uint8), 'rgb8')
    camera = node.create_publisher(type(frame), '/mock/camera', 1)
    prefix = '/AssembleRobot/trajectory_controller' if robot == arm else '/hsrb/arm_trajectory_controller'
    size = 7 if robot == arm else 5
    relay = subprocess.Popen([sys.executable, script, '--ros-args', '-r',
                              robot.name_joint_state + ':=/mock/input', '-r',
                              robot.name_cam_hand + ':=/mock/camera', '-r',
                              prefix + '/joint_trajectory:=/mock/output'])
    peer = ml('tests/check_ml.py', str(size))
    try:
        deadline = time.monotonic() + 15
        while not incoming and time.monotonic() < deadline:
            assert relay.poll() is None and peer.poll() in (None, 0)
            camera.publish(frame)
            pub.publish(JointState(name=robot.state_names, position=list(map(float, range(8)))))
            rclpy.spin_once(node, timeout_sec=.05)
        assert incoming and peer.wait(timeout=3) == 0
        np.testing.assert_equal(list(incoming[0].points[0].positions), np.arange(size))
        assert incoming[0].joint_names == robot.state_names[:size]
    finally:
        for process in (peer, relay):
            if process.poll() is None:
                process.terminate()
            assert process.wait(timeout=5) == 0
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    assert not (Path('/sys/class/net').exists() and set(os.listdir('/sys/class/net')) - {'lo'})
    with tempfile.TemporaryDirectory() as tmp:
        check_data(Path(tmp))
        check_joy()
        check_bridge('project_research/rollout/relay_nodes_on_ros.py')
        check_bridge('python/relay_nodes_on_ros.py')
        assert ml('tests/check_ml.py', tmp).wait(timeout=120) == 0
    print('Jazzy integration passed')
