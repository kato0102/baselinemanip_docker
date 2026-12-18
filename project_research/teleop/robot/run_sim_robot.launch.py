"""Headless SimpleHand joint simulation using ros2_control mock hardware."""
from pathlib import Path

import xacro
from launch import LaunchDescription
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    root = Path(__file__).resolve().parent
    model = xacro.process_file(str(root / 'simplehand.urdf')).toxml()
    namespace = 'divided_robot'
    config = str(root / 'controllers.yaml')
    return LaunchDescription([
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             namespace=namespace, parameters=[{'robot_description': ParameterValue(model, value_type=str)}]),
        Node(package='controller_manager', executable='ros2_control_node',
             namespace=namespace, parameters=[config]),
        Node(package='controller_manager', executable='spawner', namespace=namespace,
             arguments=['joint_state_broadcaster', 'trajectory_controller', 'gripper_controller',
                        '-c', '/divided_robot/controller_manager', '-p', config]),
    ])
