#!/bin/bash
exec ros2 bag record --storage "${BAG_STORAGE:-mcap}" "$@" \
/AssembleRobot/gripper_controller/controller_state \
/AssembleRobot/trajectory_controller/controller_state \
/AssembleRobot/joint_states \
/AssembleRobot/Camera0/color/image_raw
