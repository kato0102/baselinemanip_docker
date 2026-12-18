#!/bin/bash
set -e
log=$(mktemp)
ros2 launch /userdir/project_research/teleop/robot/run_sim_robot.launch.py >"$log" 2>&1 &
pid=$!
trap 'kill -TERM "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
for i in {1..10}; do
    if timeout 4 ros2 control list_controllers -c /divided_robot/controller_manager 2>&1 | grep -c "\bactive\b" | grep -qx 3; then
        timeout 10 ros2 topic echo /divided_robot/joint_states --once --field name
        exit 0
    fi
    sleep 1
done
tail -45 "$log"
exit 1
