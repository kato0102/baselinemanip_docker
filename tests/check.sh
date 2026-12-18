#!/bin/bash
set -e
cd /userdir
source project_research/rollout/setup.sh
export PYTHONPATH=/opt/python:/userdir:$PYTHONPATH ROS_DOMAIN_ID=89 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
timeout -k 3 55 bash tests/check_sim.sh
exec /usr/bin/python3 -u tests/check_jazzy.py
