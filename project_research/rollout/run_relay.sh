#!/bin/bash
set -e
cd "$(dirname "$0")"
source setup.sh
exec /usr/bin/python3 -u relay_nodes_on_ros.py "$@"
