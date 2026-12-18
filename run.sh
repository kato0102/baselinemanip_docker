#!/bin/bash
set -e
cd "$(dirname "$0")"
options=()
for key in ROS_DOMAIN_ID RMW_IMPLEMENTATION ROS_AUTOMATIC_DISCOVERY_RANGE ROS_STATIC_PEERS; do
    if [[ -v $key ]]; then
        options+=(--docker-option "--env=$key")
    fi
done
exec irsl_docker_irsl_system/run.sh -w "$PWD" --docker-option --shm-size=1g \
    --docker-option "-v $PWD/root_cache:/root/.cache" "${options[@]}" \
    --name robomanip_jazzy --image base_line_manip:irsl_jazzy "$@"
