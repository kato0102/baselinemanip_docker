#!/bin/bash
set -e
root=$(cd "$(dirname "$0")/.." && pwd)
dir=$(mktemp -d)
pids=()
cleanup() {
    if (( ${#pids[@]} )); then
        kill -TERM "${pids[@]}" 2>/dev/null || true
        wait "${pids[@]}" 2>/dev/null || true
    fi
    rm -f "$dir/ready"
    rmdir "$dir"
}
trap cleanup EXIT
trap 'exit 130' INT TERM
(
    source "$root/project_research/rollout/setup.sh"
    export IRSL_RELAY_READY="$dir/ready"
    exec /usr/bin/python3 -u "$root/python/relay_nodes_on_ros.py"
) &
pids+=("$!")
for ((i=0; i<300; ++i)); do
    [[ -e "$dir/ready" ]] && break
    kill -0 "${pids[0]}"
    sleep 0.1
done
[[ -e "$dir/ready" ]] || { echo 'Relay startup timeout' >&2; exit 1; }
PYTHONPATH=/opt/python /irsl_venv/bin/python -u "$root/python/interfaces_on_rolloutAct.py" "$@" &
pids+=("$!")
wait -n
