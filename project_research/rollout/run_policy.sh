#!/bin/bash
set -e
cd "$(dirname "$0")"
source /irsl_venv/bin/activate
export PYTHONPATH=/opt/python
if (( $# == 0 )); then
    set -- --checkpoint /userdir/robot_checkpoint/policy_last.ckpt
fi
exec python -u Act/interfaces_on_rolloutAct.py "$@"
