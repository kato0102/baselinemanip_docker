#!/bin/bash
set -e
cd "$(dirname "$0")/.."
exec docker run --rm --network none --shm-size=1g -v "$PWD:/userdir:ro" \
    --entrypoint /bin/bash base_line_manip:irsl_jazzy /userdir/tests/check.sh
