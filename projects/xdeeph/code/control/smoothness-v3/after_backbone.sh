#!/bin/bash
# Submit only after every declared v3 backbone job for this material succeeds.
# DO NOT USE FOR NEW EXPERIMENTS. Preserved historical controller.
if [ "${XDEEPH_ALLOW_LEGACY:-0}" != 1 ]; then
    echo "Legacy controller: use current entrypoints in HANDOFF.md" >&2
    exit 2
fi
set -euo pipefail

material=$1
root=${XDEEPH_DATA_ROOT:-/share/lws/projects/xdeeph/legacy}
tools="${XDEEPH_TOOLS_ROOT:-/share/lws/projects/xdeeph/code/smoothness-v3}"
python="/share/lws/environments/deeph/bin/python"

if [ ! -f "$root/$material/evaluations-v3/magnetic-smoothness/manifest.json" ]; then
    "$tools/inputs.py" "$material"
fi

"$python" "$tools/basis.py" prepare-basis "$material" --dry-run --submit
