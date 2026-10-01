#!/bin/bash
# Score one NiBr2 tangent pilot and write its SNR acceptance report.
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --nodelist=qdd10nb24a10g1
# DO NOT USE FOR NEW EXPERIMENTS. Preserved historical controller.
if [ "${XDEEPH_ALLOW_LEGACY:-0}" != 1 ]; then
    echo "Legacy controller: use current entrypoints in HANDOFF.md" >&2
    exit 2
fi
set -euo pipefail

run_id=$1
root=$2
tools=${XDEEPH_TOOLS_ROOT:-/share/lws/projects/xdeeph/code/smoothness-v3}
python="/share/lws/environments/deeph/bin/python"
export SMOOTHNESS_EVALUATION_ROOT="$root"

"$python" "$tools/score.py" NiBr2 "$run_id"
if ! "$python" "$tools/nibr2_tangent_protocol.py" assess --root "$root"; then
  "$python" "$tools/nibr2_tangent_protocol.py" advance --root "$root"
fi
