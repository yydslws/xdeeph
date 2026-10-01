#!/bin/bash
#SBATCH --job-name=smth-basis-score
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --nodelist=qdd10nb24a10g1
#SBATCH --output=/share/lws/projects/xdeeph/legacy/control/smoothness-v3/logs/basis-score-%j.out
#SBATCH --error=/share/lws/projects/xdeeph/legacy/control/smoothness-v3/logs/basis-score-%j.err
# Score completed basis SE inference and write the material tradeoff table.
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

"$python" "$tools/basis_se.py" "$material" score
