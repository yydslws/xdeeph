#!/bin/bash
#SBATCH --job-name=se-CrI3-after-zero
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=50:00:00
#SBATCH --nodelist=qdd10nb24a10g1
#SBATCH --chdir=/share/lws/projects/xdeeph/code/CrI3/evaluations/se-pilot
#SBATCH --output=/share/lws/projects/xdeeph/legacy/CrI3/evaluations/se-pilot/control/logs/after-zero-%j.out
#SBATCH --error=/share/lws/projects/xdeeph/legacy/CrI3/evaluations/se-pilot/control/logs/after-zero-%j.err
# DO NOT USE FOR NEW EXPERIMENTS. Preserved historical controller.
if [ "${XDEEPH_ALLOW_LEGACY:-0}" != 1 ]; then
    echo "Legacy controller: use current entrypoints in HANDOFF.md" >&2
    exit 2
fi
set -euo pipefail
mkdir -p /share/lws/projects/xdeeph/legacy/CrI3/evaluations/se-pilot/control/logs
/share/lws/projects/xdeeph/code/CrI3/evaluations/se-pilot/pilot.py score-zero
/share/lws/projects/xdeeph/code/CrI3/evaluations/se-pilot/pilot.py submit-perturb-and-final
