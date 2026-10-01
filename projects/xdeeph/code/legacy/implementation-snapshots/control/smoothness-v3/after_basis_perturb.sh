#!/bin/bash
#SBATCH --job-name=smth-basis-score
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --nodelist=qdd10nb24a10g1
#SBATCH --output=/share/lws/projects/xdeeph/legacy/control/smoothness-v3/logs/basis-score-%j.out
#SBATCH --error=/share/lws/projects/xdeeph/legacy/control/smoothness-v3/logs/basis-score-%j.err
# Score completed basis SE inference and write the material tradeoff table.
set -euo pipefail

material=$1
root=${XDEEPH_DATA_ROOT:-/share/lws/projects/xdeeph/legacy}
tools="${XDEEPH_TOOLS_ROOT:-/share/lws/projects/xdeeph/code/smoothness-v3}"
python="/share/lws/environments/deeph/bin/python"

"$python" "$tools/basis_se.py" "$material" score
