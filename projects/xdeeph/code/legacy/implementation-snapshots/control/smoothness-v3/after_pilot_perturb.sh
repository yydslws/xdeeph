#!/bin/bash
# Score one pilot only after every perturbation output is available.
#SBATCH --job-name=smth-pilot-score
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --nodelist=qdd10nb24a10g1
#SBATCH --output=/share/lws/projects/xdeeph/legacy/control/smoothness-v3/logs/pilot-score-%j.out
#SBATCH --error=/share/lws/projects/xdeeph/legacy/control/smoothness-v3/logs/pilot-score-%j.err
set -euo pipefail

material=$1
run_id=$2
root=${XDEEPH_DATA_ROOT:-/share/lws/projects/xdeeph/legacy}
tools="${XDEEPH_TOOLS_ROOT:-/share/lws/projects/xdeeph/code/smoothness-v3}"
python="/share/lws/environments/deeph/bin/python"

"$python" "$tools/score.py" "$material" "$run_id"
