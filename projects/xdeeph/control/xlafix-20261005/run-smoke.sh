#!/bin/bash
#SBATCH --job-name=xDeepH-xlafix-smoke
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a10g1
#SBATCH --gres=gpu:1
#SBATCH --account=deeph
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --no-requeue
set -euo pipefail
task_root=/share/lws/projects/xdeeph/control/xlafix-20261005
task_python=/share/lws/environments/deeph-xlafix/bin/python
cd "$task_root"
unset XLA_FLAGS
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
if command -v module >/dev/null 2>&1; then module load cuda/12.9; fi
"$task_python" "$task_root/install-wheels.py"
"$task_python" "$task_root/verify.py"
b_status=0
g_status=0
"$task_python" "$task_root/smoke.py" B32 || b_status=$?
"$task_python" "$task_root/smoke.py" G128 || g_status=$?
if (( b_status != 0 || g_status != 0 )); then exit 1; fi
