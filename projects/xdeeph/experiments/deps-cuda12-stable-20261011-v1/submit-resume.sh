#!/bin/bash
#SBATCH --job-name=deps-cuda12-stable
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a04g1
#SBATCH --gres=gpu:1
#SBATCH --account=deeph
#SBATCH --qos=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --chdir=/share/lws/projects/xdeeph
set -euo pipefail
B=/share/lws/projects/xdeeph/experiments/deps-cuda12-stable-20261011-v1
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
if command -v module >/dev/null 2>&1; then module load cuda/12.9; fi
set +e
/share/lws/environments/deeph-xlafix/bin/python -B "$B/resume.py" > "$B/execution-resume.log" 2>&1
code=$?
/share/lws/environments/deeph-xlafix/bin/python -B "$B/preservation.py" end > "$B/preservation-end.log" 2>&1
/share/lws/environments/deeph-xlafix/bin/python -B "$B/report.py" > "$B/report.log" 2>&1
exit "$code"
