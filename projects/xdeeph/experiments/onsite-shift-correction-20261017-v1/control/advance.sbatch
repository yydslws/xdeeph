#!/bin/bash
#SBATCH --job-name=onsite-advance
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:30:00
#SBATCH --exclude=qdd10nb24a01g1
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
exec /share/lws/environments/deeph/bin/python -B /share/lws/projects/xdeeph/experiments/onsite-shift-correction-20261017-v1/control/orchestrator.py
