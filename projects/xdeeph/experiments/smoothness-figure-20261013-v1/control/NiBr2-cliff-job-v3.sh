#!/bin/bash
#SBATCH --job-name=cliff-NiBr2-v3
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a04g1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=/share/lws/projects/xdeeph/experiments/smoothness-figure-20261013-v1/control/NiBr2-cliff-out-v3.log
#SBATCH --error=/share/lws/projects/xdeeph/experiments/smoothness-figure-20261013-v1/control/NiBr2-cliff-err-v3.log
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
/share/lws/environments/deeph-xlafix/bin/python /share/lws/projects/xdeeph/experiments/smoothness-figure-20261013-v1/control/cliff-runtime-v3.py NiBr2
