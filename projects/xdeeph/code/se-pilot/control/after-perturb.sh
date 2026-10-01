#!/bin/bash
#SBATCH --job-name=se-CrI3-score
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=50:00:00
#SBATCH --nodelist=qdd10nb24a10g1
#SBATCH --chdir=/share/lws/projects/xdeeph/code/CrI3/evaluations/se-pilot
#SBATCH --output=/share/lws/projects/xdeeph/legacy/CrI3/evaluations/se-pilot/control/logs/after-perturb-%j.out
#SBATCH --error=/share/lws/projects/xdeeph/legacy/CrI3/evaluations/se-pilot/control/logs/after-perturb-%j.err
set -euo pipefail
mkdir -p /share/lws/projects/xdeeph/legacy/CrI3/evaluations/se-pilot/control/logs
/share/lws/projects/xdeeph/code/CrI3/evaluations/se-pilot/pilot.py score
