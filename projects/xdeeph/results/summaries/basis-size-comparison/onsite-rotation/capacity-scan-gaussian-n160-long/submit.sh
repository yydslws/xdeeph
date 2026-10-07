#!/bin/bash
#SBATCH --job-name=xDeepH-onsite-capacity-scan-gaussian-n160-long
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a10g1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --chdir=/share/lws/projects/xdeeph/results/summaries/basis-size-comparison/onsite-rotation/capacity-scan-gaussian-n160-long
#SBATCH --output=/share/lws/slurm/%x-%j.out
#SBATCH --error=/share/lws/slurm/%x-%j.err
set -euo pipefail
if command -v module >/dev/null 2>&1; then module load cuda/12.9; fi
exec /share/lws/environments/deeph-xlafix/bin/python /share/lws/projects/xdeeph/code/analysis/basis_onsite_rotation.py infer --model capacity-scan-gaussian-n160-long
