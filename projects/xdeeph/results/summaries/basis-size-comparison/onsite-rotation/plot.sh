#!/bin/bash
#SBATCH --job-name=xDeepH-onsite-rotation-plot
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a10g1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --chdir=/share/lws/projects/xdeeph/results/summaries/basis-size-comparison/onsite-rotation
#SBATCH --output=/share/lws/slurm/%x-%j.out
#SBATCH --error=/share/lws/slurm/%x-%j.err
set -euo pipefail
export MPLBACKEND=Agg
exec /share/lws/environments/deeph-xlafix/bin/python /share/lws/projects/xdeeph/code/analysis/basis_onsite_rotation.py plot
