#!/bin/bash
#SBATCH --job-name=xDeepH-trajectories-collect
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a10g1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=72:00:00
#SBATCH --output=/share/lws/slurm/%x-%j.out
#SBATCH --error=/share/lws/slurm/%x-%j.err
set -euo pipefail
exec /share/lws/environments/deeph-xlafix/bin/python /share/lws/projects/xdeeph/code/tools/basis_training_trajectories.py collect
