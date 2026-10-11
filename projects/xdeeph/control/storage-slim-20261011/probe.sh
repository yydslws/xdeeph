#!/bin/bash
#SBATCH --job-name=storage-slim-probe
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a10g1
#SBATCH --cpus-per-task=1
#SBATCH --mem=256M
#SBATCH --time=00:03:00
#SBATCH --output=/share/lws/projects/xdeeph/control/storage-slim-20261011/node-probe.txt
set -eu
hostname
for p in /tmp /share; do
 df -P "$p"
 findmnt -T "$p"
 stat -f -c '%T %i %s %a' "$p"
done
