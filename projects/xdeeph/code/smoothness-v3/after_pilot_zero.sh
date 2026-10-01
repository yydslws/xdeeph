#!/bin/bash
# Verify deterministic zero-input outputs before starting one pilot's perturbations.
#SBATCH --job-name=smth-pilot-zero
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --nodelist=qdd10nb24a10g1
#SBATCH --output=/share/lws/projects/xdeeph/legacy/control/smoothness-v3/logs/pilot-zero-%j.out
#SBATCH --error=/share/lws/projects/xdeeph/legacy/control/smoothness-v3/logs/pilot-zero-%j.err
# DO NOT USE FOR NEW EXPERIMENTS. Preserved historical controller.
if [ "${XDEEPH_ALLOW_LEGACY:-0}" != 1 ]; then
    echo "Legacy controller: use current entrypoints in HANDOFF.md" >&2
    exit 2
fi
set -euo pipefail

material=$1
run_id=$2
root=${XDEEPH_DATA_ROOT:-/share/lws/projects/xdeeph/legacy}
tools="${XDEEPH_TOOLS_ROOT:-/share/lws/projects/xdeeph/code/smoothness-v3}"
python="/share/lws/environments/deeph/bin/python"

"$python" "$tools/score.py" "$material" "$run_id" --zero-only
perturb_job=$("$python" "$tools/infer.py" "$material" "$run_id" perturbations --submit)
after_job=$(sbatch --parsable --job-name="xDeepH-v3-smoothness-${material}-${run_id}-score" --dependency="afterok:${perturb_job}" "$tools/after_pilot_perturb.sh" "$material" "$run_id")
printf 'perturbation_job=%s after_perturb_job=%s\n' "$perturb_job" "$after_job"
