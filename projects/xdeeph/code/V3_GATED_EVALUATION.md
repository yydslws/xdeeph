# v3 MAE-filtered evaluation

This document retains pre-restructure operational history. Current entrypoint:
evaluation/v3_gated_evaluation.py; the old Python name forwards to it. fixed
plan/tasks stay in ../experiments/v3-gated-evaluation-20261001; job
status is in ../control/evaluations/v3-gated-evaluation-20261001, locks in
../control/locks, and built reports in ../results/summaries. Models resolve
through ../control/mappings/models.json. Read ../AGENTS.md and ../HANDOFF.md.

This campaign evaluates completed, available v3 checkpoints, including the
`basis-short-rerun-*` experiments. It never trains models. The MAE filter uses original
validation MAE and is inclusive: `MAE <= 1.20 * best`, grouped by material, stage
and scheduler budget, without splitting sources or basis families.

Use `/share/lws/environments/deeph/bin/python` from the official code directory:

```bash
python evaluation/v3_gated_evaluation.py prepare
python evaluation/v3_gated_evaluation.py submit-rest
python evaluation/v3_gated_evaluation.py report
```

The isolated campaign is
`/share/lws/projects/xdeeph/experiments/v3-gated-evaluation-20261001`.
`plan.json` and `tasks.json` freeze the inventory; `prepare` reuses an existing
plan. The plan hash, paired checkpoint content hashes, graph hashes, original
log hash and dataset split hash are checked before evaluation. Completed
checkpoint aliases are deduplicated by the existing inventory implementation.
Unknown or unavailable MAE cannot establish a MAE filter baseline. Missing checkpoint
and incomplete training records appear in `excluded.csv`.

`submit-rest` immediately submits pending models as an array with the configured
concurrency limit, without waiting for pilot completion. Models already covered
by the active sequential job are excluded to prevent duplicate evaluations.
That job continues its two models and reuses the active array when it reaches
its automatic submission command. Configurations are validated before inference and every
submission runs `sbatch --test-only`. Queue absence is never treated as failure
when Slurm accounting is unavailable. A campaign stage explicitly marked failed
is sufficient evidence to resume once the previous job is absent from the queue.

Stages are independently recorded in each model's `status.json`. Failures keep
successful output stages for reuse. To resume failed pilots, rerun `submit`.
To resume failed remaining tasks after the previous array has exited:

```bash
python evaluation/v3_gated_evaluation.py submit-rest
```

Successful remaining tasks are excluded from the new array; earlier submission
metadata is preserved. Do not run GPU inference on the login node.
File locks serialize concurrent report refreshes and submissions.

The remaining array is configured for up to eight simultaneous single-GPU
model evaluations. Slurm starts tasks as GPUs become available on the fixed
node. Change the limit with
`python evaluation/v3_gated_evaluation.py set-concurrency --concurrency 8`.
`execution.json` stores scheduling settings separately from the immutable
model plan; an active array is updated in place without duplicate submissions.

MAE is reused only from the original training log. Test MAE must explicitly name
the fixed best checkpoint epoch. The original split is recorded. Synthetic
magnetic perturbations have no reference Hamiltonian MAE.

Formal scoring uses the existing `se-taylor-v1` scorer and per-material official
protocol, including zero-repeat consistency, radial diagnostics, onsite/hopping
partitions, SNR and Hermitian checks. Historical predictions are linked read-only
only when checkpoint identity, protocol, graph content and coverage match, and
are scored again into private campaign files. Runtime caches remain private.

Auxiliary scoring uses the existing `directional-response-v1` inputs and scorer:
four structures, full 0..360 degree trajectories every 5 degrees, and four local
tangent paths with signed 2.5/5/10/20 degree offsets. Complete coverage and finite
scores are mandatory. Response amplitudes, radial diagnostics and auxiliary
scores do not replace the formal residual or rank response strength.

The campaign outputs `summary.{csv,json,md}`, `formal-detail.csv`,
`directional-detail.csv`, `quality-detail.csv`, per-model response curves and
PNG figures, and grouped MAE/smoothness figures with CSV/JSON sources. A model
is `completed` only after both evaluation suites, quality checks and MAE evidence
are available. Historical basis checkpoints never enter the current basis size comparison;
the existing basis size run plan and comparison table are not modified.

After deletion of historical evaluation directories, the 35 surviving gated
checkpoints are preserved under `/share/lws/projects/xdeeph/runs/checkpoints-v3`.
Best parameter/state files, original configs, MAE logs and splits are hardlinked;
removing the original directory cannot delete these saved files.
`checkpoint-bindings.json` records the new job paths without rewriting
the fixed task list. Seven deleted checkpoints remain `unavailable`.
Five NiBr2 checkpoints were recovered from physical compatibility copies;
their paired large data files and restored original configs match the fixed hashes.
Their deleted training logs are explicitly marked unavailable, while MAE values
are saved from the original fixed run plan in `frozen-mae-evidence.json`.

Deleted formal graph archives are reconstructed from the campaign's preserved
directional arrays. Every structural array and all 168 magnetic states must
match the original run plan hashes exactly. ZIP timestamps change, so
`input-recovery.json` records the restored container signature separately.
The formal protocol and input arrays are unchanged. Run
`python recover_v3_evaluation.py` to preserve and verify these dependencies.
