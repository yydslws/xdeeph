# xDeepH Structure Restructure Report

Date: 2026-10-01 (Asia/Shanghai)

## 1. Final layout and ownership

The project root now exposes `README.md`, `AGENTS.md`, and `HANDOFF.md`, with
`methods/`, `experiments/`, `code/`, `configs/`, `runs/`, `checkpoints/`,
`results/`, `datasets/`, `control/`, and `tmp/`. `README.md` is the short project
orientation, `AGENTS.md` is stable operating policy, and `HANDOFF.md` is the
current research handoff. Scientific definitions are owned by `experiments/`;
`control/` contains machine state, bindings, reconcile records, and locks.

## 2. Research line and method

The active question is how radial basis capacity affects Hamiltonian prediction
accuracy and fixed-|m| magnetic directional smoothness. The hypothesis remains
conditional: capacity may lower MAE while excessive capacity may worsen
smoothness, creating a possible Pareto balance. The active experiment is
`experiments/capacity-scan-20260929/experiment.json`, with Gaussian 96/128/160
and Bessel 12/16/20 absolute grids. The formal protocol is
`Directional Taylor Residual` (`se-taylor-v1`), using a cubic Taylor residual,
four structures, two tangents, and arithmetic aggregation. Response amplitude,
onsite/hopping response, derivative consistency, interpolation, and PCA are
auxiliary; radial/magnitude response is diagnostic only. Formal Pareto uses MAE
and the residual with the inclusive 1.20 gate.

## 3. Current entrypoints

- Training: `code/training/submit_capacity_scan.py` and
  `submit_capacity_scan_long.py`.
- Formal evaluation: `code/evaluation/submit_capacity_smoothness.py` and
  `v3_gated_evaluation.py`.
- Auxiliary benchmark and lifecycle: `code/lifecycle/experiment_lifecycle.py`.
- Analysis and summaries: `code/analysis/` and lifecycle summary commands.
- Canonical model identity: `control/bindings/checkpoints.json`.
- Raw results: `results/<material>/se-taylor-v1/<run_id>/`; generated summaries:
  `results/summaries/`; scientific interpretation:
  `experiments/capacity-scan-20260929/results.md`.

## 4. Current versus legacy code

Current implementations are organized under `code/training`, `evaluation`,
`lifecycle`, `analysis`, and `common`. Historical duplicate smoothness trees,
`se-pilot`, v2 `submit_directional_benchmark.py`, multiplicative basis sweep
controllers, and old long-followup controllers are retained in `code/legacy/` or
as guarded compatibility wrappers. The basis-sweep, v2, finite-difference, and
historical campaign decisions are recorded in
`control/restructure/legacy-entrypoints.json`; no historical code or experiment
was deleted.

## 5. Experiments and results

`capacity-scan-20260929` is the single active scientific definition. Backbone,
old basis, and long-comparison experiments remain under `experiments/` as
completed or historical records. Canonical raw results use the formal protocol
layout; auxiliary directional outputs use `directional-response-v1`. Existing
large predictions, frozen plans, original provenance, and compatibility paths
remain in place. Summaries were rebuilt from experiment definitions, run records,
and raw results.

## 6. Checkpoint migration

The canonical root is `checkpoints/<material>/<run_id>/model`. There are 96
independent copies (53 CrI3, 43 NiBr2; approximately 9.966 GB). All files were
hashed, source and target inodes checked for independence, paired checkpoint
hashes checked, and restore/load checks recorded in
`control/restructure/final-asset-verification.json`. Thirty-five identities have
frozen gated hashes; the remaining 61 are exact full-source copies with paired
CPU restore, because the old inventory had no frozen content hash. Original
training sites and evaluation compatibility paths remain protected.

Ten frozen identities remain unavailable and are registered as such in
`control/bindings/checkpoints.json`: seven CrI3 short-rerun identities and three
NiBr2 short-rerun identities (Bessel 12, Bessel 16, Gaussian 32). The additional
inventory also records 23 missing or incomplete historical locations in
`control/restructure/additional-unavailable-records.json`; these facts were not
collapsed into substitute models.

## 7. Validation and recovery

The final unified suite is **135 tests passed**, recorded in
`control/restructure/final-tests.log` and `phases/06-tests.json`. It covers
frozen-input equivalence, identity and paired epochs, gate boundaries, summary
rebuilds, auxiliary metric isolation, CLI compatibility, symlinked attempt
safety, and CPU/GPU submission-environment isolation. GPU scripts now unset
`JAX_PLATFORMS` and `JAX_PLATFORM_NAME`; frozen retraining scripts are submitted
with those variables removed from the `sbatch` environment without changing
script/config bytes.

The pre-migration baseline was retained rather than hidden: the top-level suite
had 73 passing tests, `smoothness-v3` had 45 tests with one failure, and
`control/smoothness-v3` had 52 tests with one failure and one error. Those
historical failures belong to archived duplicate implementations; the current
tests cover the merged implementation and preserve the old evidence under
`control/restructure/before/` and `code/legacy/`.

The original cancelled evaluation arrays were 15141 and 15147; repair array
15179 was also cancelled after preserving its completed stages. Unfinished
indices were restored as array **15228** with concurrency 8; index 11 was
observed running on `qdd10nb24a10g1` with a GPU allocation at report time.

The seven authorized CrI3 retraining tasks first failed as jobs 15184, 15186,
15188, 15191, 15193, 15195, and 15197 because the CPU dry-run environment leaked
into GPU setup. Exact stderr hashes, preserved output directories, and the fact
that no checkpoint payload existed are recorded in
`control/restructure/recovery-repairs/training-cpu-environment/`. They were
retried with the original scripts/configurations as jobs **15231, 15233, 15235,
15237, 15239, 15241, 15243**. At report time they were pending only because the
fixed requested node was unavailable; no new failure was inferred.

## 8. Remaining limits

Gaussian-128 coverage is still incomplete. NiBr2 short Bessel candidates fail
the recorded accuracy gate, and material/stage/budget groups must not be pooled.
Slurm accounting is unavailable, so queue state and exact stdout/stderr remain
the authoritative live evidence until jobs start or finish. The active recovery
jobs must be checked again after node allocation; this report does not claim
scientific completion of those queued tasks. Historical missing inputs and
prediction directories remain missing and are reported rather than fabricated.
No cleanup, checkpoint deletion, retraining campaign, or GitHub snapshot-sync
change was performed.

## 9. Durable evidence

The control record for this work is `control/restructure/`, including phase
records, frozen-file hashes, code-path and legacy maps, checkpoint census and
verification, input bindings, recovery histories, test output, and this report.
`HANDOFF.md` remains governed by the project's explicit-update rule; this report
captures the final restructure and recovery execution state without turning the
handoff into an automatic progress log.
