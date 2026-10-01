# Basis Capacity Pareto Benchmark

**HISTORICAL PRE-RESTRUCTURE SNAPSHOT.** Its directory layout and progress entries
are historical evidence. Start at ../AGENTS.md and ../HANDOFF.md; current scientific
scope is ../experiments/capacity-scan-20260929/experiment.json, current method is
../methods/directional_smoothness/CURRENT.md, generated tables are in
../results/summaries/capacity-scan. Original document evidence is retained in
control/restructure/historical-source-metadata on the server; copied source
implementations are no longer retained in code/legacy.

Implementation and server snapshot: 2026-10-01.

## Experiment Structure

The canonical project is `/share/lws/projects/xdeeph`. The local directory is a review mirror.
The only current candidate source is `experiments/capacity-scan-20260929/manifest.json`.
Gaussian uses raw 96, 0, 160 and absolute 96, 128, 160; Bessel uses 12, 16, 20.
Training configurations, training shell scripts, checkpoints and historical run directories are preserved.

```text
control/lifecycle/
  experiments/
    cri3-capacity-scan-20260929/experiment.json
    nibr2-capacity-scan-20260929/experiment.json
  runs/<material>/<original-run-id>.json
  summary/
    runs.csv, runs.json, README.md                  # all experiments
    scoped/<experiment-type>/<material>/...        # filtered projections
    capacity-scan/
      CrI3.csv, CrI3.json, CrI3.md
      NiBr2.csv, NiBr2.json, NiBr2.md
      <material>-migration.json
experiments/capacity-scan-20260929/
  manifest.json                                   # unchanged source
  short-plan-<material>.json
  long-validation-plan-<material>.json
  long-validation-plan.json                       # material-specific plans combined
results/<material>/evaluations-v3/
  capacity-scan-20260929/                          # formal short protocol
  capacity-scan-20260929-long/                     # formal long protocol
    capacity-evaluation-plan.json
    capacity-controllers/<run-id>/<phase>/submit.sh
    jobs/<run-id>/{zero,perturbations}/...
    results.csv, metrics-detail.csv               # produced by existing scorer
results/<material>/directional-metric-benchmark-capacity-scan-20260930/capacity-scan/
  models/<run-id>/response_curves.json             # existing auxiliary data
  figures/<stage>-budget<budget>/
    basis_num_vs_mae.{png,svg,csv,json}
    basis_num_vs_taylor_residual.{png,svg,csv,json}
    accuracy_smoothness_pareto.{png,svg,csv,json}
    representative_directional_response.{png,svg,csv,json}
```

Every material experiment records `basis_capacity_scan`, the approved hypothesis,
controlled variables, changed variables, included runs, stage and an empty conclusion.
No final model is automatically selected. Each material currently has six short candidates
and two existing long runs. Four existing long training runs have final best-checkpoint
test-loss log entries and are registered as completed without resubmission.

## Workflow

Run commands on papp from `/share/lws/projects/xdeeph/code` with
`/share/lws/environments/deeph/bin/python`. Examples below use `python` for brevity.

```bash
cd /share/lws/projects/xdeeph/code
export TMPDIR=/share/lws/projects/xdeeph/tmp
export TMP="$TMPDIR" TEMP="$TMPDIR"
export XDG_CACHE_HOME="$TMPDIR/cache" MPLCONFIGDIR="$TMPDIR/matplotlib"
export JAX_COMPILATION_CACHE_DIR="$TMPDIR/jax-cache" PYTHONPYCACHEPREFIX="$TMPDIR/pycache"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$JAX_COMPILATION_CACHE_DIR" "$PYTHONPYCACHEPREFIX"

python lifecycle/experiment_lifecycle.py --root /share/lws/projects/xdeeph \
  create-experiment cri3-capacity-scan-20260929 \
  --type basis_capacity_scan --material CrI3 --name 'CrI3 basis capacity scan' \
  --hypothesis 'Increasing basis capacity may improve accuracy but affect directional smoothness.' \
  --controlled backbone --controlled optimizer --controlled batch \
  --controlled blocks --controlled 'training budget' \
  --changed basis_type --changed basis_num --stage mixed

python lifecycle/experiment_lifecycle.py --root /share/lws/projects/xdeeph \
  reconcile --experiment-type basis_capacity_scan

python lifecycle/experiment_lifecycle.py --root /share/lws/projects/xdeeph \
  capacity-plan --material CrI3 --stage short --dry-run

python lifecycle/experiment_lifecycle.py --root /share/lws/projects/xdeeph \
  summary --experiment-type basis_capacity_scan --material CrI3 --stage short --budget 44000

python evaluation/submit_capacity_smoothness.py plan --material CrI3 --stage short --test-only
python evaluation/submit_capacity_smoothness.py plan --material CrI3 --stage long --test-only
```

Repeat for NiBr2. Reconciliation registers manifest candidates even when results are missing,
and registers existing `-long` descendants. Manual registrations and evaluation memberships
survive reconciliation. Filtered summary commands do not overwrite the global summary.

Only after storage and previous-job status are resolved:

```bash
python lifecycle/experiment_lifecycle.py --root /share/lws/projects/xdeeph \
  capacity-plan --material NiBr2 --stage short --submit

python evaluation/submit_capacity_smoothness.py submit --material CrI3 --stage short
python evaluation/submit_capacity_smoothness.py submit --material CrI3 --stage long
```

The training dispatch uses `training/submit_capacity_scan.py`. Its identities include absolute basis,
seed, all optimizer and scheduler settings, network settings and data controls. Completed
runs, paired checkpoints and active jobs are reused. Raw Gaussian 0 and 128 compare equally.
An old submission that cannot be confirmed failed/cancelled is `submission_unknown` and is
blocked from automatic resubmission. A checkpoint-only run is retained for recovery, rather
than silently treated as a completed equal-budget run.

Formal evaluation calls the existing `share_smoothness.py` controller and `infer.py` helpers,
with their existing zero-consistency and perturbation stages and the existing `score.py`.
The adapter only manages canonical paths, reuse, Slurm checks and lifecycle synchronization.
It applies the lifecycle eligibility decision before invoking the unchanged metric scorer.
Completed predictions can proceed directly to scoring; active phases are reused. After scoring,
the capacity summary and figures are refreshed. No training checkpoint is rewritten.

Every new submission checks storage, requires GPU partition/node/GPU requests, checks
`/share` output paths, and runs `sbatch --test-only`. Formal submission hooks repeat these
checks when a controller advances to its next phase. New logs use `/share/lws/slurm/%x-%j.*`.

After evaluation, refresh material reports and Stage 2 candidates:

```bash
python sync_capacity_benchmark.py --material CrI3 \
  --root /share/lws/projects/xdeeph/results/CrI3/directional-metric-benchmark-capacity-scan-20260930/capacity-scan

python lifecycle/experiment_lifecycle.py --root /share/lws/projects/xdeeph \
  capacity-plan --material CrI3 --stage long --dry-run

python lifecycle/experiment_lifecycle.py --root /share/lws/projects/xdeeph summary
```

The long plan selects formal Pareto candidates and strict interior turning points in MAE
or formal mean Taylor residual, separately by basis family and short budget. It also lists
all already existing long runs independently of those selections. It never submits long
training jobs. Candidate reasons are `pareto` or `turning_point`; the conclusion remains open.

## Metric Contract

- Gate: completed current runs, across both families, within material + short/long + budget;
  inclusive `MAE <= 1.20 * best MAE`. Incomplete runs keep their observed MAE but have no gate decision.
- Formal metric: `se-taylor-v1`, original `se_tangent` arithmetic mean of fixed-H(0)
  cubic Taylor-fit residuals over full canonical edges, four structures and two tangent directions.
  Six signed perturbations, geometry and normalization are unchanged.
- Detail summaries use tangent directions only: mean, median, interpolated p90, largest
  tangent residual and its structure. Incomplete expected direction coverage is unavailable.
  Reliability flags do not alter the historical metric value.
- Pareto minimizes validation MAE and formal mean residual only. Current manifest membership,
  eligibility, complete metrics, stage and budget are required. No composite score is produced.
- Auxiliary `directional-response-benchmark-v2` Taylor diagnostics remain auxiliary and never
  populate formal Taylor fields. Previously projected diagnostic values have been corrected.
- Response statistics use full rotation at fixed magnetic-moment magnitude, with full,
  onsite and hopping partitions. Amplitude has no preferred direction and never enters Pareto.
- Curves show a fixed run/structure/rotation direction selected lexicographically for display,
  not a best model. Duplicate samples at the same angle are averaged. Curves never concatenate
  different structures. Every figure includes its own CSV and JSON source metadata.
- Gaussian and Bessel trend panels are separate. Materials, stages and budgets have separate
  figure directories. Incomplete training observations use hollow points; only completed runs
  are connected. Missing formal data is visibly unavailable, with no fabricated points.

## Historical Migration

The material reports include 11 historical CrI3 basis records and 9 historical NiBr2 basis
records. All 20 were resolved from explicit index/config evidence; zero are unknown in this
snapshot. The general fallback also reads explicit checkpoint `model/variables.json` values.
Names such as `c2/c3/c4/c6` never supply a multiplier. Unresolvable records remain visible
as `unknown` / `legacy_unknown`. Historical IDs and directories are unchanged, and historical
records are excluded from the current capacity gate and Pareto candidates.

## Dry-Run Example And Summary

The real NiBr2 dry run reuses five completed short runs. Default128 has no final log or
valid checkpoint and its old accounting state cannot currently be verified. It is retained
with `absolute_basis_num=128` and `submission_unknown`. Storage preflight reports:

```json
{
  "status": "ok",
  "submit_allowed": true,
  "checks": {
    "/share/lws/projects/xdeeph/tmp": {"status": "ok"},
    "/share/lws/slurm": {"status": "ok"}
  }
}
```

Selected real summary fields, short budget 44000:

| material | family | absolute basis | validation MAE | test MAE | gate | formal Taylor mean | Pareto |
|---|---|---:|---:|---:|---|---|---|
| CrI3 | Gaussian | 96 | 8.049959e-05 | 7.665077e-05 | pass | 0.003236199225 | pareto |
| CrI3 | Bessel | 20 | 8.335813e-05 | 7.957004e-05 | pass | 0.003344574593 | dominated |
| NiBr2 | Gaussian | 96 | 5.942060e-05 | 5.771932e-05 | pass | 0.0008396286177 | pareto |
| NiBr2 | Bessel | 12 | 7.652059e-05 | 7.514619e-05 | fail | unavailable | gate_failed |

All 11 accuracy-eligible evaluations now have completed formal capacity Taylor metrics:
five CrI3 short, two NiBr2 short, and two long per material. Incomplete training observations
and accuracy-gate failures remain visible. Existing directional response curves are available
for the scored short runs. All four figure types are generated for each stage/budget group;
long response panels show unavailable where no auxiliary full-rotation curves exist.

## Validation And Next Run Plan

Local unit discovery: 57 passed. papp discovery: 54 passed; the remote checkout contains
fewer pre-existing test modules. Static unused-name checks passed. Focused tests cover
sentinel identity, manifest restrictions, gate scope, formal aggregation, diagnostic isolation,
dominance, historical visibility, registration preservation, script resource requests,
storage blocking, reuse and all four figure/data exports.
All 11 initially eligible formal evaluation start scripts passed `sbatch --test-only`.
Those initial scheduling checks did not submit jobs. The existing formal controller adapter
loaded successfully on papp. Project storage preflight checks the actual shared work/output
paths; root partition usage is not a submission gate. Job scripts direct temporary files,
Python/JAX caches and matplotlib configuration to `/share/lws/projects/xdeeph/tmp`.

On 2026-10-01 all 11 eligible formal evaluations were submitted after shared storage and
Slurm preflight passed. Start-controller IDs are recorded below; subsequent inference and
scoring phases have their own job IDs in `*.submission.json` next to each generated script.

| Material | Stage | Start-controller job IDs |
|---|---|---|
| CrI3 | short | 14926, 14928, 14930, 14932, 14934 |
| CrI3 | long | 14936, 14938 |
| NiBr2 | short | 14940, 14942 |
| NiBr2 | long | 14980, 14982 |

The formal evaluations have completed, with shared output/log paths. No new long training
jobs were submitted; the four existing completed long checkpoints were reused.

Runtime recovery: six short zero-inference outputs completed. Long inference exposed
missing graph paths; long scopes now link each profile's prepared short graph directory,
preserving existing caches. The server scorer also lacked the existing response-gain
helpers: these were synchronized after verifying all prior metric functions are unchanged.
The CrI3 Bessel20 CUDA CUBIN failure reproduced with the environment disable flag. Runtime
logging later established that DeepH still enabled the compilation cache. Recovery isolated
the old cache and compiled fresh executables; both inference profiles and formal scoring
completed. Its obsolete lifecycle failure flag is cleared. Prior failure logs are retained.
Only controllers with `DependencyNeverSatisfied` were cancelled; completed outputs and
running jobs were reused. Resumed phase IDs are in the scope plans and script submission files.
The separate historical scorer test suite still has one stale test expecting a missing
`directional_summary` API; its metric primitives passed, and the formal scorer was not
refactored. Current capacity tests pass.

Targeted CUDA recovery uses the existing dispatcher with an explicit run filter:

```bash
python evaluation/submit_capacity_smoothness.py submit --material CrI3 --stage short \
  --run-id capacity-scan-bessel-n20 --fresh-jit-cache
```

This submits only an unfinished, inactive selected evaluation. A new generation is stored
in `jobs/<run-id>/runtime-options.json`; each profile uses `inputs-jit-<generation>/graph`
linked to the original graph directory and `config-jit-<generation>.toml`. Original configs,
shared caches and checkpoints are retained. The native infer CLI is unchanged; a small
launcher reports the actual JAX cache flag and directory on exit. Valid formal metrics
clear the obsolete lifecycle failure flag. Start job 15074 is the first isolated attempt.
Its zero inference (15078) completed all 12 structures successfully. Runtime logging
confirmed JAX 0.11.0 and `cache_enabled=True`, despite the environment disable flag.
The fresh input-local cache recovered the failed GPU kernel without changing dependencies,
model weights, graph data or scoring. Perturbation inference 15082 completed all 72
structures, and score controller 15084 completed the final evaluation. All 11 are complete
and the Slurm queue is empty. New inference scripts no longer set the ineffective disable
flag; isolated-cache recovery and actual-runtime logging remain available.

Bessel20 formal statistics: mean 0.003344574593, median 0.003348294260,
p90 0.0035031811889, worst 0.003534879606 at structure `32_6`.

Current execution order:

1. Check the shared project and log filesystems, then perform Slurm test-only preflight.
   `/share` has approximately 1.6 TiB available. Record actual scheduler/accounting errors
   if encountered; do not block shared project tasks solely on root partition usage.
2. Confirm the old NiBr2 default128 job state before considering a retry. Assess the retained
   CrI3 default128 checkpoint against the full short budget; it is not treated as completed.
3. The 11 eligible evaluations are complete. Keep their outputs and four existing long
   results as validation evidence; do not repeat completed evaluations.
4. Review the regenerated long-validation candidate plans from the short Pareto data.
   Additional long training remains planned only, with no automatic final model selection.
5. Decide whether additional turning-point validation or intermediate capacity points are
   scientifically justified. New grid points require an explicit manifest update, not automatic expansion.

No final best model or hypothesis conclusion has been assigned. Current submission and
evaluation states are recorded in each scope's `capacity-evaluation-plan.json`.
