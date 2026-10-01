# xDeepH Working Rules

This file applies to all of `/share/lws/projects/xdeeph`, including `code`, `runs`,
`results`, `experiments`, `tmp`, and `legacy`. The workspace data protection rules
in `/share/lws/AGENTS.md` also apply. Read `code/AGENTS.md` for runtime, Slurm,
basis naming, and job submission requirements.

## Start And Sources Of Truth

- Read HANDOFF.md before selecting a pipeline. Never infer the current method
  or experiment from directory names or search results.
- HANDOFF.md is the quick current research entry. Scientific definitions and
  interpretation live in experiments/<experiment-id>/experiment.json, README.md
  and results.md. The formal method is methods/directional_smoothness/CURRENT.md.
- Current code lives in code/training, evaluation, lifecycle, analysis and common.
  code/compat contains forwarding entrypoints only, with documented callers.
  code/legacy contains a short historical index, not copied implementations.
  Historical experiments remain in experiments.
- control stores machine run state, execution bindings, reconcile records and
  locks, never competing scientific definitions. New execution bundles belong
  under control, including the existing control/evaluations subsystem.
  Existing campaign execution bundles remain explicitly historical exceptions.
  results/summaries is the only canonical generated summary root, generated
  from experiment definitions, run records and raw results.
- Raw results use results/<material>/<protocol>/<run_id>/. Scientific conclusions
  belong in experiment results.md. Historical summaries are evidence only.
- Auxiliary response amplitude, derivative consistency, interpolation and PCA
  never enter formal Pareto automatically. Radial/magnitude response is diagnostic.
  Formal ranking uses MAE and Directional Taylor Residual with the inclusive
  1.20 MAE gate within material/stage/budget.

## HANDOFF Updates

This restructure authorizes initial creation/filling of HANDOFF. Subsequently
update it only on an explicit user request such as "update HANDOFF", "更新交接"
or equivalent when ending a conversation. Do not update it automatically after
code edits or task completion. Replace current state; put history in the relevant
experiment/results.md rather than appending a handoff log.

## Canonical Checkpoint Locations

- New training runs, including short reruns launched for evaluation, must write
  their model and checkpoint outputs beneath
  `/share/lws/projects/xdeeph/runs/<material>/<run-id>/outputs/<timestamp>/model`.
- Historical training checkpoints beneath `runs/<material>/runs` and `retries`
  remain protected in place. Do not reorganize them during cleanup.
- The unique canonical retained checkpoint root is
  `/share/lws/projects/xdeeph/checkpoints/<material>/<run-id>/model`.
  Identity/execution bindings are in `control/bindings/checkpoints.json`.
  Existing `runs/checkpoints-v3` remains protected historical data.
  Canonical entries retain params, states,
  `train.toml`, `variables.json`, and training/provenance evidence.
- `results` holds evaluation outputs; `experiments` holds scientific definitions,
  frozen plans, manifests and interpretation. New execution bindings and
  orchestration state belong in `control`; `tmp` holds working files.
  Never create a new model's only checkpoint in these directories. Existing
  checkpoints there remain protected until an explicitly scoped migration.
- Evaluation compatibility copies may exist, but their authoritative source must
  be recorded and retained under `checkpoints`. Treat existing compatibility copies as
  protected until source identity and retention have been verified.

## Checkpoint Identity And References

- Preserve frozen plans, checkpoint hashes, provenance, and manifests. Update an
  execution binding when a retained path changes; do not rewrite the frozen plan
  or weaken its hash check to accommodate a different checkpoint.
- Existing gated-evaluation binding paths are compatibility projections of
  `control/bindings/checkpoints.json`. Original provenance is retained unchanged.
- Promotion is independent copy, full file/hash and load verification, then
  execution binding update. Preserve source weights, training sites and evidence.
  Never modify a retained model/configuration in place; runtime adaptations use
  independent working copies. Preserve incomplete checkpoints too.
- A complete checkpoint identity includes the parameter epoch, paired training
  state epoch, all checkpoint files, `train.toml`, and `variables.json`.
  Use the project's recorded hash algorithm when comparing to a frozen record.
- Two compatibility copies matching one another does not prove either matches
  the frozen original. A full hash mismatch also does not by itself prove model
  parameters differ, because configuration and metadata are included. Report
  the verification scope accurately and never silently relabel a different model.
- A retained hardlink copy is not an independent backup. Do not modify weights,
  metadata, or configurations in place in a retained archive.

## Cleanup Gate

- General intermediate-output cleanup never includes model checkpoints or
  training evidence. Protect every registered checkpoint and all weight-like
  directories, even if a registry entry is absent or its path looks temporary.
- Do not recursively delete `outputs`, `source-compatible`, `runs`, `jobs`, or
  `inputs` containers. Training weights and unique evaluation inputs have lived
  in these locations. Inspect exact files and their references first.
- Do not delete all `.h5` or `.npz` files by extension. Such files can be original
  Hamiltonians, dataset graphs, frozen inputs, or predictions. Verify their role
  and reproducibility individually.
- Before a cleanup mutation, save the exact path list and checkpoint protection
  checks under `/share/lws/projects/xdeeph/control/cleanup/`. Unknown files,
  missing source checkpoints, unavailable source inputs, or active job references
  exclude the candidate from cleanup.
- A successful cleanup must preserve checkpoint registry entries and hashes and
  leave all referenced retained checkpoints available. Stop if a check fails.

## Unavailable Models And Boundaries

Unavailable frozen identities stay unavailable. Never substitute other runs,
fabricate provenance or retrain without user authorization. Independently
authorized retraining is a new identity, not recovery of a missing original.
Current availability is documented in HANDOFF and the checkpoint registry.
Disk pressure does not authorize cleanup.

## GitHub Project View

- The mirror retains projects/xdeeph paths and the README -> AGENTS -> HANDOFF
  reading chain. Sync scans the complete project for public code and metadata.
- Checkpoint identities and availability come only from
  control/bindings/checkpoints.json. control/assets/inventory.json is a generated
  filesystem map, not a new registry or scientific source of truth.
- Payloads, logs, credentials, caches, tmp and environments remain server-only.
  See control/github-sync/README.md for the scope and datasets/README.md for data.
- Historical summary roots and completed_models_summary.csv are evidence only;
  current commands and documentation must use results/summaries.
