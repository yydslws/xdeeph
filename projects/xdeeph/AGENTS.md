# xDeepH Working Rules

These rules apply to all of /share/lws/projects/xdeeph. Also follow
/share/lws/AGENTS.md and code/AGENTS.md.

## Start Here

Read HANDOFF.md before choosing work. Current experiment settings and scientific
interpretation live in experiments/<experiment>/experiment.json, README.md and
results.md. The formal metric is methods/directional_smoothness/CURRENT.md.
Current code is in code/{training,evaluation,run_management,analysis,common}.
Old entrypoints only forward to that code. Retired code is recovered from Git.

Control holds run records, model/path mappings, submissions, job status updates
and locks. New job records belong under control, including control/evaluations.
Older experiment-local job records stay in place as history.
Per-run results use results/<material>/<evaluation-method>/<run_id>/.
Combined tables belong in results/summaries/; scientific conclusions belong in
the experiment's results.md. Older summary tables are historical evidence.

Formal comparison uses validation MAE and Directional Taylor Residual, with
MAE <= 1.20 * best comparable MAE within material/stage/budget.
The accuracy-smoothness trade-off (Pareto front) uses those two metrics only.
Directional response, derivative consistency, interpolation and PCA are
auxiliary. Radial/magnitude response is diagnostic.

## HANDOFF

Update HANDOFF only when the user explicitly asks, such as "update HANDOFF" or
"更新交接". Replace current information; keep history in experiment/results.md.
Routine code changes and task completion do not authorize a HANDOFF update.

## Model Locations And Protection

- New training outputs, including short reruns, must use
  /share/lws/projects/xdeeph/runs/<material>/<run-id>/outputs/<timestamp>/model.
- Official saved models use
  /share/lws/projects/xdeeph/checkpoints/<material>/<run-id>/model.
  IDs, paths and availability are in control/mappings/models.json, the model index.
- Historical checkpoints in runs/<material>/runs, retries, runs/checkpoints-v3,
  results, experiments and tmp stay protected in place. Do not reorganize them
  during cleanup. Never put a new model's only checkpoint in evaluation or tmp.
- Preserve params, paired states, train.toml, variables.json, splits, logs,
  training history and source records together, including incomplete checkpoints.
- Compatibility copies remain protected until their source identity and saved
  official model are verified. The model index is the official model record;
  compatibility mapping files refer to it.

Moving a model requires an independent copy, verification of every file/hash and
successful model loading, then updated references. Preserve the source, training
location and evidence. Do not rewrite fixed run plans or weaken recorded hash
checks when a path changes. Never edit saved weights/configuration in place;
runtime adjustments use independent working copies. Hardlinks are not independent
backups and must not be overwritten.

A complete checkpoint identity includes parameter epoch, paired training-state
epoch, every checkpoint file, train.toml and variables.json. Use the recorded
hash algorithm. Two matching compatibility copies do not prove agreement with
the original record. A full hash mismatch does not alone prove parameters differ:
configuration and metadata are included. State exactly what was checked.

## Cleanup

General intermediate-file cleanup never includes checkpoints or training evidence.
Protect every listed checkpoint and every weight-like directory, even if absent
from the index. Do not recursively delete outputs, source-compatible, runs, jobs
or inputs containers. Do not delete files by .h5/.npz extension alone.

Before separately authorized cleanup, record exact paths and checkpoint protection
checks in control/cleanup/. Missing inputs/checkpoints, unknown files and paths used
by running or queued jobs are excluded. Preserve model index entries, recorded
hashes and available referenced checkpoints. Stop if a protection check fails.
Disk pressure does not authorize cleanup.

## Missing Originals

Unavailable original identities stay unavailable. Never substitute another run,
fabricate history or retrain without authorization. Separately authorized retraining
creates a new identity; it does not recover the missing original. HANDOFF and the
model index document availability.

## GitHub

The mirror keeps projects/xdeeph paths and the README -> AGENTS -> HANDOFF reading
order. Upload code, documents, public job records, small per-run scientific results
and summary results. Weights, datasets, Hamiltonian matrix containers, prediction
arrays, logs, credentials, caches, tmp and environments remain on the server.
control/server-files/index.json describes server files; it does not verify models
or replace scientific records. See control/github-sync/README.md and datasets/README.md.
Historical result tables are evidence only; current commands use results/summaries.
