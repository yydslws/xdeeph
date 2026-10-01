# Workspace Data Protection

These rules apply throughout `/share/lws`, including project outputs, experiments,
results, temporary directories, legacy paths, and symlink aliases.

## Model Weights Are Persistent Data

- Treat every model weight and checkpoint as persistent user data, regardless of
  its current directory. A checkpoint inside `results`, `experiments`, `tmp`,
  `outputs`, `jobs`, or `source-compatible` is still protected.
- Protect parameter data, optimizer/training states, checkpoint metadata, model
  configuration, variable definitions, dataset splits, training logs, provenance,
  and checkpoint registries together. Preserve incomplete checkpoints as well;
  an incomplete or failed run does not authorize deletion.
- A request to clean intermediate files does not authorize deleting checkpoints
  or their training evidence. Delete such data only when the user explicitly
  identifies it for deletion; do not ask again when that authorization already exists.
- Before working inside a project, read its root `AGENTS.md` and any applicable
  child instructions. For xdeeph, read
  `/share/lws/projects/xdeeph/AGENTS.md` even when starting from this workspace root.

## Cleanup Requirements

- Never infer that a file is disposable solely from its extension or parent name.
  `.h5`, `.npz`, `.bin`, `.pytree`, and `outputs` can contain primary data.
- Do not run broad `find ... -delete`, `find ... -exec rm -rf`, `git clean`, or
  recursive deletion of result/experiment/run containers for routine cleanup.
- First enumerate exact cleanup candidates and their resolved paths. Check all
  candidates against checkpoint registries and inspect their descendants for
  weights, `params`, `states`, `*.pytree`, Orbax metadata, and protected evidence.
  Protect both symlink aliases and their targets. Unknown contents stay in place.
- Restrict routine cleanup to specifically identified reproducible cache or
  inference artifacts whose source inputs and checkpoints still exist. Ensure
  no active training or evaluation job uses them.
- Record the exact candidate list, protection checks, and removal outcome in the
  project's durable control directory before considering cleanup complete.
- Inventory, hash checks, and recovery are read-only by default. Do not move,
  overwrite, rename, deduplicate, or retrain models as part of an inspection.

## Checkpoint Preservation

- Establish and document one canonical training location per project. Evaluation
  directories must reference retained weights; they must not hold the only copy.
- Before any authorized relocation, verify parameter and training-state payloads,
  configuration, provenance, and full checkpoint hashes at the retained location.
  Keep the source until references are updated and the retained checkpoint loads.
- Hardlinks protect against removing one pathname but are not independent backups:
  overwriting a linked file changes all links. Never edit retained weights in place.
