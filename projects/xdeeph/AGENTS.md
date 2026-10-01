# xdeeph Project Rules

This file applies to all of `/share/lws/projects/xdeeph`, including `code`, `runs`,
`results`, `experiments`, `tmp`, and `legacy`. The workspace data protection rules
in `/share/lws/AGENTS.md` also apply. Read `code/AGENTS.md` for runtime, Slurm,
basis naming, and job submission requirements.

## Canonical Checkpoint Locations

- New training runs, including short reruns launched for evaluation, must write
  their model and checkpoint outputs beneath
  `/share/lws/projects/xdeeph/runs/<material>/runs-v3/<run-id>/outputs/<timestamp>/model`.
- Historical training checkpoints beneath `runs/<material>/runs` and `retries`
  remain protected in place. Do not reorganize them during cleanup.
- The retained v3 checkpoint archive is
  `/share/lws/projects/xdeeph/runs/checkpoints-v3/<material>/<model-id>/model`.
  It is persistent data, not a cache. Archive entries retain params, states,
  `train.toml`, `variables.json`, and training/provenance evidence.
- `results` holds evaluation outputs; `experiments` holds plans, manifests,
  bindings, and evaluation orchestration; `tmp` holds expendable working files.
  Never create a new model's only checkpoint in these directories. Existing
  checkpoints there remain protected until an explicitly scoped migration.
- Evaluation compatibility copies may exist, but their authoritative source must
  be recorded and retained under `runs`. Treat existing compatibility copies as
  protected until source identity and retention have been verified.

## Checkpoint Identity And References

- Preserve frozen plans, checkpoint hashes, provenance, and manifests. Update an
  execution binding when a retained path changes; do not rewrite the frozen plan
  or weaken its hash check to accommodate a different checkpoint.
- Existing gated-evaluation bindings are recorded in
  `experiments/v3-gated-evaluation-20261001/checkpoint-bindings.json`.
  Archive provenance is stored with each retained model under `checkpoints-v3`.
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

## Known Missing Models

The seven CrI3 `basis-short-rerun-20260927` models with Bessel n12/n16/n32/n64 and
Gaussian n32/n64/n96 currently have no recovered checkpoint. Keep them explicitly
unavailable. Do not substitute other runs, fabricate provenance, or retrain them
without user authorization. The five NiBr2 short-rerun models have retained archive
copies whose complete hashes match their frozen records.
