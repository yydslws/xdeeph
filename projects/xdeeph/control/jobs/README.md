# Current Job Status

`current.csv` is the complete machine-readable snapshot of the xDeepH jobs
currently in the queue and a bounded set of recently submitted jobs. Array jobs
are represented one element per row when the submission record provides the
indices.

`current.md` is the short human- and AI-readable view generated from
`current.csv`.

The updater discovers jobs from the project's saved submission records under
`control/training/` and `control/evaluations/`, then uses the current Slurm
queue and accounting information. These files are a snapshot, not a real-time
UI; GitHub shows the most recent successful synchronization.

A job absent from the queue is not automatically completed. When Slurm
accounting is unavailable and no reliable terminal record exists, the state is
`UNKNOWN` and the reason says so. A temporary refresh failure keeps the prior
snapshot where possible and records a stale/refresh-failure reason.

The GitHub sync refreshes this directory on its existing five-minute cycle.

## 2026-10-17 experiment receipt registration

Experiments dated 2026-10-11 through 2026-10-17 have compatible derived records under `control/evaluations/experiment-receipts-20261017/`, including nested control receipts. Original receipt paths and JSON pointers are retained. Registration does not submit or change jobs. Job 27614 additionally has a saved read-only scontrol observation.

The full snapshot at 2026-10-17T17:24:30+08:00 contains 6353 rows without truncation. The normal updater still writes only its first 500 rows; its code was not changed. Future automatic refreshes can narrow current.md/current.csv again. The [complete registration index](experiment-index-20261017.md) remains available and links all 505 experiment/job records. Missing accounting records are UNKNOWN. Some historical submitted_at fields are receipt mtimes, not verified Slurm submit times.
