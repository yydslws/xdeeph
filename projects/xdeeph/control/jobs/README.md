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

Experiment receipts from 2026-10-11 through 2026-10-16 are registered read-only through compatible derived JSON under `control/evaluations/experiment-receipts-20261017/`, with original paths and JSON pointers retained. Current mainline pilot 24906 is included. No job was modified or submitted by this registration.

The updater currently truncates its discovered snapshot to 500 rows (2200 discovered on this refresh), so automatic `current.md` does not cover every experiment. See the persistent [complete registration index](experiment-index-20261017.md). This documentation-only task did not change updater code; later automatic refreshes still have the same limitation and may replace the manual section in `current.md`. Absent historical jobs remain UNKNOWN while sacct is unavailable.
