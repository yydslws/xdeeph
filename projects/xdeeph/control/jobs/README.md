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
