# GitHub Sync

Upload code, documents, public job records, small per-run scientific results
and summary tables/figures to the configured repository. The current repository,
`yydslws/xdeeph`, is private. File paths
match the workspace. Original code, models and research results are never
edited by this service. Its only automatic project output is
`control/server-files/index.json`.

## Included Files

The `readable_scope` policy in settings.json defines the readable snapshot:

- Research Markdown and project images/PDF figures remain included at any depth within the existing safe source roots.
- Each experiment retains summary CSV/JSON and scripts in its root and one subdirectory level (for example `control/` and `metrics/` themselves).
- Deeper per-structure/task/chunk files, and bookkeeping JSON such as receipt, space-registration, scratch-peak, completion, statistics, SHA256 before/after, resources, progress, actual-batches and skipped, stay on the server.
- Tables directly named in Markdown (links, inline code or plain CSV/TSV/JSON paths) are preserved at their original relative paths even at deeper levels, provided they pass the existing safety filters. This exception keeps reports readable.
- `code/`, `configs/`, `methods/`, `control/mappings/` and the explicitly allowlisted `control/github-sync/` entry points retain their existing content.

The configured depth and filename/directory patterns are reusable rules, not an experiment-by-experiment path list. Existing size, credential, parameter-array, binary, cache/dependency and symlink protections still apply; this policy never overrides them. Missing or unsafe table references are not fabricated or copied from elsewhere.

This is a **one-way source-to-mirror snapshot**. Scope exclusions remove only previously managed copies inside `repository-reviewed/` and then on GitHub. Source project files, checkpoints, splits, logs and raw data are not removed, moved or rewritten by mirror pruning. The mirror's Git history retains prior snapshots. `snapshot-removals.json` records the exact mirror-only removal paths before execution.

The generated top-level README points first to HANDOFF and experiments/INDEX, and identifies 360-point Fourier smoothness as primary and DTR as secondary. Its template is maintained in sync.py; project entry documents remain the scientific source of truth.

## Server-Only Files

Weights, params/, states/, *.pytree, *.h5/hdf5, *.npy/npz, binary checkpoints,
graph files, Hamiltonian matrices, prediction arrays, inputs, training outputs,
logs, caches, tmp and secrets remain on the server.
Installed dependency trees and uv caches inside experiment directories are
also excluded by their explicit workspace paths in settings.json.
Runs/checkpoints/datasets expose their README and entries in the server file index. Result folders expose
scientific text files and figures; job scripts and model/graph/input folders remain excluded.
The existing 5 MiB file limit, binary checks, numeric-parameter-array check
and secret checks still apply. Link targets are recorded and never followed.
Changing files defer the sync until a stable read is possible.

The server file index describes filesystem locations and known model IDs,
without reading or hashing large files. It is not a model backup or model
verification. Nested size entries can overlap and must not be summed.
The server size inventory is refreshed at most once an hour to avoid walking
large raw-output trees every cycle; code and small result files are scanned
on every upload cycle.

## Commands

Use `/usr/bin/python3 -B /share/lws/projects/xdeeph/control/github-sync/sync.py`.

- `scan`: inspect included files and exclusions.
- `prepare`: build a local snapshot.
- `run`: upload a snapshot and verify the remote commit.
- `status`: show the last sync and scheduler status.
- `login`, `connect`: authorize and connect the private repository.
- `enable`, `enable-systemd`: enable the five-minute scheduler after a successful upload.
- `disable`: disable only this service's scheduler.

Run `review.py` to inspect upload candidates, and `verify.py` after syncing
to check mirror contents and unchanged model records. These checks do not
load or hash weights. Settings are in settings.json.

The upload mirror is repository-reviewed/. The older repository/ is kept
locally. Both are excluded from scanning, along with credentials and service
state. Current snapshot files are uploaded; source Git history stays local.
Network failures keep local commits for retry. Independent remote changes
on `main` pause uploads for review. Other branches do not block synchronization
and are left untouched. The service checks repository ownership and the
expected visibility in connection.json each cycle
and never force-pushes or pulls edits into the source project.

This host uses `xdeeph-github-sync.timer` because the root filesystem is full
and cron installation failed. Timer files, logs and credentials live on /share.
Check `systemctl --user status xdeeph-github-sync.timer`; user linger must stay
enabled. The service's auth/ directory is private and excluded from uploads.
No token or password should be pasted into documentation or chat.

If the ordinary GitHub address is unreachable, uploads try the configured
GitHub fallback addresses through a temporary localhost CONNECT tunnel.
Git continues to verify github.com's TLS certificate; system DNS and global
proxy settings stay unchanged. The service allows sixty minutes for a cycle.
Each cycle records its current phase and total elapsed time. Status changes to
`running` when an upload cycle starts; service termination records an error
while retaining the last successful upload time.

An existing mirror `.git/index.lock` stops the cycle before scanning and is
never automatically deleted. To recover an orphaned lock, stop this sync timer
and service, hold `sync.lock`, confirm no Git operation is using the mirror,
and archive the lock with a recovery record before restarting synchronization.
Interrupted subprocesses are killed and reaped before `sync.lock` is released.
Git add/commit/push operations allow ten minutes for the large mirror and local
pack creation on shared storage; other commands retain the two-minute timeout.
Git retains its thirty-second network low-speed limit.
The fallback tunnel allows ten minutes without traffic so local pack creation
does not close an otherwise working GitHub connection.

## Scope verification (2026-11-05)

`scope-preview.json` records the latest preflight count, path list and top-level distribution; `scope-report-tables.json` lists retained Markdown-referenced tables. `logs/test-sync-readable-scope.log` records test_sync.py verification. After the actual upload, status.json and remote-state.json record the duration and verified remote commit. The target for the readable snapshot is fewer than 15,000 source files.
