# GitHub Sync

Upload code, documents, public job records, small per-run scientific results
and summary tables/figures to the configured repository. The current repository,
`yydslws/xdeeph`, is private. File paths
match the workspace. Original code, models and research results are never
edited by this service. Its only automatic project output is
`control/server-files/index.json`.

## Included Files

README/AGENTS/HANDOFF, methods, experiments, current code/tests, configs,
public control records and `control/mappings/models.json` are included.
Small CSV, TSV, JSON, Markdown and TXT files under
`results/<material>/<evaluation-method>/<run_id>/` are uploaded directly.
Historical benchmark `models/<run>/` folders can contain scalar result files;
those are included too. No second result directory is created.

Use `results.csv` with `metrics-detail.csv` to check per-structure Taylor
residuals, norms, SNR and reliability. Existing response curves and reports
are included. Summary results remain in `results/summaries/`, including small
PNG/PDF/SVG figures. Images and PDF figures throughout included project directories
(code, methods, experiments, control and per-run results) are also uploaded:
PNG, JPG/JPEG, GIF, WebP, SVG and PDF, up to 5 MiB per file. Experiment interpretation remains in `experiments/.../results.md`.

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

## 2026-11-05 入口文档维护备注

镜像顶层 README.md 在 sync.py 的快照构建中由硬编码模板重新生成（prepare 内写入），旧模板仍含 Basis Size Comparison 当前实验和 DTR Formal method 的过时说法。本次任务仅允许修改Markdown，因此已修订现有 repository-reviewed/README.md，并新增工作区 /share/lws/README.md 导航，未改同步脚本或settings、未触发同步。工作区顶层README目前也不在exact_files里；再次同步可能覆盖镜像顶层文案。持久的现行科研入口为[项目README](../../README.md)、[HANDOFF](../../HANDOFF.md)和[实验索引](../../experiments/INDEX.md)。后续若要修正生成行为，须另行授权非Markdown修改。
