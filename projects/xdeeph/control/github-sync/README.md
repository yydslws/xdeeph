# Workspace GitHub Sync

This service scans the complete projects/xdeeph tree for eligible code,
configuration, scientific documentation and public machine metadata, retaining
workspace-relative paths in the existing private GitHub repository. It also
includes bounded PNG/PDF/SVG figures beneath results/summaries. Original source
files, source Git indexes and checkpoints are never written by the service;
control/assets/inventory.json is its only generated project-source output.
The original Git history is retained locally; only current snapshots are uploaded.

Run commands with `/usr/bin/python3 -B /share/lws/projects/xdeeph/control/github-sync/sync.py`:

- `login`: start official browser authorization, connect the private repository,
  complete the first push and enable the five-minute cron task after success.
- `scan`: inspect eligible files and exclusions without creating a commit.
- `prepare`: create a local snapshot before GitHub authentication.
- `connect`: resolve the authenticated account and create or reuse an empty private xdeeph repository.
- `run`: manually snapshot and push, verifying the remote commit afterward.
- `status`: show connection, scheduler and last sync status.
- `enable`: verify a successful push, then install a five-minute cron entry.
- `enable-systemd`: verify a push and enable the persistent five-minute user timer.
- `disable`: disable only this service's configured cron entry or systemd timer.

Settings are in settings.json. New project directories and nested scientific
documentation are discovered automatically. README/AGENTS/HANDOFF, methods,
experiments, current code/tests/compat, configs, public control metadata,
control/bindings/checkpoints.json and results/summaries are included.
Runs/checkpoints/datasets/project legacy expose their README and asset map only.
Raw results are excluded; current summaries are recursively included.
Model, graph, input/output payloads and job/log directories are excluded.
Directory-prefix filtering does not exclude source files such as inputs.py.
Link targets are recorded, never followed. Files over 5 MiB, unexpected binary
files, unstable writes and likely secrets are excluded or defer the cycle.
Secret detection is conservative and heuristic;
exclusions.json records file names and reasons without file content.

Network failures preserve local commits for retry. Independent remote commits
stop uploading until reviewed. Uploads check private visibility every cycle and
never force-push or pull edits into the source workspace. Remote checks use the
official GitHub API; a Git transport connection is opened only for pending commits.
Stalled Git connections abort after 30 seconds of no traffic and retry next cycle.

The authoritative training locations remain projects/xdeeph/runs as specified by
the project AGENTS.md. Existing checkpoints elsewhere remain protected in place.
This repository is not a backup of models or datasets.

Credentials are kept only in auth/ (directory mode 0700, files mode 0600).
Service source and unit definitions are included as exact allowlisted files.
Logs, exclusions, state, mirror storage and credentials are outside the upload
white list. All service artifacts stay on /share. cron needs the host cron daemon
and GitHub credentials to remain available; token revocation appears in status.json.

On this host cron installation failed because the root filesystem is full.
The fallback timer is xdeeph-github-sync.timer. Its actual configuration and logs
live in this directory on /share; the user's systemd configuration directory is
registered with a symlink. User linger must be enabled so the user manager starts
at boot and stays alive after logout. Check with
`systemctl --user status xdeeph-github-sync.timer` and
`loginctl show-user lws -p Linger`.

The upload mirror is repository-reviewed/. The earlier local mirror in repository/
is retained locally and is never connected or uploaded. Both are excluded from
recursive scanning. completed_models_summary.csv is historical/compatibility
evidence and is no longer specially uploaded; results/summaries is the only
current generated summary root.

assets.py generates control/assets/inventory.json from filesystem metadata and
the canonical checkpoint binding. It maps model/run/dataset/raw-result units,
logical sizes, known identities/statuses and symlink targets without reading or
hashing payloads. Unknown values remain unknown; nested size rows may overlap.
Stable ordering and unchanged-content writes avoid timestamp-only commits.
The map is not a registry, backup or extra verification authority.
Credentials/auth/tokens/private keys, cache/tmp and environment internals are
excluded from both upload and asset discovery. Logs have metadata only.

If github.com is unreachable from the server, restore network access before
running `login`. A proxy may be supplied through HTTPS_PROXY for that command;
for unattended runs the same proxy must also be available to cron. Do not paste
passwords or tokens into a chat or save them in workspace source files.

This host's device endpoint works with TLS 1.2. The fallback is
`/usr/bin/python3 -B /share/lws/projects/xdeeph/control/github-sync/authorize.py start`,
then open the displayed official URL and authorize the displayed device code.
Run the same script with `finish` to retain the token through GitHub CLI,
create the private repository, push and enable cron. Tokens are passed on stdin
and never printed. All requests retain TLS certificate verification.

Run `/usr/bin/python3 -B /share/lws/projects/xdeeph/control/github-sync/verify.py`
to record mirror integrity and check the gated-evaluation checkpoint binding
against the initial snapshot. This does not load or hash checkpoint payloads.
