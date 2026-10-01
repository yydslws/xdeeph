# Private workspace snapshots

Source: /share/lws. One-way snapshots every five minutes when files change.
Workspace-relative paths are retained. Original development Git history is not imported.
SYNC_MANIFEST.json records file hashes and link targets; links are not followed.
Weights, training states, datasets, raw results, environments, caches and credentials remain local.
This repository is not a complete model or dataset backup.
Make edits on the server; independent remote commits pause automatic uploads.
