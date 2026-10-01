# Server File Index

[index.json](index.json) lists research files on the server: models, training
outputs, datasets and per-run results. It records paths, known model IDs,
availability, logical sizes and link targets using filesystem metadata and
the model index.

Large files stay on the server; small scientific results are also uploaded
to GitHub when allowed by the sync rules. Nested size entries can overlap and
must not be summed. Unknown values stay unknown. This index does not load
models, hash weights, move files or verify identities. Credentials, caches
and temporary files are omitted.
