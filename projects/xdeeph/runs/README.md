# Training Sites

New sites: /share/lws/projects/xdeeph/runs/<material>/<run_id>/outputs/<timestamp>/model.
Historical runs-v3/runs/retries and checkpoints-v3 remain protected in place.
Retained canonical weights live in ../checkpoints; their identities and
availability come from ../control/bindings/checkpoints.json.

GitHub contains structure metadata and ../control/assets/inventory.json, not
weights, optimizer states, training outputs or logs. This mirror is not a backup.
