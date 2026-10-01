# Canonical Retained Checkpoints

Canonical model path: /share/lws/projects/xdeeph/checkpoints/<material>/<run_id>/model.
Identity, recorded verification status and unavailable originals are in
../control/bindings/checkpoints.json, the only checkpoint source of truth.
Incomplete and historical checkpoints elsewhere stay protected in place.

GitHub exposes the registry and ../control/assets/inventory.json. Parameters,
optimizer/training states and model payloads remain server-only. The inventory
does not verify or change identities, relocate weights, or substitute missing models.
