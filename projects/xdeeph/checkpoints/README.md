# Official Saved Models

Official model path: `checkpoints/<material>/<run_id>/model`.
The [model index](../control/mappings/models.json) records identity, path,
availability and previous verification. Incomplete and older checkpoints
elsewhere stay protected in place.

GitHub contains the model index and [server file index](../control/server-files/index.json).
Parameters, optimizer/training states and large model files stay on the server.
The file index does not verify models, move weights or replace missing originals
with other runs. Historical model IDs keep their original names.
