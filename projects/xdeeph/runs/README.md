# Training Files

New training outputs use `runs/<material>/<run_id>/outputs/<timestamp>/model`.
Historical runs-v3/runs/retries and checkpoints-v3 stay protected in place.
Official saved models are in `../checkpoints/`; their IDs and availability
are listed in [models.json](../control/mappings/models.json).

GitHub contains this description and the
[server file index](../control/server-files/index.json), which records training
file locations. Weights, optimizer states, training outputs and logs stay on
the server. GitHub is not a model backup.
