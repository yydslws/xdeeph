# Job Records And File Mappings

This directory holds job status, submissions, locks and file mappings.
Experiment settings and conclusions belong in `../experiments/`.
Combined result tables belong in `../results/summaries/`.

- [mappings/models.json](mappings/models.json): model IDs, official paths and availability.
- `mappings/`: old experiment IDs and file paths mapped to their current locations.
- `runs/`: individual training run records.
- `evaluations/`: evaluation job records used by submitted jobs.
- `status-sync/`: job status updates and comparison plans.
- [server-files/index.json](server-files/index.json): research files on the server.
- [github-sync/](github-sync/README.md): upload code, documents and small results.
- `restructure/`, `cleanup/`: records of earlier project organization work.
- `naming/`: this naming update and its validation results.
- [Current Slurm jobs](jobs/current.md): the latest readable job snapshot.

The model index is the official model list. The server file index describes
files and does not verify model identities. Old bindings/, assets/ and
reconcile/ paths link to the new directories; they hold no duplicate files.
