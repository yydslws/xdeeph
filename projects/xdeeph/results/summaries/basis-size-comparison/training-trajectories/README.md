# Six representative training trajectories

Only CrI3 Gaussian 96/160 and Bessel 12/20; NiBr2 Gaussian 96/128.
CrI3 G160 reuses the independently rerun trajectory already in progress.
Other configurations start from scratch with the exact formal long configuration; only I/O paths and checkpoint retention change.
NiBr2 G128 keeps configured basis_num=0 (absolute count 128).
Five epochs are retained with paired params/states and actual optimizer counters.
New CrI3 targets: 44100, 79968, 119952, 159936, 198744 updates.
NiBr2 targets: 44100, 80100, 120000, 159900, 198300 updates.
Unchanged stopping policy uses a 202000 scheduler budget and ends before exactly 202000.
Evaluation starts after training, using unchanged se-taylor-v1 and streaming cleanup.
MAE is the exact checkpoint validation loss; DTR is the eight pointwise R/(S+1e-12) arithmetic mean.
Zero-repeat is retained uncorrected. Every checkpoint is evaluated.
Each output directory receives checkpoint-summary.csv, structure-direction-details.csv and trajectory.png/pdf.
plan.json records provenance and output paths; submissions.json records actual Slurm jobs.

| Configuration | Training job | Evaluation controller |
|---|---:|---:|
| CrI3-gaussian-96 | 16230 | 16231 |
| CrI3-gaussian-160 | 16189 (already complete) | 16224 |
| CrI3-bessel-12 | 16232 | 16233 |
| CrI3-bessel-20 | 16234 | 16235 |
| NiBr2-gaussian-96 | 16236 | 16237 |
| NiBr2-gaussian-128 | 16238 | 16239 |

Batch collector job: 16241. Checkpoint evaluation arrays are submitted automatically after successful training.

Five new training jobs run simultaneously on the existing training node. Evaluation arrays may use any available node in the same GPU partition to avoid serializing 25 checkpoints on one node.
