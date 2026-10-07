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
