# Training preparation: trajectories and seeds

All ten jobs are prepared only; DeepH train --dry-run and sbatch --test-only passed. No training submitted.

Original seed 42 long configurations change only checkpoint retention and the new output path. New seeds 43/44 use saved dataset_split_json explicitly so initialization changes while data membership and ordering stay fixed. Short and long each use their corresponding existing config, including the original learning-rate scheduler.

| Material | Stage | Seeds | Expected epochs | Interval | GPU h/run | Params+states disk/run (GiB) |
|---|---|---|---:|---:|---:|---:|
| CrI3 | short | 43, 44 | 74 | 7 | 3.39 | 1.84 |
| CrI3 | long | 42, 43, 44 | 338 | 33 | 15.49 | 1.83 |
| NiBr2 | short | 43, 44 | 144 | 14 | 2.51 | 1.26 |
| NiBr2 | long | 42, 43, 44 | 661 | 66 | 11.53 | 1.26 |

Total estimate: 92.85 GPU h; planning allowance 121.42 GPU h (20% plus 1 h/job).
Ten latest checkpoints plus best: 15.48 GiB. Reserve another 1 GiB per run for isolated caches/logs: total about 25.48 GiB. Graph inputs are shared read-only and not duplicated.

The epoch estimates reflect existing stopping behavior; different seeds can shift the stopping epoch slightly. Only the ten most recent periodic checkpoints are retained by the fresh run. No original model/output is reused as a writable destination.
