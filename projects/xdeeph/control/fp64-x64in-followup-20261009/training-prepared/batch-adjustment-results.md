# Adjusted two-batch training plan, 2026-10-09

Initial scheduler snapshot: a01/a03 8 GPUs free each; a02 6; a04/a10 7 each; a09 5. Total 41 unallocated GPUs on available nodes; a05-a08 DOWN. squeue returned empty while scontrol still reported 7 GPU allocations. First batch can run all four single-GPU jobs concurrently.

Cancelled before submission: CrI3-G160-long-seed42 and NiBr2-G96-long-seed42. Prepared files retained. Original plan retained in plan-before-batch-adjustment.json.

All twelve active configurations passed DeepH train --dry-run and sbatch --test-only after the adjustment. G128 source is retrain-20261002-basis-gaussian-default128 (basis_num=0 corresponds to absolute 128). Each stage preserves its original learning-rate scheduler. Saved split copied byte-for-byte and explicitly bound via dataset_split_json. device=gpu*1 for every job. Long CrI3 saves every 33 epochs, retaining up to ten latest plus best.

| Batch | Name | Job ID / Status | Epoch estimate | Save interval |
|---|---|---|---:|---:|
| 1 | CrI3-G128-long-seed43 | 16614 | 338 | 33 |
| 1 | CrI3-G128-short-seed43 | 16616 | 74 | 7 |
| 1 | CrI3-G160-long-seed43 | 16615 | 338 | 33 |
| 1 | CrI3-G160-short-seed43 | 16617 | 74 | 7 |
| 2 | CrI3-G128-long-seed44 | Prepared only, not submitted | 338 | 33 |
| 2 | CrI3-G128-short-seed44 | Prepared only, not submitted | 74 | 7 |
| 2 | CrI3-G160-long-seed44 | Prepared only, not submitted | 338 | 33 |
| 2 | CrI3-G160-short-seed44 | Prepared only, not submitted | 74 | 7 |
| 2 | NiBr2-G96-long-seed43 | Prepared only, not submitted | 661 | 66 |
| 2 | NiBr2-G96-long-seed44 | Prepared only, not submitted | 661 | 66 |
| 2 | NiBr2-G96-short-seed43 | Prepared only, not submitted | 144 | 14 |
| 2 | NiBr2-G96-short-seed44 | Prepared only, not submitted | 144 | 14 |

Total reference estimate: 101.37 GPU hours; planning allowance 133.64 GPU hours; checkpoints 19.79 GiB plus isolated caches/logs.

First-batch submissions have no dependency. All started on qdd10nb24a10g1 around 11:11 Asia/Shanghai. GPU telemetry is sampled every 15 seconds inside each allocation and includes GPU UUID and process identity. Performance report is due approximately 11:41 Asia/Shanghai. Epoch estimates follow original scheduler stopping behavior; seed can alter stopping slightly.

NiBr2 CPU-only fixed-filling correction: results/NiBr2/physical-scale-fp64-20261009/fixed-filling-288/results.md. Old physical results and HANDOFF remain unchanged.
