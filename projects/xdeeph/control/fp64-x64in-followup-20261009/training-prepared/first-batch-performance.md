# First-batch performance snapshot

Reported at 2026-10-09T13:33:41.736465+08:00. GPU statistics cover the previous five minutes at 15-second intervals. Each job uses one distinct GPU; no dependency.

| Job | Name | State | GPU mean (range) | Memory GiB | Completed epoch | Median s/epoch | Estimated finish, Asia/Shanghai |
|---|---|---|---|---|---|---|---|
| 16617 | CrI3-G160-short-seed43 | RUNNING | 36.6% (0–54%) | 29.16/31.84 | 18/74 | 166.06 | 2026-10-09T16:12:17+08:00 |
| 16615 | CrI3-G160-long-seed43 | RUNNING | 38.3% (18–55%) | 29.15/31.84 | 18/338 | 168.56 | 2026-10-10T05:01:13+08:00 |
| 16616 | CrI3-G128-short-seed43 | RUNNING | 39.2% (0–55%) | 29.18/31.84 | 18/74 | 165.41 | 2026-10-09T16:11:49+08:00 |
| 16614 | CrI3-G128-long-seed43 | RUNNING | 38.1% (0–56%) | 29.15/31.84 | 18/338 | 164.05 | 2026-10-10T04:27:29+08:00 |

ETA uses the latest completed epoch timestamp plus median wall time between the last five epochs, including validation/checkpoint overhead, and historical stopping epoch. Remaining uncertainty includes seed-dependent stopping and throughput changes. JAX reserves 90% GPU memory; nvidia-smi shows reservation, not peak live tensors.

Second batch: eight configurations prepared and checked; none submitted. Cancelled seed42 long entries remain excluded. All four runtime splits match the requested saved split in membership and ordering. NiBr2 fixed-filling 288 CPU correction is complete in results/NiBr2/physical-scale-fp64-20261009/fixed-filling-288/results.md.

The original ~30-minute report time passed during the chat interruption. Saved telemetry at 11:41 Asia/Shanghai shows mean GPU utilization G160 short/long 0%/0%, G128 short/long 0.35%/0.6%, and memory about 28.78 GiB for all four. No epoch had finished at that point. First epochs finished around 12:44, taking 5186–5217 seconds, including initial compilation. The table above reports the resumed ~13:34 snapshot and measured steady throughput.
