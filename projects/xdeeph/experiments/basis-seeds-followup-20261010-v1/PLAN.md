# Basis seed and checkpoint follow-up

All actual Slurm submissions are pinned to qdd10nb24a10g1, partition gpu,
account deeph, QOS normal. Initial scheduler availability: five of eight GPUs.
PrivateData=jobs prevents observation of other users' pending jobs.

Training: CrI3 G96/B12/B16/B20, short and long, seeds43/44; fixed retained
splits, original model/optimizer/schedule, bs1 and gpu*1. Submit all long
jobs before short. Long checkpoints every33 epochs; preserve all generated
checkpoints. DeepH's observed cache is the shared CrI3 input-directory cache,
not the per-basis cache requested through the environment variable.

Evaluation: retained se-taylor-wide-v1 CrI3 seed42 models and G128/G160
seed43/44 wide scores are reused read-only. New sixteen checkpoints fill the
six-basis by three-seed comparison within each budget. Report seed geometric
mean and seed range; bootstrap 2000 paired structure samples with an outer
resampling of the three matched seed IDs. Ratios below1 indicate the numerator
has smaller DTR. Gaussian/Bessel family contrast equally weights each of the
three basis choices; inference is conditional on this panel. Check B12/B16/B20
order separately for all three seeds and both budgets.

NiBr2: twelve formal models, four G96 seed best models, and twenty periodic
long seed43/44 checkpoints; each long seed includes its retained best, making
11 checkpoints per trajectory. All nine magnetic Ni are evaluated:20 common
validation structures,4 tangent azimuths, signed5/10/20 degree steps,3 zero
repeats,219 states per structure and720 directional scores per checkpoint.
All inference uses N3 fp64, bs1, float64 magnetic inputs and complex128 output.
Fixed float64 moment arrays avoid last-bit host/libm differences in input
regeneration. Reproducible raw inputs/outputs are generated on node-local
scratch and removed only after successful scoring; receipts and scores persist.

Mechanism: reuse all300 training structures and direction-only Huber features.
Valence exchange is J13(model)/J13(DFT), bands109–288, equal4x4 k weights.
Onsite gaps are the Br and total Ni contributions to the first-order J13 error,
using common weights fixed by the total first-order Huber fit. Ni semicore-touch
and valence onsite contributions are separately retained. This first-order
quantity is distinct from the independently fitted exact valence-band ratio.
The assembly/sensitivity code reproduced all three energy segments and all six
first-order contributions of a retained prediction to numerical precision.

Per-seed epoch plots show DTR, validation MAE, valence exchange ratio, Br onsite
gap, Ni onsite gap. Spearman correlations use all ten metric pairs separately
for each seed; epochs are dependent observations, so p-values are descriptive.
Joint checkpoint selection equally weights within-trajectory ranks of MAE,
DTR and abs(exchange ratio−1). Preserve ties and also mark Pareto points.

Existing trajectories: six retained MAE/DTR trajectories are inventoried;
NiBr2 G96/G128 exchange measurements are scheduled for their ten checkpoints.
Retained old DTR remains labelled se-taylor-v1 and is not mixed with wide DTR.
CrI3 has no retained overlap S, so its requested band-exchange objective and
three-objective checkpoint choice remain unavailable. Its two-objective points
are explicitly provisional.

Lower priority: CrI3/NiBr2 G96 seed42,404000 decay budget with15 uniform periodic
checkpoints; CrI3 G96 long seed42 dropout0.05 and both Muon/AdamW decay×3.
GPU estimates were reported before submission. An afterok CPU resource gate
checks node10 after priority-one training and submits only the number of extra
jobs fitting the free GPU count, with no migration.

Sources, old results and HANDOFF are read-only. New submission/state records:
/share/lws/projects/xdeeph/control/basis-seeds-followup-20261010-v1/.
New scientific outputs:
/share/lws/projects/xdeeph/results/summaries/basis-seeds-followup-20261010-v1/.


继续执行补充（2026-10-10）：第4项新增 NiBr2 G96 short seed43/44 两条轨迹：20个周期checkpoint ×20结构 wide（17566），22个checkpoint交换/onsite测量（17568），与主任务合并报告（17570）。新增CrI3 G128/G160 short/long seed43/44八条已有轨迹的80个周期checkpoint ×20结构 wide，拆为两个顺序CPU数组（17572、17574），报告17576；best结果只读复用。所有补测固定a10、CPU、N3 fp64、bs1、float64磁矩，依赖第2项完成。CrI3缺少overlap S，不构造三指标最优，仅给出MAE/DTR两指标暂定点。第3项资源门增加15分钟重查及已提交配置去重，直到四份配置均在a10空闲GPU上提交。
