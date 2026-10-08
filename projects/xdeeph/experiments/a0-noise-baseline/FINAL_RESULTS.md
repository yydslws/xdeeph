# A0 最终结果索引

最终复核版位于 `results/summaries/a0-noise-baseline/verified/`；逐模型结果位于 `results/<material>/a0-noise-baseline-v1/<run_id>/verified/`。

- [24 模型结论](../../results/summaries/a0-noise-baseline/verified/results.md)
- [逐点表](../../results/summaries/a0-noise-baseline/verified/points.csv)、[模型表](../../results/summaries/a0-noise-baseline/verified/models.csv)
- [输入 hash 与 provenance](../../results/summaries/a0-noise-baseline/verified/provenance.json)
- [原始预测核验记录](../../results/summaries/a0-noise-baseline/verified/raw_prediction_audit.json)
- [运行验收](../../results/summaries/a0-noise-baseline/verified/acceptance.json)、[测试与独立产物验证](../../results/summaries/a0-noise-baseline/verified/validation.json)

24 模型、192 点覆盖完整；10 项新增测试、10 项现有指标测试通过。每种实际步长与矩阵维度模拟 10,000 次。

CrI3：96/96 点的 R/R_noise <1.5。NiBr2：44/96 点 <1.5，44 点处于 1.5–3，8 点 >3；后 8 点均为 G160 long，该模型比值中位数为 4.4152。

保留的 9 个模型、36 个结构的历史预测均未通过正式 R/S/零重复差值的匹配（72 个方向点）；另外 120 点无可用原始预测。本次 192 点均使用正式最大零重复差值近似，因此只能作带偏差的诊断，不能直接宣称噪声来源或物理信号已被证实。

初次分析、试点和初次实现源码均保留；复核版补充了有 checkpoint 身份/hash/epoch 记录的临时模型副本核验。复核前后的模型比值表完全一致，复核版修正了部分历史预测的来源分类。

没有修改既有 se-taylor-v1、basis-size-comparison 汇总、HANDOFF、checkpoint、split 或原始预测；没有训练或模型推理，没有开始 A1。

代码入口：`code/evaluation/smoothness/noise_baseline.py`。复现时使用新的 `--output-tag NAME`，避免覆盖现有产物。
