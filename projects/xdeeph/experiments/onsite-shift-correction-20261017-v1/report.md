尚未完成 held-out 校正评价，不能判断是否达到预设标准。

baseline pilot 24906 已通过：20个结构最大能量差6.82e-13 eV，同子集J13差5.12e-15。校正器学习pilot24907正在运行，成功后24908按实测资源放行全量。预注册见control/predeclared.md；只用CPU，未申请GPU。

最终报告将使用原validate（NiBr2 100、CrI3 196），不包含test。NiBr2旧300结构是train；CrI3旧报告392结构含validate+test，因此不将旧全样本点值直接当本轮validation基线。CrI3主窗口为全部占据带1–280，价带113–280单独保留。


执行更新：两个pilot均已通过，全量200个CPU任务24909–25108及最终汇总25109已经实际提交；当前仍在计算，最终科学结论待validation和bootstrap完成。完整状态见../../control/status-20261017/mainline-progress.md。
