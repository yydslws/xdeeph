结论：SWA尚在计算，不能判为有效或无效对照。首次构建因states整数优化器计数不同被拦住，已保留产物和日志；修复构建作业30540已实际提交。

states 924个叶子实际为Adam/Muon优化器状态和计数，不含前向归一化运行统计量；states平均的条件分支不适用。继续做最后3点、最后5点、后半程params平均，均取末点states，分别对照各区间验证MAE最优单点。新模型写入models-repair-v2。

判读阈值未改，预声明见control/predeclared.md；实施修复说明见control/implementation-repair.md。评估与95%区间由构建通过后自动提交的作业生成。
