首次构建30509完整恢复7个周期点后，因整数优化器计数不同被保护性断言拦住；失败日志和已构建partial模型全部保留，不覆盖。

states的924个叶子都在optax Adam/Muon inner_states的mu/nu等优化器状态、count，或调度器[1][count]下；layernorm出现在优化器参数动量的路径里，不是前向归一化运行统计量。用户要求的states平均以存在归一化统计量为条件，实际不满足。因此v2只做params平均+末点states，以及区间最佳单点。未改变任何科学判读阈值。新模型写models-repair-v2，不覆盖旧产物。
