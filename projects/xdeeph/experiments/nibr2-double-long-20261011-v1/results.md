加长训练后，J13 仍停在原 long 的水平附近，末段也基本不涨了。这更支持模型或数据存在限制，继续堆训练时间未必能解决。DTR 单独看，不拿它判断 J。

最终周期点 epoch 1246：J13 比值 0.633887，MAE 2.91645e-05，DTR 0.000261131；Br/Ni onsite gap 为 0.00954878 / 0.0248449。

原 long 三条轨迹最后的 J13 比值为 [0.676283885928204, 0.5584038329886055, 0.6693972238912586]；本轮末三点斜率 0.000110993/epoch。描述性“明显”预定为距 1 的误差至少再缩小 0.05，“停住”预定为末三点变化不超过 0.02；这只是一轮 seed42 实验，不是统计显著性结论。

本轮 DTR 从首个周期点的 0.00014841 变到 0.000261131。原 long 末点 DTR：NiBr2-existing-G96=0.000262416, NiBr2-G96-long-seed43=0.000168319, NiBr2-G96-long-seed44=0.000132538。

seed42 历史轨迹表的 DTR 标为 retained se-taylor-v1，与本轮 wide 不同，只作背景，不直接比数值；seed43/44 是相同 wide 协议。每点指标见 checkpoint-metrics.csv。两张图分别按 epoch 和 epoch ÷ 实际总 epoch 对齐；同 epoch 的学习率不同，不能直接当成同训练阶段。best 用红星单列。

Br/Ni onsite gap 的所有新旧轨迹均使用 v2 新敏感度；seed42 的5个参考点仅补测该项，不改旧结果。实际周期 checkpoint 为14，best为1322；下一周期1335晚于实际结束1322。

原 long 末点 MAE：NiBr2-existing-G96=3.07905e-05, NiBr2-G96-long-seed43=3.17221e-05, NiBr2-G96-long-seed44=3.13295e-05。本轮最终 MAE 与这些值的差：NiBr2-existing-G96=-1.62598e-06, NiBr2-G96-long-seed43=-2.55762e-06, NiBr2-G96-long-seed44=-2.16504e-06。
