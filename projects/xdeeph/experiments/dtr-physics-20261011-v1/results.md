本轮只读已有数据，没有推理。CrI3 没有 overlap S，不能算交换比值，因此只做 NiBr2。

纳入 44 个模型/checkpoint。DTR 只用 wide20 几何平均；排除清单见 excluded.csv。原 trajectory-report 没收录的已完成 short seed 周期点，直接从20结构方向 CSV 重算。

先定的判读标准见 control/predeclared.md。不同 J 定义各占一列、各自相关。mechanism 是训练300结构、不截尾的纯方向 Huber，价带109–288、16 k点。robust 包含 train/validation × OLS/trimmed_Huber × cos_shell_only/cos_full/extended_1000，全部分开。Br/Ni gap 是共享一阶总误差 Huber 权重下的 onsite J13 误差贡献的绝对值（原始单位，推断为eV），不是本征能隙。

bootstrap 按模型或整条轨迹成组抽样2000次，seed=20261011。单条轨迹只有一个独立组，无法给出有效的组bootstrap区间，CI留空；不能把epoch当独立样本凑区间。其p值只作描述。控制stage：stage内各自排秩、去stage均值，再Pearson相关。


J13_mechanism_train300_Huber_all_direction_only_valence109_288

|范围|指标|rho|95%区间|点/组|

|---|---|---:|---|---|

|all|DTR|-0.415|[-0.727, -0.036]|44/16|

|short|DTR|0.079|[-0.469, 0.926]|16/8|

|long|DTR|0.111|[-0.556, 0.406]|28/8|

|stage_rank_partial|DTR|0.106|[-0.306, 0.366]|44/16|

|trajectory:NiBr2-G96-long-seed43|DTR|0.127|单轨迹无法估计|11/1|

|trajectory:NiBr2-G96-long-seed44|DTR|0.064|单轨迹无法估计|11/1|

|trajectory:NiBr2-G96-short-seed43|DTR|0.017|单轨迹无法估计|9/1|

|all|MAE|0.433|[0.115, 0.806]|44/16|

|short|MAE|-0.138|[-1.000, 0.028]|16/8|

|long|MAE|0.487|[-0.595, 0.922]|28/8|

|stage_rank_partial|MAE|0.389|[-0.386, 0.866]|44/16|

|trajectory:NiBr2-G96-long-seed43|MAE|0.864|单轨迹无法估计|11/1|

|trajectory:NiBr2-G96-long-seed44|MAE|0.073|单轨迹无法估计|11/1|

|trajectory:NiBr2-G96-short-seed43|MAE|-0.283|单轨迹无法估计|9/1|


J13_robust_validation_trimmed_Huber_cos_shell_only_J1+J3_model_over_DFT

|范围|指标|rho|95%区间|点/组|

|---|---|---:|---|---|

|all|DTR|-0.734|[-0.928, -0.243]|12/12|

|short|DTR|0.543|[-0.636, 1.000]|6/6|

|long|DTR|-0.371|[-1.000, 0.800]|6/6|

|stage_rank_partial|DTR|0.086|[-0.758, 0.848]|12/12|

|all|MAE|0.615|[0.061, 0.808]|12/12|

|short|MAE|-0.543|[-1.000, 0.600]|6/6|

|long|MAE|-0.600|[-1.000, 0.800]|6/6|

|stage_rank_partial|MAE|-0.571|[-1.000, 0.243]|12/12|

这些结果只检验当前 J13 误差，不代表所有物理量。完整定义、来源及gap绝对值见 model-checkpoint-metrics.csv；其他J形式和DTR对MAE见 correlations.csv。

![DTR](dtr-vs-physical-error.png)

![MAE](mae-vs-physical-error.png)
