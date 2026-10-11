目前没有证据证明 stage 内 DTR 明显反映 J13 物理误差，也不能按预设标准直接宣布毛刺无害：DTR 的分层相关很弱，但 MAE 对物理误差并没有稳定为正。不同J定义给出的相关方向也不同，不能混着下结论。

训练300结构mechanism口径：

short，DTR 对物理误差：rho=0.079，95%区间 [-0.469, 0.926]。

long，DTR 对物理误差：rho=0.111，95%区间 [-0.556, 0.406]。

stage_rank_partial，DTR 对物理误差：rho=0.106，95%区间 [-0.306, 0.366]。

trajectory:NiBr2-G96-long-seed43，DTR 对物理误差：rho=0.127，95%区间 无法估计（仅一条独立轨迹）。

trajectory:NiBr2-G96-long-seed44，DTR 对物理误差：rho=0.064，95%区间 无法估计（仅一条独立轨迹）。

trajectory:NiBr2-G96-short-seed43，DTR 对物理误差：rho=0.017，95%区间 无法估计（仅一条独立轨迹）。

short，MAE 对物理误差：rho=-0.138，95%区间 [-1.000, 0.028]。

long，MAE 对物理误差：rho=0.487，95%区间 [-0.595, 0.922]。

stage_rank_partial，MAE 对物理误差：rho=0.389，95%区间 [-0.386, 0.866]。

trajectory:NiBr2-G96-long-seed43，MAE 对物理误差：rho=0.864，95%区间 无法估计（仅一条独立轨迹）。

trajectory:NiBr2-G96-long-seed44，MAE 对物理误差：rho=0.073，95%区间 无法估计（仅一条独立轨迹）。

trajectory:NiBr2-G96-short-seed43，MAE 对物理误差：rho=-0.283，95%区间 无法估计（仅一条独立轨迹）。

未完成20结构wide的short周期点：NiBr2-G96-short-seed43-epoch126, NiBr2-G96-short-seed43-epoch140, NiBr2-G96-short-seed44-epoch112, NiBr2-G96-short-seed44-epoch126, NiBr2-G96-short-seed44-epoch14, NiBr2-G96-short-seed44-epoch140, NiBr2-G96-short-seed44-epoch28, NiBr2-G96-short-seed44-epoch42, NiBr2-G96-short-seed44-epoch56, NiBr2-G96-short-seed44-epoch70, NiBr2-G96-short-seed44-epoch84, NiBr2-G96-short-seed44-epoch98。这些点已有J，仍不能用旧DTR补齐。

44个纳入点由12个正式模型、22个long seed best/周期点、2个short seed best和8个已完成short周期点组成。short seed44尚无完整周期wide，只有best；不把未完成点称为已有全套指标。

因此主结论是：当前数据不支持用wide DTR替代本轮J13误差指标；“long新增毛刺是否随机、平均后是否不伤J”要等任务二实测。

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

