A：3/4 个 CrI3 模型满足“几何内 oracle 解释≥80%改善且三类别 CV R²<0.1”的预设判读；逐模型限定结论。
B：主判据固定为全部占据带1–280；oracle 后剩余 ΔJ1（模型−DFT）的能带来源为CrI3-B16-long-seed42：1–112 为 31.2856、113–280 为 16.3075 meV；CrI3-B16-short-seed42：1–112 为 26.5310、113–280 为 22.7706 meV；CrI3-G160-long-seed42：1–112 为 25.9910、113–280 为 3.4350 meV；CrI3-G160-short-seed42：1–112 为 23.8804、113–280 为 13.4577 meV。
C：SOC 方向特征未通过预设有效标准。

原 validation：NiBr2 100、CrI3 196；train-only 嵌套五折选择 ridge/RBF KRR/64×64 MLP；CrI3 两层 CV 均按几何分组。CI 为 seed=20261017、2000次按结构配对重采样。CrI3 全占据带1–280、6×6×1 k网格、几何固定效应OLS；NiBr2价带109–288、原Huber J13定义。

| 模型 | 方案 | J/DFT [95% CI] | MAE (meV) | onsite RMS (meV) |
|---|---|---|---:|---:|
| NiBr2-G96-long | uncorrected | 0.734818 [0.670246, 0.885694] | 0.0295005 | 2.33741 |
| NiBr2-G96-long | oracle | 1.022460 [1.009313, 1.048016] | 0.0293028 | 0.98206 |
| NiBr2-G96-long | full | 0.932241 [0.861441, 1.085304] | 0.0294406 | 2.31375 |
| NiBr2-G96-long | without_anisotropy | 0.938767 [0.868009, 1.089016] | 0.0294408 | 2.3139 |
| NiBr2-G96-long | without_dm | 0.932113 [0.874947, 1.084296] | 0.0294445 | 2.31608 |
| NiBr2-G96-long | without_chirality | 0.931335 [0.861106, 1.083253] | 0.0294406 | 2.31377 |
| NiBr2-G96-long | without_direction | 0.928205 [0.878186, 1.094297] | 0.0294445 | 2.31667 |
| NiBr2-G96-long-seed43 | uncorrected | 0.535983 [0.436481, 0.627806] | 0.0302168 | 1.65324 |
| NiBr2-G96-long-seed43 | oracle | 0.978531 [0.964929, 0.994881] | 0.0300037 | 1.02075 |
| NiBr2-G96-long-seed43 | full | 0.764814 [0.664596, 0.851944] | 0.0301525 | 1.61378 |
| NiBr2-G96-long-seed43 | without_anisotropy | 0.768653 [0.668080, 0.856826] | 0.0301521 | 1.61353 |
| NiBr2-G96-long-seed43 | without_dm | 0.729712 [0.637304, 0.821973] | 0.0301584 | 1.61918 |
| NiBr2-G96-long-seed43 | without_chirality | 0.763530 [0.662778, 0.850254] | 0.0301525 | 1.61388 |
| NiBr2-G96-long-seed43 | without_direction | 0.728745 [0.634523, 0.820940] | 0.0301584 | 1.61948 |
| NiBr2-G96-long-seed44 | uncorrected | 0.658160 [0.594909, 0.810655] | 0.0297649 | 2.5841 |
| NiBr2-G96-long-seed44 | oracle | 1.003601 [0.992398, 1.022968] | 0.0295556 | 0.981283 |
| NiBr2-G96-long-seed44 | full | 0.890643 [0.830531, 1.039326] | 0.0296965 | 2.56132 |
| NiBr2-G96-long-seed44 | without_anisotropy | 0.895108 [0.834328, 1.046700] | 0.0296959 | 2.56113 |
| NiBr2-G96-long-seed44 | without_dm | 0.864725 [0.802619, 1.012992] | 0.0297028 | 2.56499 |
| NiBr2-G96-long-seed44 | without_chirality | 0.890452 [0.831367, 1.040062] | 0.0296966 | 2.56142 |
| NiBr2-G96-long-seed44 | without_direction | 0.863583 [0.799173, 1.014013] | 0.0297028 | 2.56511 |
| NiBr2-G160-long | uncorrected | 0.714012 [0.637099, 0.861518] | 0.0289396 | 2.16982 |
| NiBr2-G160-long | oracle | 1.041756 [1.023592, 1.069061] | 0.0287326 | 1.00611 |
| NiBr2-G160-long | full | 0.911525 [0.833381, 1.061770] | 0.0288775 | 2.142 |
| NiBr2-G160-long | without_anisotropy | 0.913730 [0.836979, 1.065974] | 0.0288771 | 2.14193 |
| NiBr2-G160-long | without_dm | 0.882249 [0.808834, 1.036766] | 0.0288835 | 2.14612 |
| NiBr2-G160-long | without_chirality | 0.910145 [0.830921, 1.061212] | 0.0288776 | 2.14211 |
| NiBr2-G160-long | without_direction | 0.880424 [0.806001, 1.034964] | 0.0288835 | 2.14635 |
| NiBr2-B16-long | uncorrected | 0.723749 [0.657981, 0.872931] | 0.0288086 | 2.30906 |
| NiBr2-B16-long | oracle | 1.038009 [1.015368, 1.060333] | 0.0286001 | 0.986144 |
| NiBr2-B16-long | full | 0.899950 [0.827967, 1.047026] | 0.0287447 | 2.28298 |
| NiBr2-B16-long | without_anisotropy | 0.905697 [0.833863, 1.051733] | 0.0287446 | 2.28292 |
| NiBr2-B16-long | without_dm | 0.878429 [0.803988, 1.033064] | 0.0287465 | 2.28357 |
| NiBr2-B16-long | without_chirality | 0.898815 [0.825502, 1.045262] | 0.0287447 | 2.283 |
| NiBr2-B16-long | without_direction | 0.879417 [0.808274, 1.032156] | 0.0287472 | 2.28398 |
| NiBr2-B20-long | uncorrected | 0.684871 [0.639695, 0.798057] | 0.0282406 | 2.09146 |
| NiBr2-B20-long | oracle | 1.006994 [0.996154, 1.027683] | 0.0280452 | 0.99846 |
| NiBr2-B20-long | full | 0.884566 [0.831202, 0.998274] | 0.0281703 | 2.05881 |
| NiBr2-B20-long | without_anisotropy | 0.888516 [0.834794, 1.004111] | 0.0281702 | 2.05899 |
| NiBr2-B20-long | without_dm | 0.888812 [0.834914, 1.005724] | 0.0281756 | 2.06303 |
| NiBr2-B20-long | without_chirality | 0.884436 [0.832489, 0.998347] | 0.0281704 | 2.0589 |
| NiBr2-B20-long | without_direction | 0.886613 [0.838628, 1.008684] | 0.0281754 | 2.06281 |
| CrI3-G160-short-seed42 | uncorrected | 5.980985 [4.219261, 12.180127] | 0.0782815 | 1.24442 |
| CrI3-G160-short-seed42 | oracle | 2.660825 [1.790971, 4.983947] | 0.077864 | 0.96249 |
| CrI3-G160-short-seed42 | geometry_only | 5.980780 [4.219048, 12.179805] | 0.0781078 | 1.12223 |
| CrI3-G160-short-seed42 | within_only | 2.660757 [1.790973, 4.984045] | 0.078096 | 1.10253 |
| CrI3-G160-short-seed42 | full | 5.936396 [4.183688, 12.081964] | 0.0782712 | 1.23621 |
| CrI3-B16-short-seed42 | uncorrected | 7.179755 [4.961620, 15.152428] | 0.0777919 | 1.28773 |
| CrI3-B16-short-seed42 | oracle | 3.192969 [2.243115, 6.437774] | 0.0773415 | 0.956016 |
| CrI3-B16-short-seed42 | geometry_only | 7.179622 [4.961629, 15.152073] | 0.0776064 | 1.14418 |
| CrI3-B16-short-seed42 | within_only | 3.192717 [2.243051, 6.437606] | 0.0775974 | 1.12387 |
| CrI3-B16-short-seed42 | full | 7.204877 [4.965683, 15.262963] | 0.077779 | 1.27665 |
| CrI3-G160-long-seed42 | uncorrected | 5.323719 [3.793065, 10.934436] | 0.0452203 | 0.891484 |
| CrI3-G160-long-seed42 | oracle | 2.308887 [1.825906, 4.093965] | 0.0448677 | 0.649565 |
| CrI3-G160-long-seed42 | geometry_only | 5.323811 [3.793012, 10.934718] | 0.0450758 | 0.786694 |
| CrI3-G160-long-seed42 | within_only | 2.308878 [1.825903, 4.093892] | 0.0450643 | 0.773169 |
| CrI3-G160-long-seed42 | full | 5.192936 [3.705861, 10.651805] | 0.0452168 | 0.888177 |
| CrI3-B16-long-seed42 | uncorrected | 7.503553 [5.246954, 15.729427] | 0.0454523 | 1.09787 |
| CrI3-B16-long-seed42 | oracle | 3.116974 [2.374319, 5.831322] | 0.0450216 | 0.742791 |
| CrI3-B16-long-seed42 | geometry_only | 7.503229 [5.246537, 15.729271] | 0.0452709 | 0.938044 |
| CrI3-B16-long-seed42 | within_only | 3.116953 [2.374249, 5.831329] | 0.0452791 | 0.936556 |
| CrI3-B16-long-seed42 | full | 7.397178 [5.178660, 15.492411] | 0.0454504 | 1.09575 |

A：几何分解与判读（within-only 的改善占完整 oracle 改善≥80%，且三相关类别 CV R² 均<0.1 才支持预注册结论）。

| 模型 | within/完整oracle改善 | 类别 CV R² | 支持当前不变量不可预测 |
|---|---:|---|---|
| CrI3-G160-short-seed42 | 1.0000204598034856 | {"Cr_d": 0.055576807460875455, "I_p": 0.012487316683381988, "I_s": 0.012551911003121141} | True |
| CrI3-B16-short-seed42 | 1.0000632807172543 | {"Cr_d": 0.1446439026293923, "I_p": 0.008388826181728648, "I_s": 0.007689358572673943} | False |
| CrI3-G160-long-seed42 | 1.0000030136895173 | {"Cr_d": 0.03915758809413217, "I_p": 0.018624481205030352, "I_s": 0.019221292175080174} | True |
| CrI3-B16-long-seed42 | 1.0000047673487542 | {"Cr_d": 0.02837790818978181, "I_p": 0.007046291399913973, "I_s": 0.006526594385749873} | True |

| 模型 | split | 类别 | 几何方差占比 | 几何内方差占比 |
|---|---|---|---:|---:|
| CrI3-G160-short-seed42 | train | Cr_d | 0.224973 | 0.775027 |
| CrI3-G160-short-seed42 | train | I_p | 0.144368 | 0.855632 |
| CrI3-G160-short-seed42 | train | I_s | 0.149548 | 0.850452 |
| CrI3-G160-short-seed42 | validation | Cr_d | 0.478828 | 0.521172 |
| CrI3-G160-short-seed42 | validation | I_p | 0.454200 | 0.545800 |
| CrI3-G160-short-seed42 | validation | I_s | 0.455475 | 0.544525 |
| CrI3-B16-short-seed42 | train | Cr_d | 0.185003 | 0.814997 |
| CrI3-B16-short-seed42 | train | I_p | 0.129376 | 0.870624 |
| CrI3-B16-short-seed42 | train | I_s | 0.139353 | 0.860647 |
| CrI3-B16-short-seed42 | validation | Cr_d | 0.482289 | 0.517711 |
| CrI3-B16-short-seed42 | validation | I_p | 0.456903 | 0.543097 |
| CrI3-B16-short-seed42 | validation | I_s | 0.459334 | 0.540666 |
| CrI3-G160-long-seed42 | train | Cr_d | 0.072840 | 0.927160 |
| CrI3-G160-long-seed42 | train | I_p | 0.040751 | 0.959249 |
| CrI3-G160-long-seed42 | train | I_s | 0.041692 | 0.958308 |
| CrI3-G160-long-seed42 | validation | Cr_d | 0.491114 | 0.508886 |
| CrI3-G160-long-seed42 | validation | I_p | 0.467281 | 0.532719 |
| CrI3-G160-long-seed42 | validation | I_s | 0.467565 | 0.532435 |
| CrI3-B16-long-seed42 | train | Cr_d | 0.044356 | 0.955644 |
| CrI3-B16-long-seed42 | train | I_p | 0.027772 | 0.972228 |
| CrI3-B16-long-seed42 | train | I_s | 0.027978 | 0.972022 |
| CrI3-B16-long-seed42 | validation | Cr_d | 0.510137 | 0.489863 |
| CrI3-B16-long-seed42 | validation | I_p | 0.491889 | 0.508111 |
| CrI3-B16-long-seed42 | validation | I_s | 0.492923 | 0.507077 |

B：每模型前两类（全部30类结果及95%区间在 oracle-residual-decomposition.csv；一阶导数在oracle本征态计算）。

| 模型 | 类别 | oracle比值 | 直接替换后比值 [95% CI] | 一阶 ΔJ1 (meV) |
|---|---|---:|---|---:|
| CrI3-G160-short-seed42 | Cr_onsite_p__scalar | 2.660825 | 1.985404 [1.615105, 3.182621] | -15.196976 |
| CrI3-G160-short-seed42 | Cr_onsite_s__scalar | 2.660825 | 2.384400 [1.770150, 4.225635] | -6.256050 |
| CrI3-B16-short-seed42 | Cr_onsite_p__scalar | 3.192969 | 2.602735 [2.033605, 4.612475] | -13.281875 |
| CrI3-B16-short-seed42 | I_onsite_p__scalar | 3.192969 | 2.616276 [1.771536, 5.247834] | -12.964901 |
| CrI3-G160-long-seed42 | Cr_onsite_p__scalar | 2.308887 | 1.442721 [1.269753, 2.029528] | -19.473453 |
| CrI3-G160-long-seed42 | Cr_onsite_s__scalar | 2.308887 | 2.004921 [1.633043, 3.364775] | -6.835233 |
| CrI3-B16-long-seed42 | Cr_onsite_p__scalar | 3.116974 | 2.291142 [1.844422, 3.885162] | -18.566236 |
| CrI3-B16-long-seed42 | I_onsite_p__scalar | 3.116974 | 2.502432 [1.962880, 4.492499] | -13.816436 |

B 的类别沿用旧实验：orbital scalar 指 spin-scalar 矩阵，里面还可含去掉整体δS之后的轨道非标量残差，不能把类别名称中的 scalar 误称仍是整体平移。闭合度在各模型 b-closure.json。

C：嵌套CV与方向组消融；without_direction 为原v1特征重选模型对照，Br_p 始终复用v1 full校正器。

| 模型 | 方案 | 类别 | CV R² | 所选算法 |
|---|---|---|---:|---|
| NiBr2-G96-long | full | Ni_d | 0.151549 | krr |
| NiBr2-G96-long | without_anisotropy | Ni_d | 0.155934 | krr |
| NiBr2-G96-long | without_dm | Ni_d | 0.088618 | krr |
| NiBr2-G96-long | without_chirality | Ni_d | 0.156274 | krr |
| NiBr2-G96-long | without_direction | Ni_d | 0.113505 | krr |
| NiBr2-G96-long-seed43 | full | Ni_d | 0.166288 | krr |
| NiBr2-G96-long-seed43 | without_anisotropy | Ni_d | 0.172986 | krr |
| NiBr2-G96-long-seed43 | without_dm | Ni_d | 0.097082 | krr |
| NiBr2-G96-long-seed43 | without_chirality | Ni_d | 0.169859 | krr |
| NiBr2-G96-long-seed43 | without_direction | Ni_d | 0.104139 | krr |
| NiBr2-G96-long-seed44 | full | Ni_d | 0.124955 | krr |
| NiBr2-G96-long-seed44 | without_anisotropy | Ni_d | 0.131088 | krr |
| NiBr2-G96-long-seed44 | without_dm | Ni_d | 0.052770 | krr |
| NiBr2-G96-long-seed44 | without_chirality | Ni_d | 0.128251 | krr |
| NiBr2-G96-long-seed44 | without_direction | Ni_d | 0.059914 | krr |
| NiBr2-G160-long | full | Ni_d | 0.152299 | krr |
| NiBr2-G160-long | without_anisotropy | Ni_d | 0.158170 | krr |
| NiBr2-G160-long | without_dm | Ni_d | 0.083626 | krr |
| NiBr2-G160-long | without_chirality | Ni_d | 0.156264 | krr |
| NiBr2-G160-long | without_direction | Ni_d | 0.086943 | krr |
| NiBr2-B16-long | full | Ni_d | 0.188850 | krr |
| NiBr2-B16-long | without_anisotropy | Ni_d | 0.194211 | krr |
| NiBr2-B16-long | without_dm | Ni_d | 0.152730 | krr |
| NiBr2-B16-long | without_chirality | Ni_d | 0.193491 | krr |
| NiBr2-B16-long | without_direction | Ni_d | 0.171984 | krr |
| NiBr2-B20-long | full | Ni_d | 0.244843 | krr |
| NiBr2-B20-long | without_anisotropy | Ni_d | 0.244582 | krr |
| NiBr2-B20-long | without_dm | Ni_d | 0.172662 | krr |
| NiBr2-B20-long | without_chirality | Ni_d | 0.248145 | krr |
| NiBr2-B20-long | without_direction | Ni_d | 0.188135 | krr |
| CrI3-G160-short-seed42 | full | Cr_d | 0.055577 | krr |
| CrI3-G160-short-seed42 | full | I_p | 0.012487 | ridge |
| CrI3-G160-short-seed42 | full | I_s | 0.012552 | ridge |
| CrI3-B16-short-seed42 | full | Cr_d | 0.144644 | krr |
| CrI3-B16-short-seed42 | full | I_p | 0.008389 | ridge |
| CrI3-B16-short-seed42 | full | I_s | 0.007689 | ridge |
| CrI3-G160-long-seed42 | full | Cr_d | 0.039158 | krr |
| CrI3-G160-long-seed42 | full | I_p | 0.018624 | ridge |
| CrI3-G160-long-seed42 | full | I_s | 0.019221 | ridge |
| CrI3-B16-long-seed42 | full | Cr_d | 0.028378 | krr |
| CrI3-B16-long-seed42 | full | I_p | 0.007046 | ridge |
| CrI3-B16-long-seed42 | full | I_s | 0.006527 | ridge |

NiBr2 ΔJ及起终点离散度（eV；样本标准差）：

```json
{
  "delta_J": {
    "mean": -0.019609233835382496,
    "sample_std": 0.0020450751771418775,
    "range": 0.005374245659167512
  },
  "uncorrected_J": {
    "mean": -0.06447992292235614,
    "sample_std": 0.007040656523598544,
    "range": 0.018986389889753895
  },
  "corrected_J": {
    "mean": -0.08408915675773865,
    "sample_std": 0.005652486680304024,
    "range": 0.01598735751231066
  },
  "unit": "eV"
}
```

保护核验：8314文件；一致=True；本实验共享新增=426704100 bytes。首次方法浏览在hash基线之前，不声称覆盖该阶段。未修改旧结果/HANDOFF。

原CrI3 pilot的20结构仅覆盖17几何，固定效应设计不满秩；其失败记录原样保留。替代pilot使用含较多几何内重复磁构型的20结构，必须通过1e-8门槛。仅在替代审计H与统计核验通过后，单独清理本轮原pilot生成的20份H，清单与释放空间见control/superseded-pilot-cleanup.json；其他scratch内容保留。

B：窗口选择及其适用范围

后续 onsite 校正统一以 CrI3 全部占据带1–280为主判据，113–280为辅助诊断。该选择在本轮新增数值结果之前固定：沿用v1主判据并纳入所有占据态，避免根据校正成功率挑选窗口。1–112的自旋响应是否显著必须实测，不能预设半芯无贡献。
两窗口的J1都是指定Kohn–Sham带能量的有效拟合系数；DFT约24.6与5.38 meV的差异不证明哪一个等于物理交换。真正的DFT总能量交换还需要含双计数修正的一致总能量映射；不能用本次窗口选择替代该验证。
这里的 ΔJ1=oracle−DFT；类别干预 ΔJ1=替换后−oracle，负值表示降低J1。三窗口采用同一结构、同一固定效应设计和相同bootstrap抽样，1–280=1–112+113–280逐结构及拟合均检查闭合。

| 模型 | 窗口 | 方案 | DFT J1 (meV) | J1/DFT [95% CI] | 超额 ΔJ1 [95% CI] (meV) |
|---|---|---|---:|---|---|
| CrI3-G160-short-seed42 | all_occupied | uncorrected | 22.481670 | 5.980985 [4.219261, 12.180127] | 111.980852 [91.910945, 132.891733] |
| CrI3-G160-short-seed42 | all_occupied | oracle | 22.481670 | 2.660825 [1.790971, 4.983947] | 37.338124 [19.734409, 55.474264] |
| CrI3-G160-short-seed42 | all_occupied | full | 22.481670 | 5.936396 [4.183688, 12.081964] | 110.978424 [91.147423, 131.379475] |
| CrI3-G160-short-seed42 | deep_1_112 | uncorrected | 17.808431 | 3.398554 [2.313949, 5.529616] | 42.714480 [25.432646, 61.091117] |
| CrI3-G160-short-seed42 | deep_1_112 | oracle | 17.808431 | 2.340962 [1.362505, 3.885415] | 23.880422 [6.308435, 41.918274] |
| CrI3-G160-short-seed42 | deep_1_112 | full | 17.808431 | 3.334240 [2.262301, 5.430316] | 41.569156 [24.107009, 59.800842] |
| CrI3-G160-short-seed42 | valence_113_280 | uncorrected | 4.673239 | 15.821918 [-70.164709, 101.032427] | 69.266372 [65.566897, 73.230578] |
| CrI3-G160-short-seed42 | valence_113_280 | oracle | 4.673239 | 3.879737 [-12.444692, 20.102605] | 13.457702 [12.419245, 14.374485] |
| CrI3-G160-short-seed42 | valence_113_280 | full | 4.673239 | 15.852496 [-71.028732, 101.681101] | 69.409268 [65.654131, 73.235398] |
| CrI3-B16-short-seed42 | all_occupied | uncorrected | 22.481670 | 7.179755 [4.961620, 15.152428] | 138.931204 [120.033527, 160.010943] |
| CrI3-B16-short-seed42 | all_occupied | oracle | 22.481670 | 3.192969 [2.243115, 6.437774] | 49.301611 [32.706561, 67.399543] |
| CrI3-B16-short-seed42 | all_occupied | full | 22.481670 | 7.204877 [4.965683, 15.262963] | 139.495999 [120.628170, 160.238710] |
| CrI3-B16-short-seed42 | deep_1_112 | uncorrected | 17.808431 | 3.795842 [2.661668, 6.531355] | 49.789561 [33.322578, 67.794629] |
| CrI3-B16-short-seed42 | deep_1_112 | oracle | 17.808431 | 2.489801 [1.506429, 4.409938] | 26.531027 [10.125758, 44.568251] |
| CrI3-B16-short-seed42 | deep_1_112 | full | 17.808431 | 3.733843 [2.607729, 6.432452] | 48.685447 [32.282098, 66.677734] |
| CrI3-B16-short-seed42 | valence_113_280 | uncorrected | 4.673239 | 20.074915 [-91.152019, 131.848674] | 89.141643 [84.900678, 93.690754] |
| CrI3-B16-short-seed42 | valence_113_280 | oracle | 4.673239 | 5.872548 [-21.896193, 33.934289] | 22.770584 [21.685833, 23.765154] |
| CrI3-B16-short-seed42 | valence_113_280 | full | 4.673239 | 20.432035 [-92.449098, 133.958580] | 90.810552 [86.352244, 95.558434] |
| CrI3-G160-long-seed42 | all_occupied | uncorrected | 22.481670 | 5.323719 [3.793065, 10.934436] | 97.204430 [89.996184, 105.460320] |
| CrI3-G160-long-seed42 | all_occupied | oracle | 22.481670 | 2.308887 [1.825906, 4.093965] | 29.425972 [25.224569, 34.853738] |
| CrI3-G160-long-seed42 | all_occupied | full | 22.481670 | 5.192936 [3.705861, 10.651805] | 94.264216 [86.929592, 102.150131] |
| CrI3-G160-long-seed42 | deep_1_112 | uncorrected | 17.808431 | 3.304277 [2.639115, 5.140681] | 41.035549 [36.625343, 46.983379] |
| CrI3-G160-long-seed42 | deep_1_112 | oracle | 17.808431 | 2.459475 [1.994738, 3.719056] | 25.990967 [21.681711, 31.785657] |
| CrI3-G160-long-seed42 | deep_1_112 | full | 17.808431 | 3.261702 [2.606221, 5.076817] | 40.277358 [35.832584, 46.175689] |
| CrI3-G160-long-seed42 | valence_113_280 | uncorrected | 4.673239 | 13.019260 [-55.408521, 83.674157] | 56.168881 [52.267637, 59.934541] |
| CrI3-G160-long-seed42 | valence_113_280 | oracle | 4.673239 | 1.735037 [-2.646094, 6.320402] | 3.435005 [2.137436, 4.398369] |
| CrI3-G160-long-seed42 | valence_113_280 | full | 4.673239 | 12.552342 [-53.079585, 81.011189] | 53.986859 [50.007384, 57.604002] |
| CrI3-B16-long-seed42 | all_occupied | uncorrected | 22.481670 | 7.503553 [5.246954, 15.729427] | 146.210730 [138.911531, 155.194836] |
| CrI3-B16-long-seed42 | all_occupied | oracle | 22.481670 | 3.116974 [2.374319, 5.831322] | 47.593107 [43.190914, 52.967326] |
| CrI3-B16-long-seed42 | all_occupied | full | 22.481670 | 7.397178 [5.178660, 15.492411] | 143.819241 [136.823525, 152.440711] |
| CrI3-B16-long-seed42 | deep_1_112 | uncorrected | 17.808431 | 4.115595 [3.219164, 6.432861] | 55.483861 [51.217857, 61.157021] |
| CrI3-B16-long-seed42 | deep_1_112 | oracle | 17.808431 | 2.756789 [2.233968, 4.187169] | 31.285649 [27.213873, 36.723242] |
| CrI3-B16-long-seed42 | deep_1_112 | full | 17.808431 | 4.079878 [3.198381, 6.370726] | 54.847793 [50.623531, 60.509627] |
| CrI3-B16-long-seed42 | valence_113_280 | uncorrected | 4.673239 | 20.414128 [-92.318764, 133.518320] | 90.726869 [86.748459, 94.612527] |
| CrI3-B16-long-seed42 | valence_113_280 | oracle | 4.673239 | 4.489540 [-15.579178, 24.819553] | 16.307458 [15.176288, 17.111752] |
| CrI3-B16-long-seed42 | valence_113_280 | full | 4.673239 | 20.038496 [-90.212234, 131.436984] | 88.971448 [85.192336, 92.700078] |

B：oracle后各窗口前三个降低超额最明显的类别；全部类别含I s、Cr s/p半芯和非标量onsite，保存在band-window-categories.csv。

| 模型 | 窗口 | 类别 | 一阶 ΔJ1 (meV) | 直接替换 ΔJ1 [95% CI] (meV) |
|---|---|---|---:|---|
| CrI3-B16-long-seed42 | all_occupied | Cr_onsite_p__scalar | -18.566236 | -18.566068 [-22.412762, -15.694290] |
| CrI3-B16-long-seed42 | all_occupied | I_onsite_p__scalar | -13.816436 | -13.815936 [-14.352157, -13.234337] |
| CrI3-B16-long-seed42 | all_occupied | I_onsite_s__scalar | -8.202853 | -8.202818 [-8.633296, -7.806069] |
| CrI3-B16-long-seed42 | deep_1_112 | Cr_onsite_p__scalar | -17.891827 | -17.891624 [-21.690957, -15.068838] |
| CrI3-B16-long-seed42 | deep_1_112 | I_onsite_s__scalar | -7.808336 | -7.808300 [-8.219945, -7.431633] |
| CrI3-B16-long-seed42 | deep_1_112 | Cr_onsite_s__scalar | -5.714209 | -5.713022 [-7.300989, -4.512127] |
| CrI3-B16-long-seed42 | valence_113_280 | I_onsite_p__scalar | -13.808888 | -13.808389 [-14.343961, -13.227119] |
| CrI3-B16-long-seed42 | valence_113_280 | Cr_onsite_p__scalar | -0.674409 | -0.674445 [-0.728853, -0.627762] |
| CrI3-B16-long-seed42 | valence_113_280 | Cr_onsite_s__scalar | -0.525229 | -0.525317 [-0.578327, -0.483463] |
| CrI3-B16-short-seed42 | all_occupied | Cr_onsite_p__scalar | -13.281875 | -13.269441 [-25.330458, -2.584801] |
| CrI3-B16-short-seed42 | all_occupied | I_onsite_p__scalar | -12.964901 | -12.965034 [-13.454188, -12.465228] |
| CrI3-B16-short-seed42 | all_occupied | I_onsite_s__scalar | -7.736936 | -7.736879 [-8.063265, -7.460808] |
| CrI3-B16-short-seed42 | deep_1_112 | Cr_onsite_p__scalar | -12.756635 | -12.744231 [-24.726608, -2.126241] |
| CrI3-B16-short-seed42 | deep_1_112 | I_onsite_s__scalar | -7.364900 | -7.364843 [-7.675964, -7.102121] |
| CrI3-B16-short-seed42 | deep_1_112 | Cr_onsite_s__scalar | -5.255610 | -5.215649 [-11.493859, 0.678379] |
| CrI3-B16-short-seed42 | valence_113_280 | I_onsite_p__scalar | -12.958882 | -12.959016 [-13.447160, -12.460009] |
| CrI3-B16-short-seed42 | valence_113_280 | Cr-I_hopping__scalar | -6.551281 | -6.550822 [-6.984501, -6.124401] |
| CrI3-B16-short-seed42 | valence_113_280 | I-I_hopping__scalar | -1.325192 | -1.325427 [-1.394110, -1.262676] |
| CrI3-G160-long-seed42 | all_occupied | Cr_onsite_p__scalar | -19.473453 | -19.472866 [-23.586098, -16.481285] |
| CrI3-G160-long-seed42 | all_occupied | Cr_onsite_s__scalar | -6.835233 | -6.833668 [-8.642522, -5.526414] |
| CrI3-G160-long-seed42 | all_occupied | I_onsite_p__scalar | -1.493495 | -1.493298 [-2.200114, -0.688944] |
| CrI3-G160-long-seed42 | deep_1_112 | Cr_onsite_p__scalar | -18.796581 | -18.795929 [-22.868093, -15.846110] |
| CrI3-G160-long-seed42 | deep_1_112 | Cr_onsite_s__scalar | -6.298762 | -6.297081 [-8.047129, -5.031139] |
| CrI3-G160-long-seed42 | deep_1_112 | I_onsite_s__scalar | -0.888075 | -0.888073 [-1.382207, -0.359610] |
| CrI3-G160-long-seed42 | valence_113_280 | I_onsite_p__scalar | -1.493300 | -1.493104 [-2.199724, -0.689551] |
| CrI3-G160-long-seed42 | valence_113_280 | Cr_onsite_p__scalar | -0.676872 | -0.676937 [-0.732033, -0.632544] |
| CrI3-G160-long-seed42 | valence_113_280 | Cr_onsite_s__scalar | -0.536472 | -0.536587 [-0.590123, -0.494776] |
| CrI3-G160-short-seed42 | all_occupied | Cr_onsite_p__scalar | -15.196976 | -15.184587 [-27.038974, -3.585970] |
| CrI3-G160-short-seed42 | all_occupied | Cr_onsite_s__scalar | -6.256050 | -6.214508 [-12.493240, -0.056991] |
| CrI3-G160-short-seed42 | all_occupied | I_onsite_p__scalar | -5.925924 | -5.926060 [-6.677317, -5.190550] |
| CrI3-G160-short-seed42 | deep_1_112 | Cr_onsite_p__scalar | -14.600581 | -14.588113 [-26.345864, -3.106975] |
| CrI3-G160-short-seed42 | deep_1_112 | Cr_onsite_s__scalar | -5.798341 | -5.756907 [-11.893636, 0.292539] |
| CrI3-G160-short-seed42 | deep_1_112 | I_onsite_s__scalar | -2.729899 | -2.729824 [-3.197391, -2.296908] |
| CrI3-G160-short-seed42 | valence_113_280 | I_onsite_p__scalar | -5.923194 | -5.923331 [-6.674334, -5.187959] |
| CrI3-G160-short-seed42 | valence_113_280 | Cr-I_hopping__scalar | -4.885050 | -4.884797 [-5.330959, -4.455745] |
| CrI3-G160-short-seed42 | valence_113_280 | I_onsite_p__spin | -0.935384 | -0.940545 [-1.113276, -0.803042] |

并行执行：每结构一个验证任务；学习按方案/原子类别/外层折独立，模型bootstrap独立并行；参数网格、五折划分、seed、窗口、拟合与bootstrap次数不变。新增代码SHA256一致=True；并行等价核验通过=True。详见control/parallel-plan.md。
