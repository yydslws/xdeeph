# DTR 结论收口（2026-10-17）

DTR 作为次要质量指标，不作为物理精度的替代。

2026-10-17 复核原报告后收口；本次仅汇总既有结果，没有新计算作业。下列数值保留各来源的定义，原 24 点 se-taylor-v1 的四结构×两方向算术平均、wide20 几何汇总与 360 点 Fourier 高阶指标不混用。

| 证据 | 关键数字与结论 | 来源 |
|---|---|---|
| CrI3 扰动窗口 | 旧小角度 long/short 为 66.39–348.2；5–20° 为 1.649–2.586。Gaussian/Bessel short=0.8428 [0.7706,0.8916]，long=1.076 [0.9861,1.183]；Gaussian 更光滑仅 short 有支持。窗口敏感不能单独归因浮点噪声。 | [experiments/cri3-wide-degrees-20261012-v1/results.md](/share/lws/projects/xdeeph/experiments/cri3-wide-degrees-20261012-v1/results.md) |
| 三 seed 平均 | CrI3 long DTR 比值0.7714–0.8779，高于独立噪声预期1/√3≈0.577；残差仍有共享成分或幅度不均，不能量化成“多数共享”的比例。NiBr2 long DTR比0.6919、short 0.6487；平均H的J13比值0.651078，对比各seed J均值0.649624，差+0.001454。平均未明显伤害本轮J，但不是等价性检验。 | [experiments/seed-ensemble-20261011-v1/results.md](/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1/results.md) |
| stage 内物理相关 | 44模型/checkpoint；DTR与J13误差 short rho=0.079 [-0.469,0.926]，long=0.111 [-0.556,0.406]，stage调整=0.106 [-0.306,0.366]；没有稳定关联证据。 | [experiments/dtr-physics-20261011-v1/results.md](/share/lws/projects/xdeeph/experiments/dtr-physics-20261011-v1/results.md) |
| hopping 与能量 | 第9阶及以上 hopping典型起伏/验证MAE：CrI3最大0.05522，NiBr2最大0.03849；NiBr2能量第3阶以上/低阶为0.50%–6.07%，不能都说成仅含一二阶。 | [experiments/smoothness-hopping-bands-20261014-v1/figure-notes.md](/share/lws/projects/xdeeph/experiments/smoothness-hopping-bands-20261014-v1/figure-notes.md) |
| 换结构/原子/平面 | 五位置 onsite高阶/MAE=1.298e-05–0.006009；hopping最大组=0.01164–0.05522。因此“约5%量级”成立，5%不是严格上界；新扫描最高5.228%。 | [experiments/smoothness-robustness-20261014-v1/figure-notes.md](/share/lws/projects/xdeeph/experiments/smoothness-robustness-20261014-v1/figure-notes.md) |
| 求导排名 | 52模型、360点，k=0–4均无底噪主导；基函数间/seed内离散比最大为CrI3 short/long 0.72/0.19、NiBr2 short/long 0.38/0.60，均低于预定2倍门槛，不能作可靠基函数排名。 | [experiments/smoothness-derivative-ranking-20261014-v1/figure-notes.md](/share/lws/projects/xdeeph/experiments/smoothness-derivative-ranking-20261014-v1/figure-notes.md) |
| 原24点基线 | 24/24完成；long对12/12配对改善MAE，但DTR仅7改善、5变差。最佳MAE：CrI3 short/long 8.049959e-5/4.743669e-5；NiBr2 short/long 5.942060e-5/2.967590e-5。没有普遍单调basis-size规律。 | [experiments/basis-size-comparison-20260929/results.md](/share/lws/projects/xdeeph/experiments/basis-size-comparison-20260929/results.md) |

这些证据支持继续分别报告预测误差、方向响应质量和J；DTR较小不保证J更准。样本、结构和seed覆盖有限，上述结论不推广为所有材料/物理量的定律。源文件全部保留。
