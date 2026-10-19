A/B/0 已完成；此版在 C/D 之前保存。

目前更可能存在结构或计算设置差异，但尚不能把差距主要归因于结构。证据 A 是平滑的共同缩放，B 仅部分 I–I 长程距离越界；D 因论文坐标未找到而无法作决定性检验。

|模型|磁结构|平移后MAE meV|s|缩放后MAE meV|
|---|---|---:|---:|---:|
|paper-xDeepH|radial|1.1658|1.0013599|1.0910|
|CrI3-G160-short-seed42|radial|5.5304|1.0105281|1.3674|
|CrI3-B16-short-seed42|radial|7.2789|1.0140597|1.1830|
|CrI3-G160-long-seed42|radial|4.4527|1.0085229|1.1287|
|CrI3-B16-long-seed42|radial|4.2513|1.0082130|1.0825|
|paper-xDeepH|fm|1.3195|1.0011719|1.1964|
|CrI3-G160-short-seed42|fm|6.4388|1.0123104|1.5829|
|CrI3-B16-short-seed42|fm|7.4456|1.0143513|1.4764|
|CrI3-G160-long-seed42|fm|4.7407|1.0090559|1.5169|
|CrI3-B16-long-seed42|fm|4.0907|1.0078635|1.0981|

A 的 edge20 口径：自身全路径带隙中点先对齐；再求全20带最佳L1平移或OLS。不能把 s 当作单条带宽缩放：跨越带隙的全局拟合也包含带隙改变。主结论以原始/平移MAE为准，OLS仅诊断形状。原报告能窗口径另列 A-summary.csv 的 original_DFT_window，不与 edge20 混用。

逐带和逐 k 分布见 A-by-band.csv、A-by-k.csv。模型对论文 xDeepH 的差仍为数 meV，OLS显著降低误差，且残差沿 k 平滑；因此按用户判读记为“更可能是结构或设置不同”，不是已排除模型共有系统误差。

|几何量|越界比例|最大越界|
|---|---:|---:|
|Cr-I/inner|0.000000%|0 Angstrom|
|Cr-I/outer|0.000000%|0 Angstrom|
|Cr-Cr/all|0.000000%|0 Angstrom|
|I-I/inner|5.263158%|0.12141965 Angstrom|
|I-I/outer|33.333333%|0.010373676 Angstrom|
|I-I/cross|0.000000%|0 Angstrom|
|Cr-I-Cr/inner|0.000000%|0 degree|
|Cr-I-Cr/outer|0.000000%|0 degree|

四模型 split 的实际训练几何覆盖相同，588记录/100唯一几何。Cr–I、Cr–Cr和桥角均在训练min/max；I–I 内侧5.263%、外侧33.333%越界，主要是截断附近的长距离。边集合拓扑可随曲率改变，边数差异另由原超胞校正规则处理。

下一步：只用 G160-long 径向，先 I 高度变体 Γ/Z pilot，再开展 ≤10 点 C；D 条件跳过。
