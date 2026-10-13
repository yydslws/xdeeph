磁矩稍微转动时，模型给出的哈密顿量应当平稳变化；预测精度高不自动保证响应光滑。这次沿一个完整大圆每度采样，用频谱区分主要响应和细小的高阶变化，不再把某个傅里叶截断阶数之后的一切都叫随机毛刺。原生单位已从 v1 错误的 meV 改正为 eV：哈密顿量和谐波幅度统一换成 meV，验证 MAE 用 μeV；原始 onsite 小块及 v1 文件都保持原样。

图(a)横轴沿用v1最大变化分量，纵轴从与横轴平均轨迹绝对相关系数小于0.3的分量里选变化幅度最大者，四模型共同选取，减去各自均值并用等比例坐标。图(b)对每个矩阵元实部和虚部分别做360点离散傅里叶变换：1至179阶幅度=2|傅里叶系数|/360，180阶幅度=|系数|/360；取每模型总变化均方根排前一半的分量，画幅度中位数及25%–75%带。水平点线为各模型验证MAE换成meV的参照。120–180阶幅度的合并中位数作为经验数值噪声底；灰带为各模型该频段四分位带的包络，它只是高频代理，未通过独立重复推理校准。图(c)每格用该复数元素9至180阶功率之和开根，除以该元素全部非零阶总变化均方根；实部虚部功率相加，含180阶的正确Nyquist权重，零变化格留空；没有跨矩阵元取范数。表中相对幅度按每个实/虚分量自己的变化均方根归一后取中位数；“最低阶数”要求从该阶直到180阶都低于1e−6，避免偶然接近零的一阶导致误判，同时CSV保留第一次穿越。图(d)保持v1大小扫描与元素选择，仅纠正单位；训练磁矩大小几乎不变（CrI3约3.30–3.60 μB，NiBr2约1.379–1.388 μB）。训练范围外是模型外推，没有DFT数据对照，不能当作光滑性结论，只说明模型没有学过大小变化。

能看出什么：高阶幅度相对MAE很小，但高阶谐波可以是光滑函数的真实组成，不能直接等同于随机噪声。下面给出具体幅度和配对比值；只在高于各自经验噪声底10倍、连续3阶出现至少2倍差异时，描述为“开始分开”，这是报告规则，不是统计显著性检验。

这张图只看被转动原子自己的 onsite 块。之前的分析发现，长训练多出来的粗糙相对于响应主要在远处的跃迁矩阵元，这张图没有覆盖那部分，因此不能据此否定或替代全哈密顿量的结论。

CrI3 (a)：{"first": {"row": 3, "column": 17, "component": "real", "label": "实部 H[p1(m=-1)↑, p1(m=-1)↓]"}, "second": {"row": 3, "column": 17, "component": "imaginary", "label": "虚部 H[p1(m=-1)↑, p1(m=-1)↓]"}, "correlation": -0.00043695847333981644, "fallback": false, "rule": "first unchanged from v1; second highest four-model mean RMS among abs(correlation of mean centered trajectories)<0.3", "models": ["CrI3-G160-short-seed42", "CrI3-B16-short-seed42", "CrI3-G160-long-seed42", "CrI3-B16-long-seed42"]}

CrI3-B16-long-seed42：MAE 47.5274 μeV；9阶及以上逐分量RMS中位数 0.00423406 μeV、90%分位 0.0259974 μeV；经验数值底 1.79452e-12 μeV；相对幅度持续低于1e−6的最低阶 10。

CrI3-B16-short-seed42：MAE 81.3112 μeV；9阶及以上逐分量RMS中位数 0.00359725 μeV、90%分位 0.0238015 μeV；经验数值底 1.65386e-12 μeV；相对幅度持续低于1e−6的最低阶 10。

CrI3-G160-long-seed42：MAE 47.4367 μeV；9阶及以上逐分量RMS中位数 0.00501438 μeV、90%分位 0.0351596 μeV；经验数值底 1.57272e-12 μeV；相对幅度持续低于1e−6的最低阶 10。

CrI3-G160-short-seed42：MAE 81.8137 μeV；9阶及以上逐分量RMS中位数 0.0113025 μeV、90%分位 0.0601595 μeV；经验数值底 1.43037e-12 μeV；相对幅度持续低于1e−6的最低阶 11。

NiBr2 (a)：{"first": {"row": 12, "column": 26, "component": "real", "label": "实部 H[d1(m=1)↑, d1(m=1)↓]"}, "second": {"row": 12, "column": 12, "component": "real", "label": "实部 H[d1(m=1)↑, d1(m=1)↑]"}, "correlation": 0.000654181199723541, "fallback": false, "rule": "first unchanged from v1; second highest four-model mean RMS among abs(correlation of mean centered trajectories)<0.3", "models": ["NiBr2-G160-short", "NiBr2-B20-short", "NiBr2-G160-long", "NiBr2-B16-long"]}

NiBr2-G160-short：MAE 66.8169 μeV；9阶及以上逐分量RMS中位数 0.000339847 μeV、90%分位 0.00251198 μeV；经验数值底 1.04143e-12 μeV；相对幅度持续低于1e−6的最低阶 10。

NiBr2-B20-short：MAE 75.0645 μeV；9阶及以上逐分量RMS中位数 0.000208455 μeV、90%分位 0.00144208 μeV；经验数值底 1.00355e-12 μeV；相对幅度持续低于1e−6的最低阶 10。

NiBr2-G160-long：MAE 30.3868 μeV；9阶及以上逐分量RMS中位数 0.00768247 μeV、90%分位 0.10675 μeV；经验数值底 6.03657e-13 μeV；相对幅度持续低于1e−6的最低阶 12。

NiBr2-B16-long：MAE 30.29 μeV；9阶及以上逐分量RMS中位数 0.011419 μeV、90%分位 0.125842 μeV；经验数值底 5.49673e-13 μeV；相对幅度持续低于1e−6的最低阶 13。

{"material": "CrI3", "comparison": "Gaussian long/short", "numerator": "CrI3-G160-long-seed42", "denominator": "CrI3-G160-short-seed42", "first_3_consecutive_factor2_above10floor": 18, "ratio_at_first": 0.437609616089678, "ratios_at_5_10_20": {"5": 0.6421194190549683, "10": 0.5178516568537842, "20": 0.48324974203007204}}

{"material": "CrI3", "comparison": "Bessel long/short", "numerator": "CrI3-B16-long-seed42", "denominator": "CrI3-B16-short-seed42", "first_3_consecutive_factor2_above10floor": 13, "ratio_at_first": 2.7128175175930633, "ratios_at_5_10_20": {"5": 0.5415134526866331, "10": 1.6968999202795103, "20": 11.55893384900679}}

{"material": "CrI3", "comparison": "short Gaussian/Bessel", "numerator": "CrI3-G160-short-seed42", "denominator": "CrI3-B16-short-seed42", "first_3_consecutive_factor2_above10floor": 6, "ratio_at_first": 10.53468206379273, "ratios_at_5_10_20": {"5": 1.25908430370442, "10": 7.501390833761769, "20": 46.75191876588507}}

{"material": "CrI3", "comparison": "long Gaussian/Bessel", "numerator": "CrI3-G160-long-seed42", "denominator": "CrI3-B16-long-seed42", "first_3_consecutive_factor2_above10floor": null, "ratio_at_first": null, "ratios_at_5_10_20": {"5": 1.4930053494049942, "10": 2.289237936513932, "20": 1.9545792871689591}}

{"material": "NiBr2", "comparison": "Gaussian long/short", "numerator": "NiBr2-G160-long", "denominator": "NiBr2-G160-short", "first_3_consecutive_factor2_above10floor": 4, "ratio_at_first": 2.321683333333441, "ratios_at_5_10_20": {"5": 2.2553750981043916, "10": 57.11528692519656, "20": 17956.845880350622}}

{"material": "NiBr2", "comparison": "Bessel long/short", "numerator": "NiBr2-B16-long", "denominator": "NiBr2-B20-short", "first_3_consecutive_factor2_above10floor": 3, "ratio_at_first": 2.0324533914311216, "ratios_at_5_10_20": {"5": 4.365073656580546, "10": 129.5291754665481, "20": 17238.867229803527}}

{"material": "NiBr2", "comparison": "short Gaussian/Bessel", "numerator": "NiBr2-G160-short", "denominator": "NiBr2-B20-short", "first_3_consecutive_factor2_above10floor": null, "ratio_at_first": null, "ratios_at_5_10_20": {"5": 1.6136436776423788, "10": 1.4560425968597568, "20": 0.7408848026701932}}

{"material": "NiBr2", "comparison": "long Gaussian/Bessel", "numerator": "NiBr2-G160-long", "denominator": "NiBr2-B16-long", "first_3_consecutive_factor2_above10floor": null, "ratio_at_first": null, "ratios_at_5_10_20": {"5": 0.8337480771445159, "10": 0.6420352047746232, "20": 0.7717417878619087}}

补充比较口径：NiBr2 主图的 Bessel 短训练为20个基函数，长训练为16个基函数，因为它们分别与同训练长度的Gaussian最接近验证MAE。该Bessel long/short对比混合了basis变化，不能解释为固定basis的纯训练长度效应。固定basis的long/short比值已另存 spectrum-ratios-v2.csv。CrI3主图的Gaussian及Bessel各自short/long保持相同basis。
