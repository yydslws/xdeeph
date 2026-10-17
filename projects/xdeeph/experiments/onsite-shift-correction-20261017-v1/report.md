Onsite 平移校正在 1/10 个模型上通过预设标准，未达到全模型通过。

主表使用原 validation split（NiBr2 100、CrI3 196），不含 test；CI 为 2000 次按结构配对 bootstrap。NiBr2 为原价带109–288 Huber J13/(-27) 定义；CrI3 为原全部占据带1–280、几何固定效应 OLS J1、meV 单位，不将旧 392 个 validate+test 结果当本轮 196 个 validation 点估计。

| 模型 | 校正 | J/DFT [95% CI] | 全矩阵 MAE (meV) | MAE/未校正 | onsite RMS (meV) | 过门槛 |
|---|---|---|---:|---:|---:|---|
| NiBr2-G96-long | uncorrected | 0.734818 [0.670246, 0.885694] | 0.0295005 | 1.000000 | 2.33741 | 否 |
| NiBr2-G96-long | full | 0.928205 [0.878186, 1.094297] | 0.0294445 | 0.998105 | 2.31667 | 是 |
| NiBr2-G96-long | without_magnetic | 0.772888 [0.726897, 0.911908] | 0.029496 | 0.999849 | 2.33406 | 否 |
| NiBr2-G96-long | without_bond | 0.927986 [0.877509, 1.094478] | 0.0294446 | 0.998107 | 2.31668 | 是 |
| NiBr2-G96-long | without_onsite | 0.906272 [0.842722, 1.064120] | 0.0294501 | 0.998293 | 2.32596 | 是 |
| NiBr2-G96-long | oracle | 1.022460 [1.009313, 1.048016] | 0.0293028 | 0.993300 | 0.98206 | 是 |
| NiBr2-G96-long-seed43 | uncorrected | 0.535983 [0.436481, 0.627806] | 0.0302168 | 1.000000 | 1.65324 | 否 |
| NiBr2-G96-long-seed43 | full | 0.728745 [0.634523, 0.820940] | 0.0301584 | 0.998069 | 1.61948 | 否 |
| NiBr2-G96-long-seed43 | without_magnetic | 0.547252 [0.455354, 0.647823] | 0.0302113 | 0.999820 | 1.64953 | 否 |
| NiBr2-G96-long-seed43 | without_bond | 0.728680 [0.634099, 0.821445] | 0.0301583 | 0.998066 | 1.6195 | 否 |
| NiBr2-G96-long-seed43 | without_onsite | 0.745498 [0.648567, 0.845711] | 0.0301651 | 0.998289 | 1.63339 | 否 |
| NiBr2-G96-long-seed43 | oracle | 0.978531 [0.964929, 0.994881] | 0.0300037 | 0.992950 | 1.02075 | 是 |
| NiBr2-G96-long-seed44 | uncorrected | 0.658160 [0.594909, 0.810655] | 0.0297649 | 1.000000 | 2.5841 | 否 |
| NiBr2-G96-long-seed44 | full | 0.863583 [0.799173, 1.014013] | 0.0297028 | 0.997915 | 2.56511 | 否 |
| NiBr2-G96-long-seed44 | without_magnetic | 0.741045 [0.665137, 0.901803] | 0.02975 | 0.999502 | 2.57934 | 否 |
| NiBr2-G96-long-seed44 | without_bond | 0.863265 [0.798964, 1.013435] | 0.0297028 | 0.997914 | 2.5651 | 否 |
| NiBr2-G96-long-seed44 | without_onsite | 0.826433 [0.762130, 0.982506] | 0.0297168 | 0.998387 | 2.58062 | 否 |
| NiBr2-G96-long-seed44 | oracle | 1.003601 [0.992398, 1.022968] | 0.0295556 | 0.992971 | 0.981283 | 是 |
| NiBr2-G160-long | uncorrected | 0.714012 [0.637099, 0.861518] | 0.0289396 | 1.000000 | 2.16982 | 否 |
| NiBr2-G160-long | full | 0.880424 [0.806001, 1.034964] | 0.0288835 | 0.998060 | 2.14635 | 否 |
| NiBr2-G160-long | without_magnetic | 0.695222 [0.619676, 0.845719] | 0.0289362 | 0.999880 | 2.1644 | 否 |
| NiBr2-G160-long | without_bond | 0.880090 [0.806438, 1.035677] | 0.0288836 | 0.998063 | 2.14641 | 否 |
| NiBr2-G160-long | without_onsite | 0.911969 [0.832513, 1.063586] | 0.0288903 | 0.998294 | 2.15938 | 是 |
| NiBr2-G160-long | oracle | 1.041756 [1.023592, 1.069061] | 0.0287326 | 0.992846 | 1.00611 | 是 |
| NiBr2-B16-long | uncorrected | 0.723749 [0.657981, 0.872931] | 0.0288086 | 1.000000 | 2.30906 | 否 |
| NiBr2-B16-long | full | 0.879417 [0.808274, 1.032156] | 0.0287472 | 0.997868 | 2.28398 | 否 |
| NiBr2-B16-long | without_magnetic | 0.717257 [0.648918, 0.866392] | 0.0288031 | 0.999809 | 2.29227 | 否 |
| NiBr2-B16-long | without_bond | 0.879342 [0.808877, 1.032569] | 0.0287473 | 0.997869 | 2.284 | 否 |
| NiBr2-B16-long | without_onsite | 0.904966 [0.827388, 1.055093] | 0.0287567 | 0.998196 | 2.29702 | 是 |
| NiBr2-B16-long | oracle | 1.038009 [1.015368, 1.060333] | 0.0286001 | 0.992762 | 0.986144 | 是 |
| NiBr2-B20-long | uncorrected | 0.684871 [0.639695, 0.798057] | 0.0282406 | 1.000000 | 2.09146 | 否 |
| NiBr2-B20-long | full | 0.886613 [0.838628, 1.008684] | 0.0281754 | 0.997693 | 2.06281 | 否 |
| NiBr2-B20-long | without_magnetic | 0.743031 [0.697063, 0.858983] | 0.028233 | 0.999731 | 2.08703 | 否 |
| NiBr2-B20-long | without_bond | 0.886462 [0.838235, 1.008784] | 0.0281754 | 0.997693 | 2.0628 | 否 |
| NiBr2-B20-long | without_onsite | 0.840113 [0.792900, 0.960997] | 0.0281842 | 0.998004 | 2.07454 | 否 |
| NiBr2-B20-long | oracle | 1.006994 [0.996154, 1.027683] | 0.0280452 | 0.993083 | 0.99846 | 是 |
| CrI3-G160-short-seed42 | uncorrected | 5.980985 [4.219261, 12.180127] | 0.0782815 | 1.000000 | 1.24442 | 否 |
| CrI3-G160-short-seed42 | full | 5.943334 [4.194191, 12.151377] | 0.0782731 | 0.999892 | 1.23877 | 否 |
| CrI3-G160-short-seed42 | without_magnetic | 5.942394 [4.176579, 12.110322] | 0.0782753 | 0.999920 | 1.23877 | 否 |
| CrI3-G160-short-seed42 | without_bond | 5.971863 [4.214667, 12.191356] | 0.0782737 | 0.999901 | 1.23915 | 否 |
| CrI3-G160-short-seed42 | without_onsite | 5.879241 [4.150890, 11.971003] | 0.0782642 | 0.999779 | 1.23046 | 否 |
| CrI3-G160-short-seed42 | oracle | 2.660825 [1.790971, 4.983947] | 0.077864 | 0.994667 | 0.96249 | 是 |
| CrI3-G160-long-seed42 | uncorrected | 5.323719 [3.793065, 10.934436] | 0.0452203 | 1.000000 | 0.891484 | 否 |
| CrI3-G160-long-seed42 | full | 5.176515 [3.693941, 10.615541] | 0.0452131 | 0.999840 | 0.885619 | 否 |
| CrI3-G160-long-seed42 | without_magnetic | 5.329126 [3.795347, 10.949485] | 0.0452173 | 0.999934 | 0.889206 | 否 |
| CrI3-G160-long-seed42 | without_bond | 5.176134 [3.690792, 10.612993] | 0.045214 | 0.999861 | 0.886323 | 否 |
| CrI3-G160-long-seed42 | without_onsite | 5.162163 [3.683481, 10.594230] | 0.0452133 | 0.999845 | 0.885765 | 否 |
| CrI3-G160-long-seed42 | oracle | 2.308887 [1.825906, 4.093965] | 0.0448677 | 0.992202 | 0.649565 | 是 |
| CrI3-B16-short-seed42 | uncorrected | 7.179755 [4.961620, 15.152428] | 0.0777919 | 1.000000 | 1.28773 | 否 |
| CrI3-B16-short-seed42 | full | 7.161987 [4.937365, 15.170986] | 0.0777669 | 0.999678 | 1.26677 | 否 |
| CrI3-B16-short-seed42 | without_magnetic | 7.098485 [4.877522, 15.028895] | 0.0777872 | 0.999940 | 1.28394 | 否 |
| CrI3-B16-short-seed42 | without_bond | 7.203625 [4.965725, 15.256494] | 0.0777671 | 0.999682 | 1.26699 | 否 |
| CrI3-B16-short-seed42 | without_onsite | 7.146796 [4.922686, 15.131112] | 0.0777677 | 0.999689 | 1.2677 | 否 |
| CrI3-B16-short-seed42 | oracle | 3.192969 [2.243115, 6.437774] | 0.0773415 | 0.994211 | 0.956016 | 是 |
| CrI3-B16-long-seed42 | uncorrected | 7.503553 [5.246954, 15.729427] | 0.0454523 | 1.000000 | 1.09787 | 否 |
| CrI3-B16-long-seed42 | full | 7.383862 [5.172524, 15.461470] | 0.0454475 | 0.999894 | 1.09218 | 否 |
| CrI3-B16-long-seed42 | without_magnetic | 7.512022 [5.252743, 15.747747] | 0.045451 | 0.999973 | 1.0957 | 否 |
| CrI3-B16-long-seed42 | without_bond | 7.371089 [5.164477, 15.434656] | 0.0454474 | 0.999892 | 1.09214 | 否 |
| CrI3-B16-long-seed42 | without_onsite | 7.370438 [5.164852, 15.436348] | 0.0454478 | 0.999902 | 1.09248 | 否 |
| CrI3-B16-long-seed42 | oracle | 3.116974 [2.374319, 5.831322] | 0.0450216 | 0.990525 | 0.742791 | 是 |

预设标准：NiBr2 J13/DFT ≥0.9 且 MAE ≤未校正的1.05倍；CrI3 比值超额至少消除50%。oracle 直接使用该结构 DFT 标量平移，仅作为对照。报告的 full 按训练内五折 MSE 在 ridge、RBF kernel ridge、两层64宽 MLP 中选择，validation 不参与算法或超参数选择。

NiBr2 的 full 校正均改善 J，但仅 G96-long seed42 达标：J/DFT 从 0.734818 升至 0.928205，MAE 为未校正的 0.998105 倍。其余五个模型校正后比值为 0.728745–0.886613。CrI3 的 full 仅消除原超额的 0.29%–3.40%，四模型均未达 50%；oracle 可消除 64.51%–69.73%，四模型的点估计均达标。NiBr2 oracle 的比值为 0.978531–1.041756。

δ 的嵌套结构 CV R²：NiBr2 的 Br p 为 0.464–0.711，Ni d 为 0.060–0.188；CrI3 的 I p/s 仅 0.004–0.019，Cr d 为 0.012–0.171。移除磁性邻居组明显削弱 NiBr2 的校正；移除成键组几乎不变。移除 onsite 组对不同模型影响不一，部分消融的 validation 比值超过 full，但不能据此事后替换训练内选定的 full 校正器。

| 模型 | 特征 | 类别 | 所选算法 | 嵌套结构 CV R² |
|---|---|---|---|---:|
| NiBr2-G96-long | full | Br_p | ridge | 0.667786 |
| NiBr2-G96-long | full | Ni_d | krr | 0.113505 |
| NiBr2-G96-long | without_magnetic | Br_p | ridge | 0.061423 |
| NiBr2-G96-long | without_magnetic | Ni_d | krr | -0.000505 |
| NiBr2-G96-long | without_bond | Br_p | ridge | 0.667382 |
| NiBr2-G96-long | without_bond | Ni_d | krr | 0.113505 |
| NiBr2-G96-long | without_onsite | Br_p | ridge | 0.616027 |
| NiBr2-G96-long | without_onsite | Ni_d | krr | 0.083364 |
| NiBr2-G96-long-seed43 | full | Br_p | krr | 0.464054 |
| NiBr2-G96-long-seed43 | full | Ni_d | krr | 0.104139 |
| NiBr2-G96-long-seed43 | without_magnetic | Br_p | krr | 0.059620 |
| NiBr2-G96-long-seed43 | without_magnetic | Ni_d | krr | -0.005497 |
| NiBr2-G96-long-seed43 | without_bond | Br_p | krr | 0.461018 |
| NiBr2-G96-long-seed43 | without_bond | Ni_d | krr | 0.104139 |
| NiBr2-G96-long-seed43 | without_onsite | Br_p | ridge | 0.395260 |
| NiBr2-G96-long-seed43 | without_onsite | Ni_d | krr | 0.100426 |
| NiBr2-G96-long-seed44 | full | Br_p | ridge | 0.711493 |
| NiBr2-G96-long-seed44 | full | Ni_d | krr | 0.059914 |
| NiBr2-G96-long-seed44 | without_magnetic | Br_p | ridge | 0.174209 |
| NiBr2-G96-long-seed44 | without_magnetic | Ni_d | krr | 0.005133 |
| NiBr2-G96-long-seed44 | without_bond | Br_p | ridge | 0.711131 |
| NiBr2-G96-long-seed44 | without_bond | Ni_d | krr | 0.059914 |
| NiBr2-G96-long-seed44 | without_onsite | Br_p | ridge | 0.560272 |
| NiBr2-G96-long-seed44 | without_onsite | Ni_d | krr | 0.044593 |
| NiBr2-G160-long | full | Br_p | krr | 0.629744 |
| NiBr2-G160-long | full | Ni_d | krr | 0.086943 |
| NiBr2-G160-long | without_magnetic | Br_p | krr | 0.078165 |
| NiBr2-G160-long | without_magnetic | Ni_d | ridge | -0.012720 |
| NiBr2-G160-long | without_bond | Br_p | krr | 0.627145 |
| NiBr2-G160-long | without_bond | Ni_d | krr | 0.086943 |
| NiBr2-G160-long | without_onsite | Br_p | ridge | 0.539693 |
| NiBr2-G160-long | without_onsite | Ni_d | krr | 0.088665 |
| NiBr2-B16-long | full | Br_p | krr | 0.588547 |
| NiBr2-B16-long | full | Ni_d | krr | 0.171984 |
| NiBr2-B16-long | without_magnetic | Br_p | krr | 0.081792 |
| NiBr2-B16-long | without_magnetic | Ni_d | ridge | -0.002826 |
| NiBr2-B16-long | without_bond | Br_p | krr | 0.587401 |
| NiBr2-B16-long | without_bond | Ni_d | krr | 0.171984 |
| NiBr2-B16-long | without_onsite | Br_p | ridge | 0.505370 |
| NiBr2-B16-long | without_onsite | Ni_d | krr | 0.108526 |
| NiBr2-B20-long | full | Br_p | ridge | 0.687288 |
| NiBr2-B20-long | full | Ni_d | krr | 0.188135 |
| NiBr2-B20-long | without_magnetic | Br_p | krr | 0.138992 |
| NiBr2-B20-long | without_magnetic | Ni_d | krr | -0.000112 |
| NiBr2-B20-long | without_bond | Br_p | ridge | 0.687194 |
| NiBr2-B20-long | without_bond | Ni_d | krr | 0.188135 |
| NiBr2-B20-long | without_onsite | Br_p | ridge | 0.569417 |
| NiBr2-B20-long | without_onsite | Ni_d | krr | 0.142001 |
| CrI3-G160-short-seed42 | full | Cr_d | krr | 0.162353 |
| CrI3-G160-short-seed42 | full | I_p | ridge | 0.012036 |
| CrI3-G160-short-seed42 | full | I_s | ridge | 0.012701 |
| CrI3-G160-short-seed42 | without_magnetic | Cr_d | mlp | 0.207450 |
| CrI3-G160-short-seed42 | without_magnetic | I_p | krr | 0.015663 |
| CrI3-G160-short-seed42 | without_magnetic | I_s | krr | 0.012225 |
| CrI3-G160-short-seed42 | without_bond | Cr_d | krr | 0.162353 |
| CrI3-G160-short-seed42 | without_bond | I_p | ridge | -0.000899 |
| CrI3-G160-short-seed42 | without_bond | I_s | ridge | 0.010963 |
| CrI3-G160-short-seed42 | without_onsite | Cr_d | krr | 0.052426 |
| CrI3-G160-short-seed42 | without_onsite | I_p | ridge | 0.001424 |
| CrI3-G160-short-seed42 | without_onsite | I_s | ridge | 0.003278 |
| CrI3-G160-long-seed42 | full | Cr_d | krr | 0.025118 |
| CrI3-G160-long-seed42 | full | I_p | ridge | 0.018779 |
| CrI3-G160-long-seed42 | full | I_s | ridge | 0.019361 |
| CrI3-G160-long-seed42 | without_magnetic | Cr_d | ridge | -0.004736 |
| CrI3-G160-long-seed42 | without_magnetic | I_p | krr | 0.006071 |
| CrI3-G160-long-seed42 | without_magnetic | I_s | krr | 0.011417 |
| CrI3-G160-long-seed42 | without_bond | Cr_d | krr | 0.025118 |
| CrI3-G160-long-seed42 | without_bond | I_p | ridge | 0.016576 |
| CrI3-G160-long-seed42 | without_bond | I_s | ridge | 0.016520 |
| CrI3-G160-long-seed42 | without_onsite | Cr_d | krr | 0.020162 |
| CrI3-G160-long-seed42 | without_onsite | I_p | ridge | 0.019643 |
| CrI3-G160-long-seed42 | without_onsite | I_s | ridge | 0.020458 |
| CrI3-B16-short-seed42 | full | Cr_d | krr | 0.170599 |
| CrI3-B16-short-seed42 | full | I_p | ridge | 0.007843 |
| CrI3-B16-short-seed42 | full | I_s | ridge | 0.006768 |
| CrI3-B16-short-seed42 | without_magnetic | Cr_d | krr | -3.191523 |
| CrI3-B16-short-seed42 | without_magnetic | I_p | krr | 0.009597 |
| CrI3-B16-short-seed42 | without_magnetic | I_s | krr | 0.004809 |
| CrI3-B16-short-seed42 | without_bond | Cr_d | krr | 0.170599 |
| CrI3-B16-short-seed42 | without_bond | I_p | ridge | 0.007194 |
| CrI3-B16-short-seed42 | without_bond | I_s | ridge | 0.006376 |
| CrI3-B16-short-seed42 | without_onsite | Cr_d | krr | 0.155828 |
| CrI3-B16-short-seed42 | without_onsite | I_p | ridge | 0.008029 |
| CrI3-B16-short-seed42 | without_onsite | I_s | ridge | 0.006910 |
| CrI3-B16-long-seed42 | full | Cr_d | krr | 0.012247 |
| CrI3-B16-long-seed42 | full | I_p | ridge | 0.004654 |
| CrI3-B16-long-seed42 | full | I_s | ridge | 0.004292 |
| CrI3-B16-long-seed42 | without_magnetic | Cr_d | ridge | -0.004924 |
| CrI3-B16-long-seed42 | without_magnetic | I_p | ridge | -0.001935 |
| CrI3-B16-long-seed42 | without_magnetic | I_s | ridge | -0.001683 |
| CrI3-B16-long-seed42 | without_bond | Cr_d | krr | 0.012247 |
| CrI3-B16-long-seed42 | without_bond | I_p | ridge | 0.004816 |
| CrI3-B16-long-seed42 | without_bond | I_s | ridge | 0.004607 |
| CrI3-B16-long-seed42 | without_onsite | Cr_d | krr | 0.005768 |
| CrI3-B16-long-seed42 | without_onsite | I_p | ridge | 0.005298 |
| CrI3-B16-long-seed42 | without_onsite | I_s | ridge | 0.004633 |

特征消融分别删除 magnetic、bond、onsite 组，均重新在训练结构内选择超参数；各算法训练内 MSE 与嵌套 R² 保存于每模型 learning/learning.json。onsite gap 为每结构对应 onsite 块残差 RMS 的跨结构 RMS。门槛严格按预注册的点估计判断；CrI3 的 bootstrap DFT 分母存在跨零抽样，百分位比值区间需谨慎解释，不额外以此改变预设门槛。

能带窗口在生成本轮新验证结果前明确：CrI3 背景中的旧 J1/DFT 约5–7倍来自全部占据带1–280；旧价带113–280比值约11–17倍，二者不能混用。主判据因此使用原全部占据带；每结构 energies_valence 保留价带七种能量作为辅助数据，本轮不额外对其 bootstrap。

复核：本目录已有完整实验产物，本次复用并核验，未重复推理。20结构 pilot 的 J 绝对差为 5.12e-15（门槛1e-8）；结束核验 2674 个受保护输入均未改变。原始 H 每模型保留一个结构，共10个审计样本；目录约 0.329 GiB。判读修正与原报告快照位于 control/review-20261017/；修正只移除未预注册的 bootstrap 分母跨零否决规则，未改变数值结果或预设标准。
