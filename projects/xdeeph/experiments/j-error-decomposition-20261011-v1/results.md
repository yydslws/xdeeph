DFT 的 J 在固定价带下拟合很稳：95% 区间 [-0.095319, -0.093113]，相对半宽 1.17%；但换价带前移10条会变33.75%，没通过事先定的“所有设置±10%”标准。
复用的一阶敏感度算的是1–288条占据态，精确J算109–288条价带；对已核实的G96 short/long，它分别高估价带J误差约46%/58%，不能当作精确归因。
这份占据态一阶拆解的主要位置/轨道箱分别是 Ni_onsite_valence, Br_onsite, Ni_onsite_semicore_touch / Ni_3d + Ni_3d, Br_p + Br_p, Ni_semicore_p + Ni_semicore_p；自旋相关与无关的大小见下表，不能据此硬归因精确价带J。
CrI3 可读训练图没有S，原始DFT来源尚未查实，当前不能补算J；不能把“没有找到”写成“确定没有”。

固定口径：训练300结构，方向cos两个特征和截距，J13=-第一特征系数/27；价带109–288，16个等权k点，Huber δ=1.345、OLS残差MAD定标。区间为结构bootstrap 2000次，seed=20261011，模型/DFT共用抽样。单位沿旧结果为原始能量单位（推断eV）。

| 设置 | 结构数 | 价带 | DFT J13 | 相对基线变化 |
|---|---|---|---|---|
| baseline_Huber | 300 | 109–288 | -0.0941668 | -0.00% |
| OLS | 300 | 109–288 | -0.0941564 | -0.01% |
| Huber_threshold_x0.5 | 300 | 109–288 | -0.0943320 | +0.18% |
| Huber_threshold_x2 | 300 | 109–288 | -0.0941690 | +0.00% |
| drop_DFT_audit_outliers | 293 | 109–288 | -0.0936853 | -0.51% |
| valence_shift_-10 | 300 | 99–278 | -0.1259485 | +33.75% |
| valence_shift_+10 | 300 | 119–298 | -0.1000522 | +6.25% |

OLS、Huber阈值及去7个训练离群点的变化均≤0.52%；向后移10条变化+6.25%，向前移10条变化+33.75%。移动窗口已改变带能定义（前移混入较低带，后移含未占据带），不是原窗口J的抽样噪声。因此固定109–288定义下模型欠估远大于DFT拟合波动，但按先定标准不能泛化为不依赖价带定义的真实交换常数。

| 模型 | 模型/DFT | 配对95%区间 |
|---|---|---|
| NiBr2-G96-short | -0.0387 | [-0.0810, -0.0010] |
| NiBr2-G96-long | 0.7241 | [0.7027, 0.7480] |
| NiBr2-G160-long | 0.6835 | [0.6583, 0.7097] |
| NiBr2-B16-long | 0.6690 | [0.6477, 0.6920] |
| NiBr2-B20-long | 0.7040 | [0.6894, 0.7206] |
| NiBr2-G96-long-seed43 | 0.5543 | [0.5190, 0.5917] |
| NiBr2-G96-long-seed44 | 0.6704 | [0.6472, 0.6950] |

G96 short 本口径为负的小值，背景约0.2不能直接移植到本口径。完整16正式/seed模型及54旧mechanism checkpoint的区间分别在 formal-paired-bootstrap-J13.csv 和 bootstrap-J13.csv。

| 模型 | 精确价带J误差 | 一阶和 | 一阶/精确 |
|---|---|---|---|
| NiBr2-G96-long-seed43 | 0.041968 | 0.069192 | 1.649 |
| NiBr2-G96-long-seed44 | 0.031033 | 0.048256 | 1.555 |
| NiBr2-G96-short | 0.097809 | 0.142341 | 1.455 |
| NiBr2-G96-long | 0.025980 | 0.040995 | 1.578 |

54个旧mechanism点的一阶/精确范围约−39.3到17.5；分母接近零时比值会放大，不能解读为解释率。更关键的是敏感度窗口不同，个别checkpoint甚至符号相反。共享Huber回归分箱的代数闭合不等于一阶近似与真实价带误差闭合。

![一阶与精确误差](first-order-vs-exact.png)

position 分箱（按跨模型贡献绝对值总和选前5；完整所有箱在CSV；正值表示模型J往更不负的方向偏）：

| 模型 | 分箱 | J误差贡献 | 结构bootstrap95%区间 |
|---|---|---|---|
| G96-short | Br-Br_hopping_MIC_shell2 | +0.000039 | [+0.000035, +0.000044] |
| G96-short | Br-Ni_hopping_MIC_shell0 | +0.000611 | [+0.000533, +0.000687] |
| G96-short | Br_onsite | +0.097663 | [+0.095459, +0.100059] |
| G96-short | Ni_onsite_semicore_touch | +0.015349 | [+0.003027, +0.023154] |
| G96-short | Ni_onsite_valence | +0.028737 | [+0.025911, +0.031681] |
| G96-long | Br-Br_hopping_MIC_shell2 | +0.000012 | [+0.000011, +0.000013] |
| G96-long | Br-Ni_hopping_MIC_shell0 | -0.000023 | [-0.000044, -0.000003] |
| G96-long | Br_onsite | +0.001233 | [+0.000607, +0.001862] |
| G96-long | Ni_onsite_semicore_touch | +0.015635 | [+0.012491, +0.018928] |
| G96-long | Ni_onsite_valence | +0.024140 | [+0.022175, +0.026156] |
| G96-long-seed43 | Br-Br_hopping_MIC_shell2 | +0.000010 | [+0.000008, +0.000012] |
| G96-long-seed43 | Br-Ni_hopping_MIC_shell0 | +0.000029 | [+0.000008, +0.000050] |
| G96-long-seed43 | Br_onsite | +0.019057 | [+0.016997, +0.021097] |
| G96-long-seed43 | Ni_onsite_semicore_touch | +0.021842 | [+0.018427, +0.025445] |
| G96-long-seed43 | Ni_onsite_valence | +0.028245 | [+0.025080, +0.031027] |
| G96-long-seed44 | Br-Br_hopping_MIC_shell2 | +0.000010 | [+0.000007, +0.000012] |
| G96-long-seed44 | Br-Ni_hopping_MIC_shell0 | -0.000030 | [-0.000050, -0.000009] |
| G96-long-seed44 | Br_onsite | +0.009843 | [+0.008885, +0.011030] |
| G96-long-seed44 | Ni_onsite_semicore_touch | +0.015700 | [+0.011928, +0.018892] |
| G96-long-seed44 | Ni_onsite_valence | +0.022734 | [+0.020831, +0.024812] |
| G160-long | Br-Br_hopping_MIC_shell2 | +0.000006 | [+0.000004, +0.000007] |
| G160-long | Br-Ni_hopping_MIC_shell0 | +0.000015 | [-0.000003, +0.000031] |
| G160-long | Br_onsite | +0.002997 | [+0.001137, +0.004833] |
| G160-long | Ni_onsite_semicore_touch | +0.016605 | [+0.013281, +0.019627] |
| G160-long | Ni_onsite_valence | +0.026788 | [+0.024241, +0.029171] |
| B16-long | Br-Br_hopping_MIC_shell2 | +0.000001 | [-0.000000, +0.000002] |
| B16-long | Br-Ni_hopping_MIC_shell0 | +0.000017 | [-0.000001, +0.000034] |
| B16-long | Br_onsite | +0.008982 | [+0.006584, +0.011291] |
| B16-long | Ni_onsite_semicore_touch | +0.012909 | [+0.010669, +0.014952] |
| B16-long | Ni_onsite_valence | +0.023839 | [+0.022063, +0.025451] |
| B20-long | Br-Br_hopping_MIC_shell2 | -0.000002 | [-0.000004, -0.000000] |
| B20-long | Br-Ni_hopping_MIC_shell0 | -0.000030 | [-0.000051, -0.000008] |
| B20-long | Br_onsite | +0.010938 | [+0.010224, +0.011689] |
| B20-long | Ni_onsite_semicore_touch | +0.015193 | [+0.013001, +0.017373] |
| B20-long | Ni_onsite_valence | +0.019058 | [+0.017740, +0.020314] |

![position](position-contributions.png)

orbital 分箱（按跨模型贡献绝对值总和选前5；完整所有箱在CSV；正值表示模型J往更不负的方向偏）：

| 模型 | 分箱 | J误差贡献 | 结构bootstrap95%区间 |
|---|---|---|---|
| G96-short | Br_p + Br_p | +0.066874 | [+0.065416, +0.068451] |
| G96-short | Br_s + Br_s | +0.030332 | [+0.029599, +0.031153] |
| G96-short | Ni_3d + Ni_3d | +0.027837 | [+0.025041, +0.030762] |
| G96-short | Ni_semicore_p + Ni_semicore_p | +0.012438 | [+0.004215, +0.017697] |
| G96-short | Ni_semicore_s + Ni_semicore_s | +0.002880 | [-0.001221, +0.005463] |
| G96-long | Br_p + Br_p | +0.001232 | [+0.000813, +0.001653] |
| G96-long | Br_s + Br_s | -0.000101 | [-0.000302, +0.000099] |
| G96-long | Ni_3d + Ni_3d | +0.023277 | [+0.021340, +0.025284] |
| G96-long | Ni_semicore_p + Ni_semicore_p | +0.012204 | [+0.010023, +0.014451] |
| G96-long | Ni_semicore_s + Ni_semicore_s | +0.003421 | [+0.002464, +0.004528] |
| G96-long-seed43 | Br_p + Br_p | +0.013371 | [+0.011966, +0.014768] |
| G96-long-seed43 | Br_s + Br_s | +0.005537 | [+0.004890, +0.006179] |
| G96-long-seed43 | Ni_3d + Ni_3d | +0.027223 | [+0.024109, +0.029945] |
| G96-long-seed43 | Ni_semicore_p + Ni_semicore_p | +0.016720 | [+0.014255, +0.019257] |
| G96-long-seed43 | Ni_semicore_s + Ni_semicore_s | +0.005119 | [+0.004085, +0.006227] |
| G96-long-seed44 | Br_p + Br_p | +0.007242 | [+0.006578, +0.008054] |
| G96-long-seed44 | Br_s + Br_s | +0.002444 | [+0.002153, +0.002809] |
| G96-long-seed44 | Ni_3d + Ni_3d | +0.021891 | [+0.020003, +0.023955] |
| G96-long-seed44 | Ni_semicore_p + Ni_semicore_p | +0.012637 | [+0.010070, +0.015015] |
| G96-long-seed44 | Ni_semicore_s + Ni_semicore_s | +0.003057 | [+0.001721, +0.004206] |
| G160-long | Br_p + Br_p | +0.002417 | [+0.001150, +0.003667] |
| G160-long | Br_s + Br_s | +0.000495 | [-0.000102, +0.001082] |
| G160-long | Ni_3d + Ni_3d | +0.025864 | [+0.023351, +0.028211] |
| G160-long | Ni_semicore_p + Ni_semicore_p | +0.013186 | [+0.010842, +0.015307] |
| G160-long | Ni_semicore_s + Ni_semicore_s | +0.003403 | [+0.002435, +0.004333] |
| B16-long | Br_p + Br_p | +0.006482 | [+0.004844, +0.008051] |
| B16-long | Br_s + Br_s | +0.002393 | [+0.001640, +0.003118] |
| B16-long | Ni_3d + Ni_3d | +0.022999 | [+0.021252, +0.024605] |
| B16-long | Ni_semicore_p + Ni_semicore_p | +0.010521 | [+0.008912, +0.011917] |
| B16-long | Ni_semicore_s + Ni_semicore_s | +0.002375 | [+0.001697, +0.003027] |
| B20-long | Br_p + Br_p | +0.007887 | [+0.007408, +0.008395] |
| B20-long | Br_s + Br_s | +0.002899 | [+0.002678, +0.003143] |
| B20-long | Ni_3d + Ni_3d | +0.018354 | [+0.017034, +0.019601] |
| B20-long | Ni_semicore_p + Ni_semicore_p | +0.011517 | [+0.009966, +0.013016] |
| B20-long | Ni_semicore_s + Ni_semicore_s | +0.003672 | [+0.003017, +0.004370] |

![orbital](orbital-contributions.png)

spin 分箱（按跨模型贡献绝对值总和选前5；完整所有箱在CSV；正值表示模型J往更不负的方向偏）：

| 模型 | 分箱 | J误差贡献 | 结构bootstrap95%区间 |
|---|---|---|---|
| G96-short | h0_I | +0.142397 | [+0.129317, +0.152135] |
| G96-short | hx_sigma_x | +0.000059 | [-0.000107, +0.000219] |
| G96-short | hy_sigma_y | -0.000056 | [-0.000199, +0.000096] |
| G96-short | hz_sigma_z | -0.000059 | [-0.000244, +0.000114] |
| G96-long | h0_I | +0.039446 | [+0.034690, +0.044360] |
| G96-long | hx_sigma_x | +0.000649 | [+0.000385, +0.000903] |
| G96-long | hy_sigma_y | +0.000405 | [+0.000181, +0.000636] |
| G96-long | hz_sigma_z | +0.000495 | [+0.000336, +0.000655] |
| G96-long-seed43 | h0_I | +0.068648 | [+0.062640, +0.074808] |
| G96-long-seed43 | hx_sigma_x | +0.000336 | [+0.000141, +0.000526] |
| G96-long-seed43 | hy_sigma_y | +0.000172 | [+0.000019, +0.000327] |
| G96-long-seed43 | hz_sigma_z | +0.000036 | [-0.000087, +0.000154] |
| G96-long-seed44 | h0_I | +0.048039 | [+0.043112, +0.053013] |
| G96-long-seed44 | hx_sigma_x | +0.000158 | [+0.000031, +0.000294] |
| G96-long-seed44 | hy_sigma_y | +0.000018 | [-0.000121, +0.000158] |
| G96-long-seed44 | hz_sigma_z | +0.000041 | [-0.000099, +0.000177] |
| G160-long | h0_I | +0.045399 | [+0.040101, +0.050013] |
| G160-long | hx_sigma_x | +0.000587 | [+0.000358, +0.000811] |
| G160-long | hy_sigma_y | +0.000361 | [+0.000172, +0.000553] |
| G160-long | hz_sigma_z | +0.000076 | [-0.000061, +0.000208] |
| B16-long | h0_I | +0.045200 | [+0.041303, +0.048650] |
| B16-long | hx_sigma_x | +0.000345 | [+0.000191, +0.000500] |
| B16-long | hy_sigma_y | +0.000204 | [+0.000076, +0.000332] |
| B16-long | hz_sigma_z | -0.000001 | [-0.000104, +0.000098] |
| B20-long | h0_I | +0.044852 | [+0.041527, +0.048014] |
| B20-long | hx_sigma_x | +0.000168 | [+0.000039, +0.000310] |
| B20-long | hy_sigma_y | +0.000048 | [-0.000091, +0.000186] |
| B20-long | hz_sigma_z | +0.000100 | [-0.000022, +0.000213] |

![spin](spin-contributions.png)

自旋相关三项合计（与h0无关项对比，不重复加入闭合）：

| 模型 | 自旋相关J贡献 | 95%区间 |
|---|---|---|
| G96-short | -0.000056 | [-0.000156, +0.000046] |
| G96-long | +0.001549 | [+0.001150, +0.001943] |
| G96-long-seed43 | +0.000544 | [+0.000304, +0.000763] |
| G96-long-seed44 | +0.000216 | [+0.000082, +0.000347] |
| G160-long | +0.001024 | [+0.000718, +0.001290] |
| B16-long | +0.000548 | [+0.000370, +0.000699] |
| B20-long | +0.000315 | [+0.000162, +0.000460] |

short→long 的变化（绝对值下降称“改善”，只指该近似箱）：

| 分类 | 箱 | short | long | 绝对值改善 |
|---|---|---|---|---|
| position | Ni_onsite_valence | +0.028737 | +0.024140 | True |
| position | Br_onsite | +0.097663 | +0.001233 | True |
| position | Ni_onsite_semicore_touch | +0.015349 | +0.015635 | False |
| position | Br-Ni_hopping_MIC_shell0 | +0.000611 | -0.000023 | True |
| position | Br-Br_hopping_MIC_shell2 | +0.000039 | +0.000012 | True |
| orbital | Ni_3d + Ni_3d | +0.027837 | +0.023277 | True |
| orbital | Br_p + Br_p | +0.066874 | +0.001232 | True |
| orbital | Ni_semicore_p + Ni_semicore_p | +0.012438 | +0.012204 | True |
| orbital | Br_s + Br_s | +0.030332 | -0.000101 | True |
| orbital | Ni_semicore_s + Ni_semicore_s | +0.002880 | +0.003421 | False |
| spin | h0_I | +0.142397 | +0.039446 | True |
| spin | hx_sigma_x | +0.000059 | +0.000649 | False |
| spin | hy_sigma_y | -0.000056 | +0.000405 | False |
| spin | hz_sigma_z | -0.000059 | +0.000495 | False |

seed/basis 对比逐箱见 bin-model-comparisons.csv；相同符号只说明方向一致，bootstrap按结构抽样，不代表只有3个seed就能证明跨seed统计普适性。

position 主要箱矩阵元误差（MAE=平均|复数误差|，相对误差=sum|误差|/sum|DFT|，含全部有向物理矩阵元）：

| 模型 | 箱 | MAE | 相对L1误差 | 平均|sens| |
|---|---|---|---|---|
| G96-short | Br_onsite | 5.338e-04 | 0.102% | 6.579e-03 |
| G96-short | Ni_onsite_semicore_touch | 7.855e-04 | 0.045% | 2.230e-02 |
| G96-short | Ni_onsite_valence | 1.432e-03 | 0.293% | 3.351e-02 |
| G96-long | Br_onsite | 3.872e-04 | 0.074% | 6.579e-03 |
| G96-long | Ni_onsite_semicore_touch | 3.594e-04 | 0.021% | 2.230e-02 |
| G96-long | Ni_onsite_valence | 6.645e-04 | 0.136% | 3.351e-02 |
| G96-long-seed43 | Br_onsite | 4.175e-04 | 0.080% | 6.579e-03 |
| G96-long-seed43 | Ni_onsite_semicore_touch | 3.602e-04 | 0.021% | 2.230e-02 |
| G96-long-seed43 | Ni_onsite_valence | 6.527e-04 | 0.133% | 3.351e-02 |
| G96-long-seed44 | Br_onsite | 3.879e-04 | 0.074% | 6.579e-03 |
| G96-long-seed44 | Ni_onsite_semicore_touch | 3.649e-04 | 0.021% | 2.230e-02 |
| G96-long-seed44 | Ni_onsite_valence | 6.478e-04 | 0.132% | 3.351e-02 |
| G160-long | Br_onsite | 4.050e-04 | 0.077% | 6.579e-03 |
| G160-long | Ni_onsite_semicore_touch | 3.661e-04 | 0.021% | 2.230e-02 |
| G160-long | Ni_onsite_valence | 6.525e-04 | 0.133% | 3.351e-02 |
| B16-long | Br_onsite | 3.973e-04 | 0.076% | 6.579e-03 |
| B16-long | Ni_onsite_semicore_touch | 3.567e-04 | 0.020% | 2.230e-02 |
| B16-long | Ni_onsite_valence | 6.459e-04 | 0.132% | 3.351e-02 |
| B20-long | Br_onsite | 3.964e-04 | 0.076% | 6.579e-03 |
| B20-long | Ni_onsite_semicore_touch | 3.565e-04 | 0.020% | 2.230e-02 |
| B20-long | Ni_onsite_valence | 6.418e-04 | 0.131% | 3.351e-02 |

orbital 主要箱矩阵元误差（MAE=平均|复数误差|，相对误差=sum|误差|/sum|DFT|，含全部有向物理矩阵元）：

| 模型 | 箱 | MAE | 相对L1误差 | 平均|sens| |
|---|---|---|---|---|
| G96-short | Br_p + Br_p | 5.966e-05 | 0.025% | 3.656e-03 |
| G96-short | Ni_3d + Ni_3d | 6.097e-04 | 0.325% | 2.116e-02 |
| G96-short | Ni_semicore_p + Ni_semicore_p | 3.919e-04 | 0.023% | 2.402e-02 |
| G96-long | Br_p + Br_p | 3.215e-05 | 0.014% | 3.656e-03 |
| G96-long | Ni_3d + Ni_3d | 1.954e-04 | 0.104% | 2.116e-02 |
| G96-long | Ni_semicore_p + Ni_semicore_p | 1.279e-04 | 0.007% | 2.402e-02 |
| G96-long-seed43 | Br_p + Br_p | 3.410e-05 | 0.015% | 3.656e-03 |
| G96-long-seed43 | Ni_3d + Ni_3d | 1.983e-04 | 0.106% | 2.116e-02 |
| G96-long-seed43 | Ni_semicore_p + Ni_semicore_p | 1.270e-04 | 0.007% | 2.402e-02 |
| G96-long-seed44 | Br_p + Br_p | 3.249e-05 | 0.014% | 3.656e-03 |
| G96-long-seed44 | Ni_3d + Ni_3d | 1.938e-04 | 0.103% | 2.116e-02 |
| G96-long-seed44 | Ni_semicore_p + Ni_semicore_p | 1.326e-04 | 0.008% | 2.402e-02 |
| G160-long | Br_p + Br_p | 3.171e-05 | 0.014% | 3.656e-03 |
| G160-long | Ni_3d + Ni_3d | 1.989e-04 | 0.106% | 2.116e-02 |
| G160-long | Ni_semicore_p + Ni_semicore_p | 1.343e-04 | 0.008% | 2.402e-02 |
| B16-long | Br_p + Br_p | 3.136e-05 | 0.013% | 3.656e-03 |
| B16-long | Ni_3d + Ni_3d | 1.962e-04 | 0.105% | 2.116e-02 |
| B16-long | Ni_semicore_p + Ni_semicore_p | 1.253e-04 | 0.007% | 2.402e-02 |
| B20-long | Br_p + Br_p | 3.097e-05 | 0.013% | 3.656e-03 |
| B20-long | Ni_3d + Ni_3d | 1.944e-04 | 0.104% | 2.116e-02 |
| B20-long | Ni_semicore_p + Ni_semicore_p | 1.241e-04 | 0.007% | 2.402e-02 |

J贡献取决于误差与敏感度乘积随磁方向的相关，而不是单看MAE或平均敏感度。完整其它箱在 bin-matrix-errors.csv，可直接比较；低MAE但高J贡献只能支持“方向敏感”，不能单凭平均|sens|断言因果。
位置、轨道、Pauli四分量每个结构最大闭合误差 4.263e-14；共享权重回归闭合也均≤1e-8。spin h0为无自旋部分，hx/hy/hz为自旋部分；Pauli系数误差统计按重构矩阵L1定义。

推理采用storage-slim v2的Task/model/infer/finish接口，在实验脚本内重绑定输出根目录；没有修改旧入口。7模型均CPU，N3 fp64、bs1、float64磁矩、complex128输出、diffusion_iterations=2。receipt.json记录设备、原始文件hash、统计hash和本地scratch删除结果；/share只留分箱和回执。

CrI3：训练图980结构，固定train split588结构，split全ID可在图中对应，但overlap覆盖可验证数量为0。README指向/data/home/deeph/work/xDeepH/CrI3/graph，再链接到/small_file/home/deeph/xDeepH/CrI3/graph；该目录只有HwithM缓存。旧训练配置inputs_dir=/home/deeph/work/Wangzx/xDeepH，当前/data和/small_file对应路径不存在。/data/home/deeph/work的限定深度搜索只找到已知CrI3图目录，多处权限不足记录在control/CrI3-source-search-errors.txt。因此上游S是否存在及覆盖数仍未查实，没有S正定性/广义本征值测试。

补算路线：先向数据所有者定位980结构对应的原始OpenMX .scfout或预处理overlaps.h5；按结构ID、原子顺序、晶格、edge_key、轨道顺序逐项匹配。若scfout尚在，从原有OpenMX/DeepH后处理导出H和S，无需先假定重跑DFT；若只剩H且scfout已丢失，需要恢复备份或重跑原DFT以得到含S的scfout。先选1结构验S正定、广义本征值和残差，再生成独立HSwithM图，保持原split；之后按相同CPU口径求DFT/model谱、定义合适价带和方向回归。图构建通常是小时量级到一天，主要取决于980个原始文件读取和后处理；若需重跑DFT，无法在缺少原始输入/耗时记录时可靠估计。J全模型推理的CPU工时应先用单结构pilot实测。本轮未构图、未算CrI3 J、未写/data或datasets。

保护：preservation-check.json保存HANDOFF、checkpoint选定epoch（params/states）、输入图、300份sensitivities及读取旧结果的开始/结束SHA256。没有更新HANDOFF，也没有改动任何原有作业。Slurm站点强制stdout/stderr路径为/share/lws/slurm，属于调度器自动创建的日志；本任务统计、脚本和报告均在本实验目录。
