模型完整磁构型响应与冻结场预测的差异及主导块尚不能给出全模型结论：pilot完整数值门槛尚未确认（含仍在计算或已失败的项，详见pilot表）。
与DFT同几何结构对相比，模型自洽响应是否正确尚未完成检验，不能据已有onsite误差斜率替代本次响应斜率。

状态：**local_and_sampled_500_running**。CPU / fp64 / bs=1；不训练、不运行DFT；全部结果为固定电子数占据能带能量，**没有DFT总能量，不等于真实磁能量差**。

第4步已按用户在配对结果产生前授权的amendment修订（control/predeclared.md末段）：每材料先500对，若任一指定模型斜率或R²的95%区间宽度>0.1则扩至预选2000对；仅每材料两个指定模型及共享DFT。完整构型能量按来源/构型缓存，第1–3步仍覆盖全部10模型。

| 材料 | 四档库存容量 | 首阶段500对各档数量 | 最大2000对各档数量 |
|---|---|---|---|
| NiBr2 | [284, 33805, 86900, 3761] | [125, 125, 125, 125] | [284, 572, 572, 572] |
| CrI3 | [15, 1259, 2886, 167] | [15, 162, 162, 161] | [15, 909, 909, 167] |

四档为[0,60)、[60,90)、[90,120)、[120,180]°；不足档全取并按预设顺序重新分配剩余名额。随机种子2026101804，嵌套抽样及SHA256见control/pair-sampling.json和pairs-sampled-*.csv；这是分层样本上的回归，不将其冒称全库存均匀加权回归。

| 材料 | 模型 | K_full/K_frozen（95% CI） | 10–20°比值 | ΔK一阶闭合份额（95% CI） | 主导块 | DFT斜率（95% CI） | R²（95% CI） |
|---|---|---|---|---|---|---|---|
| NiBr2 | NiBr2-G96-long | 25.6005 [22.5986, 27.7141] | 25.6031 | 0.968395 [0.95238, 0.97572] | onsite_scalar/spin0/Br_p | NA | NA |
| NiBr2 | NiBr2-G96-long-seed43 | NA | NA | NA | NA | NA | NA |
| NiBr2 | NiBr2-G96-long-seed44 | NA | NA | NA | NA | NA | NA |
| NiBr2 | NiBr2-G160-long | NA | NA | NA | NA | NA | NA |
| NiBr2 | NiBr2-B16-long | NA | NA | NA | NA | NA | NA |
| NiBr2 | NiBr2-B20-long | 25.2748 [17.3882, 39.8043] | 25.2751 | 0.972377 [0.961685, 0.981783] | onsite_scalar/spin0/Ni_d | NA | NA |
| CrI3 | CrI3-G160-short-seed42 | 46.2048 [25.7267, 296.796] | 46.191 | 0.970864 [0.95951, 0.9791] | onsite_scalar/spin0/Cr_p | NA | NA |
| CrI3 | CrI3-B16-short-seed42 | 68.1888 [41.7844, 359.587] | 68.1693 | 0.981285 [0.979892, 0.983117] | onsite_scalar/spin0/Cr_p | NA | NA |
| CrI3 | CrI3-G160-long-seed42 | NA | NA | NA | NA | NA | NA |
| CrI3 | CrI3-B16-long-seed42 | NA | NA | NA | NA | NA | NA |

以下六类能量块份额按固定(+20°,+20°)、第一切向基路径的ΔE_relax归一；主表曲率闭合按ΔK=K_full−K_frozen归一；有符号份额可超出[0,1]，表示抵消，线性未闭合部分单独保留。

| 材料×模型 | onsite标量/spin0 | onsite标量/spin1 | onsite非标量/spin0 | onsite非标量/spin1 | hopping/spin0 | hopping/spin1 |
|---|---|---|---|---|---|---|
| NiBr2 NiBr2-G96-long | 0.681422 [-3.40467, 0.805351] | 0.00296389 [-0.0296744, 0.210074] | 0.112859 [-0.182054, 0.124455] | -0.0140356 [-0.342526, -0.00412754] | -0.00429399 [-0.0795189, -0.00173655] | 0.289282 [0.100361, 6.29342] |
| NiBr2 NiBr2-G96-long-seed43 | NA | NA | NA | NA | NA | NA |
| NiBr2 NiBr2-G96-long-seed44 | NA | NA | NA | NA | NA | NA |
| NiBr2 NiBr2-G160-long | NA | NA | NA | NA | NA | NA |
| NiBr2 NiBr2-B16-long | NA | NA | NA | NA | NA | NA |
| NiBr2 NiBr2-B20-long | 0.559685 [-22.0448, 0.755173] | 0.00407301 [-0.0481624, 1.57059] | 0.112418 [-1.61862, 0.135154] | -0.0300658 [-3.01734, -0.00715925] | -0.00677391 [-0.651688, -0.00111246] | 0.470365 [0.162651, 35.097] |
| CrI3 CrI3-G160-short-seed42 | -0.0115713 [-0.528499, 0.22634] | -0.0110443 [-0.0158625, -0.000575213] | 0.00475248 [-0.049848, 0.0298818] | 0.0354683 [0.0300607, 0.0420226] | 0.0028973 [-0.0267882, 0.0165597] | 1.98074 [1.43592, 3.16452] |
| CrI3 CrI3-B16-short-seed42 | 0.00136012 [-0.625524, 0.232805] | -0.00875101 [-0.0194883, -0.00345838] | 0.000497332 [-0.167409, 0.0630517] | 0.0358749 [0.0278526, 0.0562302] | 0.00204725 [-0.0376453, 0.0176967] | 1.96114 [1.34223, 3.62911] |
| CrI3 CrI3-G160-long-seed42 | NA | NA | NA | NA | NA | NA |
| CrI3 CrI3-B16-long-seed42 | NA | NA | NA | NA | NA | NA |

| 模型 | 固定20°路径 ΔE_relax (meV,95% CI) | 能量一阶闭合份额 (95% CI) | ΔE主导块 |
|---|---|---|---|
| NiBr2-G96-long | 351.664 [16.4938, 968.832] | 1.0682 [1.02384, 2.48646] | onsite_scalar/spin0/Ni_p |
| NiBr2-G96-long-seed43 | NA | NA | NA |
| NiBr2-G96-long-seed44 | NA | NA | NA |
| NiBr2-G160-long | NA | NA | NA |
| NiBr2-B16-long | NA | NA | NA |
| NiBr2-B20-long | 216.577 [2.93004, 582.708] | 1.1097 [1.03695, 9.33517] | hopping/spin1 |
| CrI3-G160-short-seed42 | 172.762 [108.903, 236.622] | 2.00124 [1.7264, 2.59843] | hopping/spin1 |
| CrI3-B16-short-seed42 | 174.195 [95.1716, 254.855] | 1.99217 [1.6785, 2.83796] | hopping/spin1 |
| CrI3-G160-long-seed42 | NA | NA | NA |
| CrI3-B16-long-seed42 | NA | NA | NA |

| 模型 | J_frozen (meV,95% CI) | J_full (meV,95% CI) | J_full−J_frozen (meV,95% CI) |
|---|---|---|---|
| NiBr2-G96-long | -1.66455 [-1.85774, -1.50341] | -42.6133 [-50.8064, -33.7793] | -40.9488 [-48.94, -32.2846] |
| NiBr2-G96-long-seed43 | NA | NA | NA |
| NiBr2-G96-long-seed44 | NA | NA | NA |
| NiBr2-G160-long | NA | NA | NA |
| NiBr2-B16-long | NA | NA | NA |
| NiBr2-B20-long | -1.6764 [-1.85971, -1.53576] | -42.3706 [-64.3539, -29.9427] | -40.6942 [-62.6566, -28.4069] |
| CrI3-G160-short-seed42 | 1.44963 [0.302798, 2.21276] | 66.9798 [45.0491, 89.869] | 65.5302 [43.2926, 89.4895] |
| CrI3-B16-short-seed42 | 1.44555 [0.3008, 2.2071] | 98.5701 [90.0982, 107.042] | 97.1245 [88.0854, 106.164] |
| CrI3-G160-long-seed42 | NA | NA | NA |
| CrI3-B16-long-seed42 | NA | NA | NA |

| 模型 | 冻结场原始能量拟合RMSE (meV) | 完整响应原始能量拟合RMSE (meV) |
|---|---|---|
| NiBr2-G96-long | 0.128368 | 41.2043 |
| NiBr2-G96-long-seed43 | NA | NA |
| NiBr2-G96-long-seed44 | NA | NA |
| NiBr2-G160-long | NA | NA |
| NiBr2-B16-long | NA | NA |
| NiBr2-B20-long | 0.128901 | 18.4894 |
| CrI3-G160-short-seed42 | 0.0484544 | 1.55225 |
| CrI3-B16-short-seed42 | 0.0486538 | 2.6883 |
| CrI3-G160-long-seed42 | NA | NA |
| CrI3-B16-long-seed42 | NA | NA |

| 模型 | 全局+20° ΔE_full (meV,95% CI) | ΔE_frozen (meV,95% CI) | ΔE_relax (meV,95% CI) | 全局各角最大 abs ΔE_full (meV) |
|---|---|---|---|---|
| NiBr2-G96-long | 370.63 [31.5219, 868.606] | -217.483 [-239.13, -195.837] | 588.114 [227.358, 1095.04] | 1201.18 |
| NiBr2-G96-long-seed43 | NA | NA | NA | NA |
| NiBr2-G96-long-seed44 | NA | NA | NA | NA |
| NiBr2-G160-long | NA | NA | NA | NA |
| NiBr2-B16-long | NA | NA | NA | NA |
| NiBr2-B20-long | 257.222 [25.6224, 557.095] | -218.025 [-239.41, -196.641] | 475.248 [222.263, 784.452] | 777.14 |
| CrI3-G160-short-seed42 | -24.8041 [-43.8595, -11.5759] | -449.454 [-508.743, -381.853] | 424.649 [360.8, 493.417] | 54.1073 |
| CrI3-B16-short-seed42 | 4.71725 [-12.6599, 13.8683] | -449.63 [-508.917, -381.558] | 454.347 [368.898, 521.86] | 21.5467 |
| CrI3-G160-long-seed42 | NA | NA | NA | NA |
| CrI3-B16-long-seed42 | NA | NA | NA | NA |

局部计算沿用lkag v1的非共线冻结onsite奇交换场、完整SOC H、S及电子数。每结构固定一个磁性位点及其最近不同磁性位点，含两切向基/四混合分量。周期像随胞内位点一起转动，J=−Keff/2是该胞周期扰动的有限角有效系数，不能冒称周期键分辨LKAG J，亦不能与旧构型回归J直接相减。J_full−J_frozen=−ΔK/2的量化解释采用相同投影的一阶块贡献与结构bootstrap区间。

5/10/15/20°主拟合与10/15/20°对照，保留单点一阶转矩。逐结构单点K、完整2×2 K、扭矩、混合及原能量拟合残差见各任务fit.json、local-by-structure.csv；混合曲率块贡献和区间见block-contributions.csv，固定20°实际能量的元素/壳层块贡献、有符号份额及绝对L1份额见energy-block-contributions.csv。全局y轴共同转动原能量差见global-rotation.csv。两材料均有SOC。完整模型的全局输入同时转动Ni/Cr及非零Br/I配体磁矩；冻结H仍沿用lkag仅转Ni/Cr onsite交换场、固定其余onsite及hopping的定义，故冻结基线还含该近似的误差，不能将非零值仅归于SOC，也不把它冒称无SOC SU(2)精确检验。最初pilot的仅Ni/Cr全局路径不纳入最终全局表，补算及核验见control/global-input-clarification.md。

同几何容差1e-6 Å，匹配元素顺序、晶格及对应原子位置，不作置换/旋转；无序对按ID确定m1→m2，磁差按Ni/Cr原子角差RMS，完整m2推理仍读取原始配体磁矩。

| 材料 | 结构 | 几何组 | 同几何对 | [0,5)° | [5,20)° | [20,60)° | [60,120)° | [120,180]° |
|---|---|---|---|---|---|---|---|---|
| NiBr2 | 500 | 1 | 124750 | 0 | 0 | 284 | 120705 | 3761 |
| CrI3 | 980 | 100 | 4327 | 0 | 0 | 15 | 4145 | 167 |

第4步按amendment从全数据集分层随机抽样，最多每材料2000对，先500对按预设区间宽度规则决定是否扩样；仅指定四模型有DFT对照，其余主表该项NA为未安排。抽样可包含模型训练结构，不能视作独立测试集泛化证明。DFT比较量为 E[H(m2)]−E[frozen H(m1)→m2]，完整原磁矩模输入，冻结保留m1交换场幅。OLS含截距，bootstrap按结构对2000次；NiBr2只有1个几何组，结构对共享端点，结构对区间不代表独立几何泛化，按预注册不作跨几何确认性结论。CrI3另有按几何组bootstrap敏感性区间。Ni旧0.63–0.74是能级随构型变化的斜率，本实验能带响应斜率是另一统计量，不能直接替代。

Pilot：

| 模型 | 结构 | 0° max ΔH (eV) | 0° abs ΔE (eV) | k门槛 |
|---|---|---|---|---|
| NiBr2-G96-long | 129 | 7.10543e-15 | 0 | PASS |
| NiBr2-G96-long | 470 | 7.10543e-15 | 1.81899e-12 | PASS |
| CrI3-G160-long-seed42 | 16_9 | 0 | 0 | FAIL/尚未完成 |
| CrI3-G160-long-seed42 | 44_3 | 3.55272e-15 | 0 | PASS |

冻结场/能量/电子数方法复用来源与原保护文件见control/sha256-before.json、sha256-after.json；每任务也独立核验实际读取文件。小体系无SOC全局不变性、固定填充一阶密度导数及块闭合见method-checks.json。

保护核验：旧输入与模型SHA256 一致；实验新增 0.0396 GiB（上限10 GiB）；本次核验快照/share可用 3479.50 GiB。原始中间H仅节点本地，完成任务在统计及hash核验后删除，路径/大小/SHA256永久保留于各run/receipt.json；未完成任务不宣称已清理。HANDOFF未修改。旧纳米管实验派生文件曾因导入冲突被误写；5份PDF及旧sha256-after.json已按历史SHA256精确恢复，5张PNG与3份CSV也与历史哈希一致。bands.csv无历史完整哈希，已核对旧行数/样本，未宣称其完整字节校验。详见control/import-side-effect-incident.json。

未完成项明确保留NA；completion.json的done=false，不把已提交或已完成pilot当作全实验完成。

执行偏差：一次泛名aggregate导入误命中旧纳米管脚本。已改用唯一模块名并验证导入路径；5份PDF及旧SHA清单已逐字节恢复，PNG与可核对CSV保持历史SHA，较大的bands.csv缺少历史完整SHA但行数/样本一致。旧report/completion、原始数据与checkpoint未被改写。恢复证据与剩余校验局限见control/import-side-effect-incident.json。
