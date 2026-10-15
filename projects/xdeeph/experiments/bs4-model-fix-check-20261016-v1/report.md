结论：三个模型均有修正方法达到与训练分组误差相差 <5%，修正后可以单独用。

本实验仅 CPU、fp64、无训练。所有推理及数值分析在 Slurm 中执行，排除 qdd10nb24a01g1。

开跑前判读规则：c1 或 c2 的 test 结构平均 MAE 与 a 相差 <5%，认定“修好了，可以单独用”。另比较误差变化及预测相对差与 a/a2 自然分组波动；如不超过自然波动，则标为自然波动以内。两种修正按接近 a 的实际程度报告。任一第 1 步检查失败，停止后续计算并如实报告。

全部 MAE 按正式厄米后处理后的 H，与图中 DFT 标签在有效监督元素上取绝对差平均，乘 10^6 得 μeV；先逐结构平均再平均为结构平均，按有效元素数加权为元素合并平均。onsite 指平移向量为零且两原子相同的块，其余为 hopping。预测相对差为 ||H方法−Ha||F/||Ha||F，同一有效元素口径。校准相对波动记录标准差/均值及(最大−最小)/均值。

/share 新增空间预算 256 MiB，小于 20 GiB；不保留全量原始 H。

训练与旧测试 dataloader 差异（正式分组采用训练设置）：
- batch-4：{"async_loading": {"train": true, "old_test": false}, "num_workers": {"train": 4, "old_test": 0}, "buffer_size": {"train": 16, "old_test": 0}, "grid_edge_budget": {"train": 4096, "old_test": null}, "triad_budget": {"train": 4096, "old_test": null}, "third_center_rcut": {"train": 6.0, "old_test": null}, "augment_inversion": {"train": false, "old_test": null}, "augment_time_reversal": {"train": false, "old_test": null}}
- wide-batch-4：{"async_loading": {"train": true, "old_test": false}, "num_workers": {"train": 4, "old_test": 0}, "buffer_size": {"train": 16, "old_test": 0}, "grid_edge_budget": {"train": 4096, "old_test": null}, "triad_budget": {"train": 4096, "old_test": null}, "third_center_rcut": {"train": 6.0, "old_test": null}, "augment_inversion": {"train": false, "old_test": null}, "augment_time_reversal": {"train": false, "old_test": null}}
- wide-batch-4-long：{"async_loading": {"train": true, "old_test": false}, "num_workers": {"train": 4, "old_test": 0}, "buffer_size": {"train": 16, "old_test": 0}, "grid_edge_budget": {"train": 4096, "old_test": null}, "triad_budget": {"train": 4096, "old_test": null}, "third_center_rcut": {"train": 6.0, "old_test": null}, "augment_inversion": {"train": false, "old_test": null}, "augment_time_reversal": {"train": false, "old_test": null}}


主表（均为 test 的结构平均 MAE；单位 μeV）：

| 模型 | 算法 | 精度 | 全部 | onsite | hopping |
|---|---|---|---:|---:|---:|
| batch-4 | a | fp64 | 89.222279 | 698.44285 | 69.419669 |
| batch-4 | a2 | fp64 | 89.207215 | 698.44285 | 69.404115 |
| batch-4 | b | fp64 | 7612.0351 | 698.44285 | 7836.7602 |
| batch-4 | c1 | fp64 | 89.57942 | 698.44285 | 69.788419 |
| batch-4 | c2 | fp64 | 89.13056 | 698.44285 | 69.324968 |
| wide-batch-4 | a | fp64 | 79.871871 | 688.36771 | 60.092818 |
| wide-batch-4 | a2 | fp64 | 79.860008 | 688.36771 | 60.080569 |
| wide-batch-4 | b | fp64 | 9563.08 | 688.36771 | 9851.551 |
| wide-batch-4 | c1 | fp64 | 80.222038 | 688.36771 | 60.454367 |
| wide-batch-4 | c2 | fp64 | 79.735215 | 688.36771 | 59.95172 |
| wide-batch-4-long | a | fp64 | 43.710264 | 471.41405 | 29.807826 |
| wide-batch-4-long | a2 | fp64 | 43.712191 | 471.41405 | 29.809816 |
| wide-batch-4-long | b | fp64 | 8477.1135 | 471.41405 | 8737.3374 |
| wide-batch-4-long | c1 | fp64 | 43.720723 | 471.41405 | 29.818625 |
| wide-batch-4-long | c2 | fp64 | 43.681002 | 471.41405 | 29.777612 |
| batch-4 | 旧 bs=1 参考 | fp32 | 7612.0435 | — | — |
| batch-4 | 旧 bs=4 参考 | fp32 | 89.219244 | — | — |
| wide-batch-4 | 旧 bs=1 参考 | fp32 | 9563.0949 | — | — |
| wide-batch-4 | 旧 bs=4 参考 | fp32 | 79.870058 | — | — |
| wide-batch-4-long | 旧 bs=1 参考 | fp32 | 8477.1205 | — | — |
| wide-batch-4-long | 旧 bs=4 参考 | fp32 | 43.709462 | — | — |

元素合并平均（μeV）：

| 模型 | 算法 | 全部 | onsite | hopping |
|---|---|---:|---:|---:|
| batch-4 | a | 89.222279 | 698.44285 | 69.419669 |
| batch-4 | a2 | 89.207215 | 698.44285 | 69.404115 |
| batch-4 | b | 7612.0351 | 698.44285 | 7836.7602 |
| batch-4 | c1 | 89.57942 | 698.44285 | 69.788419 |
| batch-4 | c2 | 89.13056 | 698.44285 | 69.324968 |
| wide-batch-4 | a | 79.871871 | 688.36771 | 60.092818 |
| wide-batch-4 | a2 | 79.860008 | 688.36771 | 60.080569 |
| wide-batch-4 | b | 9563.08 | 688.36771 | 9851.551 |
| wide-batch-4 | c1 | 80.222038 | 688.36771 | 60.454367 |
| wide-batch-4 | c2 | 79.735215 | 688.36771 | 59.95172 |
| wide-batch-4-long | a | 43.710264 | 471.41405 | 29.807826 |
| wide-batch-4-long | a2 | 43.712191 | 471.41405 | 29.809816 |
| wide-batch-4-long | b | 8477.1135 | 471.41405 | 8737.3374 |
| wide-batch-4-long | c1 | 43.720723 | 471.41405 | 29.818625 |
| wide-batch-4-long | c2 | 43.681002 | 471.41405 | 29.777612 |

逐模型判定及自然波动：平均误差相差比例为 |MAE方法/MAEa−1|；逐结构 MAE 变化为每个结构 |MAE方法−MAEa| 的算术平均。后者与 a2 的同口径变化比较，避免正负变化相互抵消；同时比较预测 Frobenius 相对差的结构平均。

| 模型 | 修正 | 平均 MAE 相差 | <5%，可单独用 | 逐结构误差变化不超过 a/a2 | 预测相对差不超过 a/a2 |
|---|---|---:|---|---|---|
| batch-4 | c1 | 0.400282% | 是 | 否 | 否 |
| batch-4 | c2 | 0.102798% | 是 | 否 | 是 |
| wide-batch-4 | c1 | 0.438411% | 是 | 否 | 否 |
| wide-batch-4 | c2 | 0.171094% | 是 | 是 | 是 |
| wide-batch-4-long | c1 | 0.0239293% | 是 | 否 | 否 |
| wide-batch-4-long | c2 | 0.0669459% | 是 | 是 | 是 |

batch-4：按平均 MAE 更接近 a 的是 c2；按预测 Frobenius 相对差更接近 a 的是 c2。

wide-batch-4：按平均 MAE 更接近 a 的是 c2；按预测 Frobenius 相对差更接近 a 的是 c2。

wide-batch-4-long：按平均 MAE 更接近 a 的是 c1；按预测 Frobenius 相对差更接近 a 的是 c2。

检查结果：

- batch-4：全部通过。TRLayerNorm：nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm, nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm, nn_main_net/nn_mag_tail/nn_joint_blocks/2/nn_edge_update/norm。
  63_10：恒等相对差 0.0；复制等价相对差 3.323597101476561e-16；T1 相对误差 不适用。
  67_6：恒等相对差 1.1132113037769642e-16；复制等价相对差 3.516049443969506e-16；T1 相对误差 不适用。
  84_4：恒等相对差 0.0；复制等价相对差 3.6831921080435574e-16；T1 相对误差 1.509903313490213e-14。
- wide-batch-4：全部通过。TRLayerNorm：nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm, nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm, nn_main_net/nn_mag_tail/nn_joint_blocks/2/nn_edge_update/norm。
  63_10：恒等相对差 0.0；复制等价相对差 3.1962904295966876e-16；T1 相对误差 不适用。
  67_6：恒等相对差 5.440465949855297e-17；复制等价相对差 3.3041203306896564e-16；T1 相对误差 不适用。
- wide-batch-4-long：全部通过。TRLayerNorm：nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm, nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm, nn_main_net/nn_mag_tail/nn_joint_blocks/2/nn_edge_update/norm。
  63_10：恒等相对差 5.636929193999066e-17；复制等价相对差 3.721239652188148e-16；T1 相对误差 不适用。
  67_6：恒等相对差 0.0；复制等价相对差 3.5499646809689046e-16；T1 相对误差 不适用。

校准 16 组之间的波动：相对标准差用 16 组的总体标准差除以平均值，相对极差为(最大−最小)/平均。均值及全部观测均为零时，相对波动约定记为零。

| 模型 | 层 | E/O | 量 | 平均 | 最小 | 最大 | 标准差/平均 | 极差/平均 |
|---|---|---|---|---:|---:|---:|---:|---:|
| batch-4 | nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm | E | Qpad_ref | 84402.452 | 84402.452 | 84402.452 | 0 | 0 |
| batch-4 | nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm | E | Qbar_ref | 37203313 | 37132296 | 37305277 | 0.00135569 | 0.00464963 |
| batch-4 | nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm | O | Qpad_ref | 0 | 0 | 0 | 0 | 0 |
| batch-4 | nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm | O | Qbar_ref | 1.0299421e+09 | 1.0293625e+09 | 1.0303957e+09 | 0.000326634 | 0.00100316 |
| batch-4 | nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm | E | Qpad_ref | 291.06667 | 291.04629 | 291.09592 | 4.97151e-05 | 0.000170504 |
| batch-4 | nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm | E | Qbar_ref | 91907.449 | 91819.607 | 92005.318 | 0.000527891 | 0.00202063 |
| batch-4 | nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm | O | Qpad_ref | 0 | 0 | 0 | 0 | 0 |
| batch-4 | nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm | O | Qbar_ref | 458972.41 | 458563.03 | 459594.24 | 0.000586271 | 0.00224677 |
| batch-4 | nn_main_net/nn_mag_tail/nn_joint_blocks/2/nn_edge_update/norm | E | Qpad_ref | 348.24157 | 348.16996 | 348.30129 | 0.000140241 | 0.000377121 |
| batch-4 | nn_main_net/nn_mag_tail/nn_joint_blocks/2/nn_edge_update/norm | E | Qbar_ref | 516712.73 | 514981.59 | 518109.69 | 0.00156276 | 0.00605385 |
| batch-4 | nn_main_net/nn_mag_tail/nn_joint_blocks/2/nn_edge_update/norm | O | Qpad_ref | 0 | 0 | 0 | 0 | 0 |
| batch-4 | nn_main_net/nn_mag_tail/nn_joint_blocks/2/nn_edge_update/norm | O | Qbar_ref | 17357.694 | 17335.461 | 17384.082 | 0.000853708 | 0.00280109 |
| wide-batch-4 | nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm | E | Qpad_ref | 688196.92 | 688196.92 | 688196.92 | 0 | 0 |
| wide-batch-4 | nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm | E | Qbar_ref | 1.4145495e+09 | 1.4129294e+09 | 1.4176249e+09 | 0.000835972 | 0.00331942 |
| wide-batch-4 | nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm | O | Qpad_ref | 0 | 0 | 0 | 0 | 0 |
| wide-batch-4 | nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm | O | Qbar_ref | 1.7638659e+10 | 1.7630579e+10 | 1.7645889e+10 | 0.00024054 | 0.000867958 |
| wide-batch-4 | nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm | E | Qpad_ref | 1318.2612 | 1318.249 | 1318.2676 | 3.54746e-06 | 1.40821e-05 |
| wide-batch-4 | nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm | E | Qbar_ref | 430391.87 | 429632.5 | 430908.76 | 0.000826392 | 0.00296533 |
| wide-batch-4 | nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm | O | Qpad_ref | 0 | 0 | 0 | 0 | 0 |
| wide-batch-4 | nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm | O | Qbar_ref | 20110353 | 20094616 | 20127039 | 0.000451371 | 0.00161227 |
| wide-batch-4 | nn_main_net/nn_mag_tail/nn_joint_blocks/2/nn_edge_update/norm | E | Qpad_ref | 487.64705 | 487.58102 | 487.68079 | 5.30461e-05 | 0.000204604 |
| wide-batch-4 | nn_main_net/nn_mag_tail/nn_joint_blocks/2/nn_edge_update/norm | E | Qbar_ref | 572490.12 | 571368.33 | 573899.32 | 0.00118978 | 0.00442102 |
| wide-batch-4 | nn_main_net/nn_mag_tail/nn_joint_blocks/2/nn_edge_update/norm | O | Qpad_ref | 0 | 0 | 0 | 0 | 0 |
| wide-batch-4 | nn_main_net/nn_mag_tail/nn_joint_blocks/2/nn_edge_update/norm | O | Qbar_ref | 5067.3761 | 5062.6489 | 5074.3173 | 0.000675456 | 0.00230265 |
| wide-batch-4-long | nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm | E | Qpad_ref | 3.1089197e+08 | 3.1089197e+08 | 3.1089197e+08 | 0 | 0 |
| wide-batch-4-long | nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm | E | Qbar_ref | 1.8029202e+11 | 1.8019777e+11 | 1.8035639e+11 | 0.000221118 | 0.000879782 |
| wide-batch-4-long | nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm | O | Qpad_ref | 0 | 0 | 0 | 0 | 0 |
| wide-batch-4-long | nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm | O | Qbar_ref | 2.8992272e+13 | 2.8982702e+13 | 2.900555e+13 | 0.000192514 | 0.000788067 |
| wide-batch-4-long | nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm | E | Qpad_ref | 2305771.3 | 2305610.5 | 2305881.1 | 2.9495e-05 | 0.000117361 |
| wide-batch-4-long | nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm | E | Qbar_ref | 40668100 | 40608738 | 40746184 | 0.000836697 | 0.00337969 |
| wide-batch-4-long | nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm | O | Qpad_ref | 0 | 0 | 0 | 0 | 0 |
| wide-batch-4-long | nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm | O | Qbar_ref | 7.3855481e+09 | 7.3775114e+09 | 7.4056047e+09 | 0.00109203 | 0.00380381 |
| wide-batch-4-long | nn_main_net/nn_mag_tail/nn_joint_blocks/2/nn_edge_update/norm | E | Qpad_ref | 19328.883 | 19314.338 | 19339.593 | 0.000330873 | 0.00130657 |
| wide-batch-4-long | nn_main_net/nn_mag_tail/nn_joint_blocks/2/nn_edge_update/norm | E | Qbar_ref | 5443890.8 | 5438520.7 | 5447539.6 | 0.000349855 | 0.0016567 |
| wide-batch-4-long | nn_main_net/nn_mag_tail/nn_joint_blocks/2/nn_edge_update/norm | O | Qpad_ref | 0 | 0 | 0 | 0 | 0 |
| wide-batch-4-long | nn_main_net/nn_mag_tail/nn_joint_blocks/2/nn_edge_update/norm | O | Qbar_ref | 289523.21 | 289386.72 | 289682.67 | 0.000300342 | 0.0010222 |

全部旧文件 SHA256 校验：一致，共 174 个文件。资源和作业信息见 completion.json。
