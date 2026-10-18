(b)训练16结构均值不通用，bs1失败0项、混合batch失败2880项；(c)全部训练结构均值不通用，bs1失败0项、混合batch失败2880项；额外尾组同样计入判读。

完成组合 10800/10800；失败 8640。金标准和阈值见 control/predeclared.md。CrI3基准为来源原始2×2（32原子），NiBr2为3×3（27原子）。

|参考来源|形状|batch|n|最大H相对差|通过率|p50|p90|p95|p99|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
|a|d21|bs1|144|1.31154808e-13|100.00%|2.95201e-14|1.301333e-13|1.303973e-13|1.307332e-13|
|a|d21|k2|144|5.17838791e-05|0.00%|6.358308e-06|2.249296e-05|3.267519e-05|4.970326e-05|
|a|d21|k4|144|6.77005506e-05|0.00%|7.707246e-06|2.6951e-05|3.678238e-05|6.200915e-05|
|a|d21|k8|144|6.71449557e-05|0.00%|7.96359e-06|2.955566e-05|3.597953e-05|6.513661e-05|
|a|d21|mixed-size-k8|144|7.76017614e-05|0.00%|8.612681e-06|3.276728e-05|4.526393e-05|6.947628e-05|
|a|d22|bs1|144|1.12820412e-13|100.00%|3.418281e-14|1.117693e-13|1.119839e-13|1.122148e-13|
|a|d22|k2|144|5.17838791e-05|0.00%|6.358308e-06|2.249296e-05|3.267519e-05|4.970326e-05|
|a|d22|k4|144|6.77005506e-05|0.00%|7.707246e-06|2.6951e-05|3.678238e-05|6.200915e-05|
|a|d22|k8|144|6.71449557e-05|0.00%|7.96359e-06|2.955566e-05|3.597953e-05|6.513661e-05|
|a|d22|mixed-size-k8|144|7.00355021e-05|0.00%|8.538586e-06|3.092055e-05|4.056146e-05|6.404438e-05|
|a|d33|bs1|144|1.43711889e-13|100.00%|4.5767e-14|1.42838e-13|1.431243e-13|1.434131e-13|
|a|d33|k2|144|5.17838791e-05|0.00%|6.358308e-06|2.249296e-05|3.267519e-05|4.970326e-05|
|a|d33|k4|144|6.77005506e-05|0.00%|7.707246e-06|2.6951e-05|3.678238e-05|6.200915e-05|
|a|d33|k8|144|6.71449557e-05|0.00%|7.96359e-06|2.955566e-05|3.597953e-05|6.513661e-05|
|a|d33|mixed-size-k8|144|5.91710219e-05|0.00%|6.685461e-06|2.393439e-05|2.753795e-05|5.098123e-05|
|a|s21|bs1|144|1.54656846e-13|100.00%|3.259471e-14|1.539017e-13|1.541491e-13|1.544205e-13|
|a|s21|k2|144|5.17838791e-05|0.00%|6.358308e-06|2.249296e-05|3.267519e-05|4.970326e-05|
|a|s21|k4|144|6.77005506e-05|0.00%|7.707246e-06|2.6951e-05|3.678238e-05|6.200915e-05|
|a|s21|k8|144|6.71449557e-05|0.00%|7.96359e-06|2.955566e-05|3.597953e-05|6.513661e-05|
|a|s21|mixed-size-k8|144|8.32544004e-05|0.00%|8.109194e-06|3.432788e-05|4.178941e-05|7.054398e-05|
|a|s3|bs1|144|9.83295234e-14|100.00%|3.783693e-14|9.784311e-14|9.796968e-14|9.820845e-14|
|a|s3|k2|144|5.17838791e-05|0.00%|6.358308e-06|2.249296e-05|3.267519e-05|4.970326e-05|
|a|s3|k4|144|6.77005506e-05|0.00%|7.707246e-06|2.6951e-05|3.678238e-05|6.200915e-05|
|a|s3|k8|144|6.71449557e-05|0.00%|7.96359e-06|2.955566e-05|3.597953e-05|6.513661e-05|
|a|s3|mixed-size-k8|144|7.90157045e-05|0.00%|8.509301e-06|3.123569e-05|4.096009e-05|6.679555e-05|
|b|d21|bs1|144|1.50431113e-09|100.00%|3.76885e-11|4.61267e-10|6.884058e-10|1.103531e-09|
|b|d21|k2|144|5.17838775e-05|0.00%|6.358383e-06|2.249296e-05|3.267519e-05|4.970326e-05|
|b|d21|k4|144|6.77005519e-05|0.00%|7.707246e-06|2.6951e-05|3.678237e-05|6.200915e-05|
|b|d21|k8|144|6.71449553e-05|0.00%|7.963651e-06|2.955564e-05|3.597953e-05|6.513661e-05|
|b|d21|mixed-size-k8|144|7.76017616e-05|0.00%|8.612679e-06|3.276727e-05|4.526394e-05|6.947628e-05|
|b|d22|bs1|144|1.50431114e-09|100.00%|3.768851e-11|4.612671e-10|6.884059e-10|1.103531e-09|
|b|d22|k2|144|5.17838775e-05|0.00%|6.358383e-06|2.249296e-05|3.267519e-05|4.970326e-05|
|b|d22|k4|144|6.77005519e-05|0.00%|7.707246e-06|2.6951e-05|3.678237e-05|6.200915e-05|
|b|d22|k8|144|6.71449553e-05|0.00%|7.963651e-06|2.955564e-05|3.597953e-05|6.513661e-05|
|b|d22|mixed-size-k8|144|7.00355018e-05|0.00%|8.538546e-06|3.092053e-05|4.056146e-05|6.404437e-05|
|b|d33|bs1|144|1.50431115e-09|100.00%|3.768845e-11|4.61267e-10|6.884059e-10|1.103531e-09|
|b|d33|k2|144|5.17838775e-05|0.00%|6.358383e-06|2.249296e-05|3.267519e-05|4.970326e-05|
|b|d33|k4|144|6.77005519e-05|0.00%|7.707246e-06|2.6951e-05|3.678237e-05|6.200915e-05|
|b|d33|k8|144|6.71449553e-05|0.00%|7.963651e-06|2.955564e-05|3.597953e-05|6.513661e-05|
|b|d33|mixed-size-k8|144|5.91710221e-05|0.00%|6.685469e-06|2.39344e-05|2.753795e-05|5.098123e-05|
|b|s21|bs1|144|1.50431117e-09|100.00%|3.768852e-11|4.61267e-10|6.884059e-10|1.103531e-09|
|b|s21|k2|144|5.17838775e-05|0.00%|6.358383e-06|2.249296e-05|3.267519e-05|4.970326e-05|
|b|s21|k4|144|6.77005519e-05|0.00%|7.707246e-06|2.6951e-05|3.678237e-05|6.200915e-05|
|b|s21|k8|144|6.71449553e-05|0.00%|7.963651e-06|2.955564e-05|3.597953e-05|6.513661e-05|
|b|s21|mixed-size-k8|144|8.32544e-05|0.00%|8.109193e-06|3.432787e-05|4.178941e-05|7.054398e-05|
|b|s3|bs1|144|1.50431113e-09|100.00%|3.768844e-11|4.612671e-10|6.884058e-10|1.103531e-09|
|b|s3|k2|144|5.17838775e-05|0.00%|6.358383e-06|2.249296e-05|3.267519e-05|4.970326e-05|
|b|s3|k4|144|6.77005519e-05|0.00%|7.707246e-06|2.6951e-05|3.678237e-05|6.200915e-05|
|b|s3|k8|144|6.71449553e-05|0.00%|7.963651e-06|2.955564e-05|3.597953e-05|6.513661e-05|
|b|s3|mixed-size-k8|144|7.90157041e-05|0.00%|8.509276e-06|3.12357e-05|4.096007e-05|6.679555e-05|
|c|d21|bs1|144|1.44989027e-09|100.00%|3.891096e-11|4.568271e-10|6.666994e-10|1.18516e-09|
|c|d21|k2|144|5.178388e-05|0.00%|6.358473e-06|2.249296e-05|3.267519e-05|4.970326e-05|
|c|d21|k4|144|6.77005503e-05|0.00%|7.707246e-06|2.695103e-05|3.678238e-05|6.200915e-05|
|c|d21|k8|144|6.71449532e-05|0.00%|7.96355e-06|2.955565e-05|3.597953e-05|6.513661e-05|
|c|d21|mixed-size-k8|144|7.76017629e-05|0.00%|8.612677e-06|3.276727e-05|4.526396e-05|6.947627e-05|
|c|d22|bs1|144|1.44989021e-09|100.00%|3.891097e-11|4.568271e-10|6.666994e-10|1.18516e-09|
|c|d22|k2|144|5.178388e-05|0.00%|6.358473e-06|2.249296e-05|3.267519e-05|4.970326e-05|
|c|d22|k4|144|6.77005503e-05|0.00%|7.707246e-06|2.695103e-05|3.678238e-05|6.200915e-05|
|c|d22|k8|144|6.71449532e-05|0.00%|7.96355e-06|2.955565e-05|3.597953e-05|6.513661e-05|
|c|d22|mixed-size-k8|144|7.00354998e-05|0.00%|8.538609e-06|3.092054e-05|4.056146e-05|6.404436e-05|
|c|d33|bs1|144|1.44989025e-09|100.00%|3.891105e-11|4.568271e-10|6.666994e-10|1.18516e-09|
|c|d33|k2|144|5.178388e-05|0.00%|6.358473e-06|2.249296e-05|3.267519e-05|4.970326e-05|
|c|d33|k4|144|6.77005503e-05|0.00%|7.707246e-06|2.695103e-05|3.678238e-05|6.200915e-05|
|c|d33|k8|144|6.71449532e-05|0.00%|7.96355e-06|2.955565e-05|3.597953e-05|6.513661e-05|
|c|d33|mixed-size-k8|144|5.91710231e-05|0.00%|6.685466e-06|2.393437e-05|2.753795e-05|5.098123e-05|
|c|s21|bs1|144|1.44989022e-09|100.00%|3.891102e-11|4.568271e-10|6.666995e-10|1.18516e-09|
|c|s21|k2|144|5.178388e-05|0.00%|6.358473e-06|2.249296e-05|3.267519e-05|4.970326e-05|
|c|s21|k4|144|6.77005503e-05|0.00%|7.707246e-06|2.695103e-05|3.678238e-05|6.200915e-05|
|c|s21|k8|144|6.71449532e-05|0.00%|7.96355e-06|2.955565e-05|3.597953e-05|6.513661e-05|
|c|s21|mixed-size-k8|144|8.32543979e-05|0.00%|8.109194e-06|3.432791e-05|4.178941e-05|7.054398e-05|
|c|s3|bs1|144|1.44989026e-09|100.00%|3.891096e-11|4.568271e-10|6.666993e-10|1.18516e-09|
|c|s3|k2|144|5.178388e-05|0.00%|6.358473e-06|2.249296e-05|3.267519e-05|4.970326e-05|
|c|s3|k4|144|6.77005503e-05|0.00%|7.707246e-06|2.695103e-05|3.678238e-05|6.200915e-05|
|c|s3|k8|144|6.71449532e-05|0.00%|7.96355e-06|2.955565e-05|3.597953e-05|6.513661e-05|
|c|s3|mixed-size-k8|144|7.90157048e-05|0.00%|8.509287e-06|3.123572e-05|4.096004e-05|6.679554e-05|

各来源判读：{"b": false, "c": false}。全部矩阵完成才允许通过结论。

|来源|维度|取值|失败/总数|
|---|---|---|---:|
|b|batch|bs1|0/720|
|b|batch|k2|720/720|
|b|batch|k4|720/720|
|b|batch|k8|720/720|
|b|batch|mixed-size-k8|720/720|
|b|material|CrI3|1280/1600|
|b|material|NiBr2|1600/2000|
|b|shape|d21|576/720|
|b|shape|d22|576/720|
|b|shape|d33|576/720|
|b|shape|s21|576/720|
|b|shape|s3|576/720|
|c|batch|bs1|0/720|
|c|batch|k2|720/720|
|c|batch|k4|720/720|
|c|batch|k8|720/720|
|c|batch|mixed-size-k8|720/720|
|c|material|CrI3|1280/1600|
|c|material|NiBr2|1600/2000|
|c|shape|d21|576/720|
|c|shape|d22|576/720|
|c|shape|d33|576/720|
|c|shape|s21|576/720|
|c|shape|s3|576/720|

旧尾组重跑（真实4、配置容量8）：

|结构|校正|hopping μeV|H相对差|首个分母偏离层/扇区|首个输入Qreal偏离层/扇区|
|---|---|---:|---:|---|---|
|99|legacy|3641.49085|0.0121600336|nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm/E|nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm/E|
|92|legacy|3641.7426|0.0121456818|nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm/E|nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm/E|
|95|legacy|3642.10398|0.0121403271|nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm/E|nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm/E|
|89|legacy|3609.1451|0.0121532717|nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm/E|nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm/E|
|99|a|50.5537837|1.10813154e-05|nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm/E|nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm/E|
|92|a|55.3487093|5.26363945e-06|nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm/E|nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm/E|
|95|a|49.1206287|1.05013897e-05|nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm/E|nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm/E|
|89|a|47.3853721|4.57116853e-06|nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm/E|nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm/E|
|99|b|50.5537837|1.10813154e-05|nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm/E|nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm/E|
|92|b|55.3487093|5.26363944e-06|nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm/E|nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm/E|
|95|b|49.1206287|1.05013897e-05|nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm/E|nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm/E|
|89|b|47.3853721|4.57116852e-06|nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm/E|nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm/E|
|99|c|50.5537837|1.10813155e-05|nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm/E|nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm/E|
|92|c|55.3487093|5.26363936e-06|nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm/E|nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm/E|
|95|c|49.1206287|1.05013896e-05|nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm/E|nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm/E|
|89|c|47.3853721|4.57116861e-06|nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm/E|nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm/E|

旧最差95：本次legacy=3642.10397509 μeV，旧表=3642.1039750873133 μeV。逐层真实/填充边数、c_real、旧容量倍数与分母差见tail-diagnostic.json。

审计为无损xz归档；每个归档已完整解压并核验原始H的SHA256。可用 xz -dc FILE.h5.xz 还原逐字节相同的原始H。配额锁与保守预留控制/share新增不超过20GiB。

失败清单：failures.csv（全部保留，无剔除）；全部组合：all-rows.csv。逐层E/O、真实/填充边数及c_real：各模型 *-receipt.json。

旧C异常结构为NiBr2-G160-short/95，旧hopping MAE=3642.1039750873133 μeV；其batch=[99,92,95,89]，旧程序使用容量8而真实结构只有4。新程序按真实边数，不按容量计算c_real。

训练校准与验证严格隔离：(b)训练16结构、(c)全部训练结构。混合batch仍使用全batch逐扇区归一化，故校准常数并不能保证每个不同结构的归一化统计相同；此点须以测量失败清单验证。

只用CPU/fp64/complex128、无训练、无DFT、不改旧结果、不更新HANDOFF。原始H统计后删除，每模型保留一个审计结构；各模型deletion-manifest.json记录删除路径、大小、SHA256和统计文件。开始/结束SHA256见各模型目录。

额外预声明尾组：12项，H阈值失败12项，全部保留在tail-failures.csv；与10800项主矩阵分别计数。

内存修复：新增流式消费者，每次至多8个展开输入，逐结构解码、统计和释放H；金标准仅在节点本地暂存。旧部分结果原样保留，补跑结果经键集合与重复项数值核验后合并。开始/结束SHA256还与原始全量开始时的清单逐项比较。

|内存预检模型|最大进程树RSS GiB|父进程峰值RSS GiB|数值等价检查|
|---|---:|---:|---|
|NiBr2-G160-short|53.347|2.422|通过|
|CrI3-G160-short-seed42|56.419|2.202|通过|

逐层资源和哈希记录见 memory-pilot/、repaired-full/；合并清单见 repaired-merged/。未取消、暂停或修改旧作业。

真实边特征张量定位（各E/O扇区，首次相对Frobenius差>1e-8；按层调用顺序）：

|结构|方案|首个输入偏离|首个输出偏离|
|---|---|---|---|
|99|legacy|nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm/E (0.03101236)|nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm/E (0.3410713)|
|92|legacy|nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm/E (0.03216979)|nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm/E (0.3409877)|
|95|legacy|nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm/E (0.03230284)|nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm/E (0.3409811)|
|89|legacy|nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm/E (0.0313226)|nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm/E (0.3409735)|
|99|a|nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm/E (9.687614e-06)|nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm/E (0.0001030892)|
|92|a|nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm/E (1.961295e-06)|nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm/E (2.389635e-05)|
|95|a|nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm/E (7.436828e-06)|nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm/E (3.378546e-05)|
|89|a|nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm/E (3.576822e-06)|nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm/E (4.54002e-05)|
|99|b|nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm/E (9.687614e-06)|nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm/E (0.0001030892)|
|92|b|nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm/E (1.961295e-06)|nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm/E (2.389635e-05)|
|95|b|nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm/E (7.436828e-06)|nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm/E (3.378546e-05)|
|89|b|nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm/E (3.576822e-06)|nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm/E (4.54002e-05)|
|99|c|nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm/E (9.687614e-06)|nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm/E (0.0001030892)|
|92|c|nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm/E (1.961295e-06)|nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm/E (2.389635e-05)|
|95|c|nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm/E (7.436828e-06)|nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm/E (3.378546e-05)|
|89|c|nn_main_net/nn_mag_tail/nn_joint_blocks/1/nn_edge_update/norm/E (3.576822e-06)|nn_main_net/nn_mag_tail/nn_joint_blocks/0/nn_edge_update/norm/E (4.54002e-05)|

来源(a)在混合batch中取各成员自身Qpad的平均，保留旧实现的全batch归一化。真实边平方和也在全batch平均；单个Qpad参考常数不能同时恢复不同结构各自的完整分母。bs=1的同结构平铺验证只覆盖单结构条件。

完整逐层逐扇区输入/输出Frobenius差和最大绝对差见 layer-diagnostic-v3/NiBr2-G160-short/tail-tensor-diff.csv。原始捕获张量统计后已删除。
