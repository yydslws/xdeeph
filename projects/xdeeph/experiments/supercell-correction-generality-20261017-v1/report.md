无需被测结构自身参考的方案(b)/(c)均不通用：已在NiBr2混合batch尾组出现H相对差约1.05×10⁻⁵；完整主矩阵仍在运行。

完成组合 0/10800；失败 0。金标准和阈值见 control/predeclared.md。CrI3基准为来源原始2×2（32原子），NiBr2为3×3（27原子）。

|参考来源|形状|batch|n|最大H相对差|通过率|p50|p90|p95|p99|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|

各来源判读：{"b": false, "c": false}。全部矩阵完成才允许通过结论。

|来源|维度|取值|失败/总数|
|---|---|---|---:|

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

已完成的额外尾组12项均未通过H≤1e-8阈值（来源a/b/c各4项），见 tail-failures.csv。此反例已否定通用性；不同维度的完整失败率与分位数仍待主矩阵完成。
