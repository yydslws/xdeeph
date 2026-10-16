# CrI3 的 100 套几何重叠矩阵 S

每个 `<几何前缀>.npz` 对应图中相同前缀的所有磁构型。原始图索引和完整结构 ID 在 `../control/groups.json`。

- `keys`：(E,5)，`(Rx,Ry,Rz,i,j)`，原子编号从 0 开始，与原图 H 的块集合严格一致。
- `counts`：每个原子的空间轨道数，Cr=14，I=19。
- `entries`：所有空间 S 块按 C-order 展平拼接，float64；第 e 块为 `entries[bounds[e]:bounds[e+1]].reshape(counts[i],counts[j])`。
- `bounds`：长度 E+1 的拼接边界。
- `pos`、`lattice`、`elements`：本套几何的坐标（Å）、晶格（Å）、原子序数，沿用原图顺序。

空间轨道顺序已从 OpenMX 转为图的顺序：14 轨道使用 `[0,1,2,4,5,3,7,8,6,11,13,9,12,10]`，19 轨道再接 `[16,18,14,17,15]`；双侧均使用该索引排列，不进行相位拟合或缩放。

自旋提升时，每个原子对的空间 S 块提升为 `block_diag(Sij,Sij)`；全局采用 atom-major、原子内 spin-major 顺序。Bloch 相位为 `exp(2πi k·R)`。

OpenMX 仅执行 overlap-only 路径（在输出 OLP 后退出，不做 DFT 自洽）。Cr6.0-s3p2d1 / Cr_PBE19，I7.0-s3p2d2 / I_PBE19。每套输入和日志保存在 `../tasks/overlap-<前缀>/`，四点检查和资源实测收据为该目录的 `receipt.json`。

这些 S 是持久实验数据，供后续 CrI3 能带计算复用。
