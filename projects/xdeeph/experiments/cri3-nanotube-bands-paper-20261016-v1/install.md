# OpenMX overlap-only 安装记录（进行中）

目标安装路径：`/share/lws/environments/openmx-3.9-overlap/`，不在 GitHub 同步项目内。

登录节点：qdd10nbj06c04。模块和可读软件目录未发现已有 OpenMX；`/data/home/deeph` 根目录不可列举，但指定图路径可读。未将这一权限限制表述为该用户所有目录不存在 OpenMX。

来源：
- https://github.com/mzjb/overlap-only-OpenMX ，commit `c8bd8f4e01f9f19868bf2928671c21b12272a6f7`。
- https://www.openmx-square.org/openmx3.9.tar.gz ，官方 OpenMX 3.9 / DFT_DATA19。
- https://www.openmx-square.org/bugfixed/21Oct17/patch3.9.9.tar.gz ，官方 3.9.9 补丁。
- 系统 HDF5 1.10.7 运行库，Ubuntu 同版本 libhdf5-dev 软件包仅解包到此安装目录，不修改系统。

上游 README 要求将 `overlap_only_patch/openmx.c`、`truncation.c` 覆盖原版源码，然后链接 HDF5。当前上游实际输出 `output/overlaps_<MPI rank>.h5`，键为 `[Rx,Ry,Rz,i,j]`、原子从 1 开始，使用 OpenMX 轨道顺序，并非附件中所称的 `overlap.scfout`。输出直接写 OLP[0]，没有单位转换；主程序在 `Set_OLP_Kin` 和输出后退出，不进入 DFT 自洽。

编译完成和验证结果另行补充；本段不表示安装已经成功。
