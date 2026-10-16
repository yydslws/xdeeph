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

编译成功：2026-10-16。可执行文件：`/share/lws/environments/openmx-3.9-overlap/openmx3.9/source/openmx`。动态链接检查无缺失库，使用 Intel MPI 2021.17、MKL 2025.3 提供 LAPACK/ScaLAPACK/FFTW 接口，以及系统 HDF5 1.10.7。编译器为 gcc/gfortran，MPI wrapper 位于 `/data/apps/intel/2025.3.1/mpi/2021.17/bin/`。

可重现安装脚本：`control/build-openmx.sh`。核心选项：C `mpicc -O2 -fopenmp -fcommon -fgnu89-inline`，Fortran `mpif90 -O2 -fopenmp -fallow-argument-mismatch`；链接 MKL lp64、sequential、core、scalapack_lp64、blacs_intelmpi_lp64 和 `libhdf5_serial.so.103`。首次并行 make 暴露上游 Fortran module 依赖不完整，改串行；首次链接缺少 `Spherical_Bessel2` 的外部定义，给该翻译单元加 `-fgnu89-inline` 重编译后解决。复现脚本统一加此选项，并串行 `make -j1 openmx`。构建日志 `control/build-openmx*.log` 保留。

没有运行普通 OpenMX 或 DFT 自洽。验收使用 overlap-only 可执行文件在 CPU Slurm 作业内执行，入口为 `control/validate_overlap.py`。实际 PAO/VPS 配对：`Cr6.0-s3p2d1 / Cr_PBE19`、`I7.0-s3p2d2 / I_PBE19`、`Ni6.0H-s3p2d1 / Ni_PBE19H`、`Br7.0-s3p2d2 / Br_PBE19`。从 VPS 文件头确认价电子数分别为 14、7、18、7。
