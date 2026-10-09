# CrI3 重叠矩阵 S 重建记录

检查时间：2026-10-09 14:38:36 CST。项目：`/share/lws/projects/xdeeph`；主机：`qdd10nbj06c04`。

**停止在第 1 步：在已检查的可读范围内，没有找到可用的 OpenMX / openmx_postprocess、OpenMX PAO/VPS 数据库或 DeepH 直接生成 S 的 CLI。** 按“任何一步失败就停下汇报”执行，不进入第 2–4 步。下述“未找到”仅针对检查范围，不声称整个服务器不存在这些资源。

## 步骤结果表

| 步骤 | 状态 | 结果与证据 |
|---|---|---|
| 1. 工具与数据库查找 | 查找完成；执行前提不满足，停止 | PATH、module 和下述可读软件/组内目录未找到 OpenMX / openmx_postprocess 或 `.pao` / `.vps` / DFT_DATA 数据库。DeepH CLI 无直接计算 S 的命令。官网源码可访问，个人目录 CPU 编译具备基础条件；未下载源码包、未安装、未编译。 |
| 2. 截断半径反推 | 未执行 | 第 1 步阻塞；没有统计最长边/缺失边，没有推出 Cr、I、Ni、Br 的半径区间。示例 Cr6.0、I7.0、Ni6.0、Br7.0 未被确认为实际基组。 |
| 3. 两个 NiBr2 结构验证 | 未执行 | 没有计算 S、转换 19×19 块或尝试数据库版本；最大绝对误差未知，≤1e-5 门槛未通过。 |
| 4. CrI3 `74_9` 重建与能带 | 未执行 | 第 3 步未通过；边一致性、Hermitian 性、最小本征值、Γ 点/路径能隙、累计态数及半芯态分布均未知。未开展电子数候选推断。 |
| 5. 汇报并停止 | 完成 | 本文件记录查找范围、工具限制及编译可行性；任务已停止。 |

## 第 1 步：只读查找结果

### 软件、module 与共享目录

- `command -v openmx openmx_postprocess deeph`：当前 PATH 中均无对应可执行文件；项目规定的 DeepH 绝对路径可用。
- `module avail`：只列出基础 module，以及 `apptainer/1.2.4`、`cuda/12.8`、`cuda/12.9`、`cuda/13.0`、`intel-mpi/2021.17`、`intel-oneapi/2025.3`、`ompi/4.1.7`；没有 OpenMX module。未加载 CUDA module。
- 用 `rg --files --hidden --no-ignore` 及针对性目录检查查找名称含 `openmx` / `OpenMX` 的文件、`*.pao`、`*.vps`、`*DFT_DATA*`。范围包括 `/apps`、`/opt`、`/usr/local`、`/usr/bin`、`/data/apps`、`/share/lws/software`、`/share/lws/environments`、`/home/lws/software`、组内 `/share/DeepH-pack`、`/share/deeph`、`/share/openmx-datasets`、`/share/ham-force`、`/data/home/deeph/software/calc`、`/data/home/deeph/software/env` 和 `/small_file/home/deeph` 的可读部分。大型 cache、图缓存、模型、node_modules 等无关目录在部分检索中排除；未对整机全部文件作穷尽检索。
- `/share/openmx-datasets` 只有 Al、MoS2、graphene 的 OpenMX 数据集目录，名称本身不是软件或 PAO/VPS 数据库的证据。共享计算软件目录 `/data/home/deeph/software/calc` 有 FHI-aims、DeepH 发行包等，未发现 OpenMX。
- 相关名称命中包括 `/share/ham-force/skd_stage/alamode/tools/interface/OpenMX.py`、`/small_file/home/deeph/magnet/xDeepH-main/xdeeph/process_data_tools/openmx_get_data.jl` 和若干数据集 split 文件；这些命中不提供已确认的 overlap 计算引擎，也不是 PAO/VPS 文件。
- 项目保存的 `control/server-files/index.json` 中未找到含 OpenMX、DFT_DATA、`.pao`、`.vps` 的记录；旧索引只能补充定位，不能证明当前整机没有安装。
- 权限限制：`/data/home/deeph` 顶层不可列目录，但已知的 `software/calc`、`software/env` 可检查；`/opt/cloudwalker` 的部分内部目录、`/share/uv-python` 的一个 Python 目录、部分组内临时目录及 `/share/ham-force/B2_MoS2_aims` 不可读取。没有尝试绕过权限。未找到 DFT_DATA19 或更早版数据库，无法确认不可读范围的内容。

### DeepH overlap 功能

使用项目环境 `/share/lws/environments/deeph/bin/deeph`，设置 `CUDA_VISIBLE_DEVICES=''`、`JAX_PLATFORMS=cpu`、`PYTHONDONTWRITEBYTECODE=1`，只运行 help：

| 命令 | 实际输出含义 |
|---|---|
| `deeph --help` | train、infer、graph、basis、model、jit、profile、completion；没有独立 overlap 计算命令。 |
| `deeph basis --help` | 仅有 `fitting`。 |
| `deeph basis fitting --help` | 将已有 `species.h5` 数值径向轨道拟合为 GTO；需要输入径向函数，不能据此直接获得与训练数据匹配的 S。 |
| `deeph graph --help` | build、convert、inspect。 |
| `deeph graph build --help` | 从已有 DFT 计算构建图；不是根据结构直接生成 OpenMX S 的命令。未运行 build。 |

安装包的 `DEFAULT_FITTING.toml` 提到同一角动量不同 zeta 的 GTO overlap 正交约束，且明确 OpenMX NAO 本身并非严格正交。这是拟合内部约束，不能当作精确原始 NAO 实空间 S 计算功能。安装包 Python 源码受到混淆/保护，不能仅凭文本检索否定全部内部能力；本次未确认可直接用于该任务的接口。

### 下载与个人目录 CPU 编译可行性（只评估，不安装）

**可以从当前主机访问官方源码，个人目录 CPU 编译具备基础条件；成功编译尚未验证。**

- [官方软件下载页](https://www.openmx-square.org/download.html) HTTP 200，列出 CPU 源码 OpenMX 4.0（2026-04-26）及 3.9（2019-12-03）、3.8。当前官网最新为 4.0；不能把软件版本等同于 PAO/VPS 数据库版本。
- [openmx3.9.tar.gz](https://www.openmx-square.org/openmx3.9.tar.gz)：仅 HEAD 请求，HTTP 200，Content-Length = 166014953 bytes。
- [openmx4.0.tar.gz](https://www.openmx-square.org/openmx4.0.tar.gz)：仅 HEAD 请求，HTTP 200，Content-Length = 190940754 bytes。
- 本机 GCC / GFortran 11.4.0 可用；`/data/tmp/dev260723/install/ompi/bin/` 有 mpicc/mpif90；`/data/apps/intel/2025.3.1/mpi/2021.17/bin/` 也有 MPI 编译器包装程序；Intel icx/ifx 可执行文件存在。
- `/data/apps/intel/2025.3.1/mkl/2025.3/` 有 FFTW 接口头文件、CPU MKL、ScaLAPACK 和 MPI BLACS 库。当前默认动态库环境未确认完整系统 FFTW/LAPACK 开发依赖，应在实际编译时选择匹配的 MPI、CPU 数学库及整数 ABI。
- [OpenMX 3.9 官方 MPI/OpenMP 编译说明](https://www.openmx-square.org/openmx_man3.9/node8.html) 可访问，说明在 source/makefile 指定 CC、FC、LIB。未来若获准安装，可将源码、数据库和可执行文件全部放在个人新目录，例如 `/share/lws/software/openmx-s-reconstruction/`，不覆盖任何现有软件或数据。此次没有创建该目录。
- 未下载源码压缩包、未解包、未编译或安装依赖；只读取官网网页和源码包 HTTP 响应头。源码包内容及 DFT_DATA19 / 更早版本的数据库获取方式与完整性仍未核验。

## 数据与执行边界

只读参考了现有 `c0.md`、`dft-source.md`、`source_audit.json` 等定位信息。C0 记录 CrI3 `74_9` 为索引 700，NiBr2 `181` 为索引 91；本次没有加载或修改图缓存。未运行 SCF、重训练、推断或任何 S/能带计算，未提交任何调度任务，未使用 GPU。唯一有意新增的项目文件是本报告；原始数据和旧结果保持原样。

**可信性判断：尚未生成并通过 NiBr2 逐元素验证的 CrI3 重建 S，因此目前不能认定重建 S 可信。**
