# NiBr2 structure 111 source inventory

只读、限定 NiBr2 路径搜索；未遍历整个 /data。先检查 maxdepth 3 目录，再跟随 graph 软链接核对文件。

训练图（scan-definition.json 指定）：`/share/lws/projects/xdeeph/datasets/NiBr2-graph/NiBr2-mag.train-HSwithM.memory.npz`；真实路径 `/small_file/home/deeph/xDeepH/NiBr2/graph/NiBr2-mag.train-HSwithM.memory.npz`。

结构 ID=111，graph index=14，27 原子（9 Ni + 18 Br）；split `/share/lws/projects/xdeeph/checkpoints/NiBr2/capacity-scan-gaussian-n96/dataset_split.json` 中属于 `validate`，不属于 train/test。

文件列表及查询原始输出：


命令：`find /data/home/deeph/work/xDeepH/NiBr2 -maxdepth 3 -print`；exit=0
```text
/data/home/deeph/work/xDeepH/NiBr2
/data/home/deeph/work/xDeepH/NiBr2/graph
```


命令：`find -L /data/home/deeph/work/xDeepH/NiBr2 -maxdepth 3 -type f`；exit=0
```text
/data/home/deeph/work/xDeepH/NiBr2/graph/NiBr2-mag.train-HSwithM.memory.npz
```


命令：`find /small_file/home/deeph/xDeepH/NiBr2 -maxdepth 3 -print`；exit=0
```text
/small_file/home/deeph/xDeepH/NiBr2
/small_file/home/deeph/xDeepH/NiBr2/train_nibr2_best3.toml
/small_file/home/deeph/xDeepH/NiBr2/train_nibr2.toml
/small_file/home/deeph/xDeepH/NiBr2/graph
/small_file/home/deeph/xDeepH/NiBr2/graph/NiBr2-mag.train-HSwithM.memory.npz
```


命令：`ls -ld /home/deeph/work/Wangzx/NiBr2 /data/home/deeph/work/Wangzx/NiBr2 /small_file/home/deeph/work/Wangzx/NiBr2`；exit=2
```text
ls: cannot access '/home/deeph/work/Wangzx/NiBr2': No such file or directory
ls: cannot access '/data/home/deeph/work/Wangzx/NiBr2': No such file or directory
ls: cannot access '/small_file/home/deeph/work/Wangzx/NiBr2': No such file or directory
```


命令：`command -v openmx`；exit=1
```text
```


命令：`module avail 2>&1`；exit=0
```text
------------------------ /usr/share/modules/modulefiles ------------------------
dot  module-git  module-info  modules  null  use.own  

---------------------------- /data/apps/modulefiles ----------------------------
apptainer/1.2.4  cuda/12.9  intel-mpi/2021.17    ompi/4.1.7  
cuda/12.8        cuda/13.0  intel-oneapi/2025.3  
```


## 来源证据与缺失项

可访问的真实 NiBr2 目录仅有 graph/NiBr2-mag.train-HSwithM.memory.npz、train_nibr2.toml、train_nibr2_best3.toml。

两份配置原文注明数据为 `/home/deeph/work/Wangzx/NiBr2/dft`（500 结构，DeepH-pack 格式，已含 MAGCAR）；data.inputs_dir 为 `/home/deeph/work/Wangzx/NiBr2`。graph_type="HSwithM"、dataset_name="NiBr2-mag"、storage_type="memory"。这是配置中的来源记录，尚无建图日志证明具体命令。

上述历史路径及 /data、/small_file 的对应 Wangzx/NiBr2 路径均不存在。未找到结构 111 的 OpenMX Atoms.SpeciesAndCoordinates 输入、.scfout、.out/.std、hamiltonians.h5、overlaps.h5、MAGCAR 或原始预处理目录。未找到原始 OpenMX→DeepH 预处理配置/日志；不能据训练图反推 DFT 设置。

当前 shell：command -v openmx 无结果（exit 1）；module avail 无 openmx。因此当前环境未发现可用 OpenMX，路径/版本无法确认；没有运行任何 OpenMX 程序。

NPZ metadata entries:
```text
__info__:dataset_name.npy
__info__:graph_type.npy
__info__:dtype.npy
__info__:elements_orbital_map.npy
__info__:common_orbital_types.npy
__info__:common_orbital_num.npy
__info__:elements_fitting_map.npy
__info__:common_fitting_types.npy
__info__:common_fitting_num.npy
__info__:spinful.npy
__info__:node_num_list.npy
__info__:edge_num_list.npy
__info__:structure_num.npy
__info__:all_structure_id.npy
__info__:magmom_mean.npy
__info__:magmom_std.npy
```
