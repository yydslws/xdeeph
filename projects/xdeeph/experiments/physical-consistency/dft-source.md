# C3：训练数据的 DFT 软件与参数来源

2026-10-08（Asia/Shanghai）。只读检查原始来源；未修改原始输入、图缓存、训练配置或模型，未准备/提交DFT计算。

当前未找到可与训练数据关联的原始DFT输入。下面所有DFT参数标“未知”；DeepH训练配置的[data.dft]部分、图类型、轨道数量或spinful字段不能证明DFT软件、SOC或具体计算参数。

| 参数 | CrI3 | NiBr2 | 证据/缺失原因 |
|---|---|---|---|
| 软件 | 未知 | 未知 | 未找到可关联训练数据的原始DFT输入 |
| 软件版本/编译信息 | 未知 | 未知 | 未找到可关联训练数据的原始DFT输入 |
| 交换关联泛函 | 未知 | 未知 | 未找到可关联训练数据的原始DFT输入 |
| SOC | 未知 | 未知 | 未找到可关联训练数据的原始DFT输入 |
| 自旋极化/非共线设置 | 未知 | 未知 | 未找到可关联训练数据的原始DFT输入 |
| 原子轨道基组及截断半径 | 未知 | 未知 | 未找到可关联训练数据的原始DFT输入 |
| 赝势及版本/文件 | 未知 | 未知 | 未找到可关联训练数据的原始DFT输入 |
| 实空间/平面波能量截断 | 未知 | 未知 | 未找到可关联训练数据的原始DFT输入 |
| k点网格与偏移 | 未知 | 未知 | 未找到可关联训练数据的原始DFT输入 |
| SCF能量/密度收敛阈值 | 未知 | 未知 | 未找到可关联训练数据的原始DFT输入 |
| 展宽方法与宽度/电子温度 | 未知 | 未知 | 未找到可关联训练数据的原始DFT输入 |
| DFT+U设置 | 未知 | 未知 | 未找到可关联训练数据的原始DFT输入 |
| 约束磁矩方法与强度 | 未知 | 未知 | 未找到可关联训练数据的原始DFT输入 |
| 原始结构、超胞/真空及磁构型 | 未知 | 未知 | 未找到可关联训练数据的原始DFT输入 |
| 电子数/电荷与占据设置 | 未知 | 未知 | 未找到可关联训练数据的原始DFT输入 |

## 保存的路径证据

以下是可确认的来源路径记录，均为DeepH配置或项目说明，**不是原始DFT输入**。路径/hash只支持来源定位，不能把训练设置当作DFT参数。

| 证据文件 | 行号/字段 | 原文路径或事实 | SHA256 |
|---|---|---|---|
| /share/lws/projects/xdeeph/code/architecture_report.md | 211 | `inputs_dir = "PATH_TO_MUTABLE_INPUTS"` | 5b2d6462fe566705d18a61b94645261f7cf1b3cd7ea74d2dcc5ddced74d69d8c |
| /share/lws/projects/xdeeph/checkpoints/CrI3/capacity-scan-gaussian-n160-long/model/train.toml | 37 | `inputs_dir = "/share/lws/projects/xdeeph/code/CrI3"` | f32003e91a9d1ed026dc39eccdc3f4a2f68e428c53f33a2f84961240881d9a8e |
| /share/lws/projects/xdeeph/checkpoints/CrI3/capacity-scan-gaussian-n160-long/model/train.toml | 47 | `_path = "/share/lws/projects/xdeeph/code/CrI3/dft"` | f32003e91a9d1ed026dc39eccdc3f4a2f68e428c53f33a2f84961240881d9a8e |
| /share/lws/projects/xdeeph/checkpoints/NiBr2/capacity-scan-gaussian-n96-long/model/train.toml | 37 | `inputs_dir = "/share/lws/projects/xdeeph/code/NiBr2"` | 846dc2e0a50c5910bda2213160cbfd650714ed723e8dd67912040fe7c74a36dd |
| /share/lws/projects/xdeeph/checkpoints/NiBr2/capacity-scan-gaussian-n96-long/model/train.toml | 47 | `_path = "/share/lws/projects/xdeeph/code/NiBr2/dft"` | 846dc2e0a50c5910bda2213160cbfd650714ed723e8dd67912040fe7c74a36dd |
| /small_file/home/deeph/xDeepH/CrI3/train_xdeeph_so2_bilinear_best3_edgeex.toml | 11 | `inputs_dir = "/home/deeph/work/Wangzx/xDeepH"` | eaf682c9eeab6c59fe3ae6d926b24101b87bab04543bf8c684ff359f8f8b31bf |
| /small_file/home/deeph/xDeepH/CrI3/train_xdeeph_so2_bilinear_dir_short.toml | 11 | `inputs_dir = "/home/deeph/work/Wangzx/xDeepH"` | 9f3c88faadf1a947ce632821faed29e16f2320a474c71737d4db0a7d307d2eed |
| /small_file/home/deeph/xDeepH/CrI3/train_xdeeph_xeagle_short.toml | 11 | `inputs_dir = "/home/deeph/work/Wangzx/xDeepH"` | c79d7bc80d2eae0afbed566bb9e48d15a5d4128e1fe0017f0a34d14152690b0e |
| /small_file/home/deeph/xDeepH/NiBr2/train_nibr2.toml | 28 | `inputs_dir = "/home/deeph/work/Wangzx/NiBr2"` | bc407d813b72e802dc2fa272f8f1ec61d23b926df411ed53e305bbd22904e03f |
| /small_file/home/deeph/xDeepH/NiBr2/train_nibr2_best3.toml | 29 | `inputs_dir = "/home/deeph/work/Wangzx/NiBr2"` | b5131336fc37a298b03b50d2735e7ca28df52f54a22d7910201af4c644e26ea2 |
| /share/lws/projects/xdeeph/datasets/README.md | 13 | CrI3图源为/data/home/deeph/work/xDeepH/CrI3/graph | 51afece9fa17ba6ca8798980498821dd0f9b35a071c8c2bce93b9fbe99732fe1 |
| /share/lws/projects/xdeeph/datasets/README.md | 14 | NiBr2图源为/data/home/deeph/work/xDeepH/NiBr2/graph | 51afece9fa17ba6ca8798980498821dd0f9b35a071c8c2bce93b9fbe99732fe1 |
| /share/lws/projects/xdeeph/code/architecture_report.md | 228 | 保存的是训练图缓存；历史检查也未发现原始dft目录 | 5b2d6462fe566705d18a61b94645261f7cf1b3cd7ea74d2dcc5ddced74d69d8c |

## 实际查找范围与结果

- 当前训练配置指向的code/CrI3/dft、code/NiBr2/dft均不存在。
- 上游/small_file/home/deeph/xDeepH/{CrI3,NiBr2}/可访问，仅有graph和DeepH训练TOML；没有dft子目录。
- 上游训练TOML保存CrI3历史inputs_dir=/home/deeph/work/Wangzx/xDeepH、NiBr2=/home/deeph/work/Wangzx/NiBr2；原路径及对应/data/home/deeph/work/Wangzx路径均不存在。检查/data候选不表示已证明历史迁移。
- 在experiments、datasets、两材料code入口和保存的历史来源元数据范围搜索常见DFT原始输入文件名，未发现候选；没有遍历整机或不相关用户目录。
- 原始结构与SOC等仍未知。图缓存保存派生几何/磁矩/标签，可用于模型分析，不能替代原始DFT输入对体系设置的确认。

dft-source-evidence.json保存完整检查目录、文件hash、精确路径字段与检索模式；所有已读取配置/文档的检查前后SHA256相同。未知值没有用软件默认参数、文献或文件格式猜测补齐。

C3文档已完成；需要原始DFT输入、软件版本与基组/赝势文件后，才能确认与训练数据相同的DFT参考设置。本任务止于来源文档。
