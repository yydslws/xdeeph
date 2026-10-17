# 全量充分并行（用户追加要求）

用户要求“给全量充分并行”。仅替换尚未启动的粗粒度全量提交入口25120；保留正在运行的pilot、分窗口核验以及原pilot的核验清理。记录见parallel-replacement.json。不修改旧实验结果、原v2脚本或HANDOFF。

- 1,384个验证结构各一个任务：NiBr2为6模型×100，CrI3为4模型×196。
- 学习拆成252个独立任务：NiBr2为6模型×5方案×1类别×6阶段=180；CrI3为4模型×1方案×3类别×6阶段=72。六阶段是五个外层折及一次完整train集重拟合；每阶段仍完整执行原五折内层超参数搜索。合并前检查每训练行恰有一次外层预测。
- CrI3的784个oracle后分解任务与学习同时运行，单结构同时保存其紧凑标签。后续学习校正的验证直接复用这批DFT/未校正/oracle能量及分解统计，避免重复分解。oracle几何均值依旧仅供oracle，学习器只接触原train标签和input特征。
- 按模型并行进行2000次bootstrap，最终仅串行组装报告和核验SHA256。
- 所有新任务申请1 CPU并用srun绑定CPU，BLAS/OMP/MKL及推理子进程均固定1线程。小学习任务2GiB，大学习任务8GiB，oracle分解10GiB，验证8GiB。数组不设并发上限，由Slurm依CPU与内存调度；仍排除qdd10nb24a01g1，不申请GPU。
- 单结构任务在节点scratch中生成H并统计，预约1GiB本地空间；磁盘不足通过原Reservation等待。每模型只保留原定一个完整审计结构。共享新增总量仍受20GiB限制。
- 两材料pilot均须通过原1e-8门槛；新增并行等价核验使用真实train子集，逐项比较原learn.fit与分折合并流程的超参数、选定算法、CV预测、各算法CV R²及部署模型预测（容差1e-10）。既有分窗口核验也必须通过。
- 参数网格、五折划分、随机种子、Scaler训练边界、特征定义、能带窗口、J拟合、验证split及bootstrap次数均保持原预注册。仅执行粒度和依赖关系改变，不使用降低精度或减样本来提速。

提交记录：parallel-submission.json；新代码起止核验：sha256-parallel-before.json / sha256-parallel-after.json；全量门槛：parallel-gate.json。
