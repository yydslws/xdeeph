# B项补充预注册：在新增窗口结果生成前固定

本文件补齐原predeclared.md中未详细定义的能带分段，不修改原预注册与已运行pilot。

- 全量脚本为新增diagnosis_full.py、submit_full.py、finish_full.py；旧v1和v2原脚本均不改。
- CrI3的主判据继续使用全部占据带1–280，后续同类onsite校正统一沿用；113–280仅作辅助诊断。理由是保持v1比较口径、纳入全部占据态，避免依据改善程度挑窗口。不能先验忽略半芯自旋响应。
- 两者都只是Kohn–Sham带能量的有效J，并不等于含双计数等项的DFT总能量交换。没有总能量映射，不能判定哪个数值代表真实交换。
- 在每个模型、每个validation结构的同一次广义本征求解中，分别累加1–112、113–280和1–280。三个窗口沿用同一几何固定效应设计，逐结构能量与J的可加性均验证。
- 在完整scalar oracle之后分解DFT−oracle残差；全部旧类别一阶贡献和直接替换均计算三个窗口。原oracle残余超额定义为J_oracle−J_DFT；干预变化定义为J_replaced−J_oracle。
- 类别覆盖I s半芯、Cr s/p半芯、所有onsite轨道交叉项、剩余轨道非标量和自旋项以及hopping；不以类别名称中的scalar代指整体δS。
- bootstrap按结构配对2000次、seed=20261017，同一抽样同时作用于所有窗口。报告各窗口未校正、完整oracle与学习器J比值及区间，以及oracle残余ΔJ和分类贡献。
- 审计保留修正：NiBr2无labels阶段，非pilot模型在evaluate首块保留一个完整结构H；CrI3在labels首块保留。每个模型仍只保留一个审计结构。
- 既有两个pilot均通过原定1e-8门槛后，全量才允许提交。失败依赖的后续任务使用Slurm kill-on-invalid-dep，最终汇总按afterany运行，不能把缺失结果标为成功。

补充pilot秩核对：原CrI3首20结构有17个几何，几何内设计秩上限3，小于4个待拟合参数；新增rank pilot按validation ID的几何重复数取20结构，不按能量或标签选样。原作业不取消、不修改。替代通过后，原失败pilot的统计与失败receipt永久保留，仅删除其本轮生成且逐项核验的原始H。
