# 2026-10-27 开跑前冻结规则
仅NiBr2 G96-long seed42；先pilot，全门槛通过再实际提交正式训练。CrI3不提前训练。
读取basis_semantics.py（其内容仅为basis数语义）；自旋/轨道顺序额外以physical_consistency.decode_graph_labels的(spin_row,spin_col,orbital_row,orbital_col)为依据，Ni d索引9:14。H矩阵是spin-major，公式对应I⊗A0+Σσa⊗Aa（与orbital-major的A⊗σ置换等价）。
仅Ni onsite d 10×10的自旋相关部分乘w，自旋标量不变；其他元素、hopping、overlap、magmom、mask、edge_key及所有其他数组逐字节不变。原训练集绝对复数误差中该部分份额f（投影后自旋相关矩阵L1/全物理矩阵L1），w=2**ceil(log2((1-f)/f))，至少为2；记录监督mask份额作为补充。
pilot硬门槛：全部300训练结构编码/解码最大误差严格0、非目标字节不变；Hermitian在原标签数值精度内；至少5结构、5联合自旋/空间旋转，spin-l=1与orbital-l=2联合表示检验，双精度相对误差≤1e-12；时间反演iσy K与缩放对易，≤1e-12。标签complex64量化测试单独报告，不能以近似代替逐位还原。若原dtype失败，可测试complex128编码，但仅当全部标签严格还原且训练config仍一致才允许继续；不得引入残差旁路或改变解码公式掩盖失败。
代数门槛任一失败即停止训练，不消耗训练pilot；这是失败门槛，不是“物理无效”。全部通过后小训练至少5 epoch，loss首末窗口下降且解码MAE有限且不超过原同类初始化误差10倍，再按旧onsite-weighted原config、split、seed42、初始化、661epoch上限、加权验证best规则正式训练。
评估原4+seed20261027从validate排除原4后无放回抽20，模型/DFT同response.py；MAE、磁性onsite标量/矢量、hopping；完整K、冻结场J1–J3/DFT、带能量J13/DFT；360°单矩转动≥128点，≥9阶傅里叶RMS/验证误差，不用DTR。2000结构配对bootstrap95%区间。
有效：转矩中位误差下降≥30%，全矩阵MAE上升≤5%，冻结J1–J3各在[.98,1.02]，傅里叶比值<1%；部分有效：转矩下降≥30%而任一其他条件不满足；无效：转矩下降<30%。带能量J不进入判读。pilot失败时不强行归入这三类，报告尚不可判读/门槛失败及未完成项。
所有历史数据保护；每模型保留审计结构所有扰动原始输出。
