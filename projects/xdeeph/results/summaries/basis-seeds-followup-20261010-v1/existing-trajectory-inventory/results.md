已有6条训练轨迹的 MAE/DTR 已逐 epoch 盘点。旧 DTR 为 se-taylor-v1，不与 wide DTR 混合。

CrI3 没有 overlap S，当前数据无法计算价带交换比值，因此不能给出三指标综合最佳。NiBr2 G96/G128 的10个已有 checkpoint 已纳入新 CPU 交换/onsite 测量，完成后补充三指标排名。当前仅提供 MAE/DTR 等权平均排名的暂定点，未宣称三指标最优。

另盘点12条已知seed轨迹的132个保留checkpoint与3258个validation MAE历史点，见seed-checkpoint-inventory.csv和seed-validation-history.csv。DTR只有现成的best wide结果时仅填对应epoch；其余明确留空，没有补造三指标排名。
