# Onsite 校正线收口（仅汇总，无重算）

引用 [onsite-shift-correction-20261017-v1](../onsite-shift-correction-20261017-v1/report.md) 与 [onsite-shift-diagnosis-20261017-v2](../onsite-shift-diagnosis-20261017-v2/report.md)：在旧能带和J定义下，逐结构DFT onsite标量oracle能修好到第一轮预设标准（10/10模型通过；“修好”不表示所有J严格等于DFT），而可部署的full校正仅1/10通过。两轮手工特征分别加入磁矩点积/局域不变量和SOC方向、各向异性/DM/手性项，仍未可靠学出几何内磁构型相关平移。

Ni d 的full方案嵌套CV R²最高0.244843，约0.245（若包括消融，without_chirality为0.248145）；CrI3 I p/s约0.0065–0.0192，接近0。CrI3几何均值oracle几乎不改善J，而几何内oracle解释几乎全部完整oracle改善；3/4模型通过v2预设的联合判据，B16-short因Cr d R²=0.145未通过该联合判据，不能写成4/4一致成立。

这些结果支持旧能带和定义下的误差定位及当前特征不足，不能证明该平移主导物理交换。用户授权后已完成非共线冻结交换场响应及oracle；新定义下的结论见本实验report.md和lkag-oracle.csv，不由上述旧能带和结论外推。
