已完成66个checkpoint（每组10个周期点＋1个best）；CPU N3 fp64、batch_size=1、float64磁矩输入。NiBr2为300 train＋100 validation；CrI3为196 validation和原4结构×2切向DTR。每行首→末为最早／最晚保存epoch；MAE来自新推理复数模长误差。

![epoch轨迹](epoch-trajectories.png)

| 模型／seed | validation MAE 首→末 | 交换或DTR学习阶段 | Br／Ni onsite价带缺口贡献，或与Br学习的重合 |
|---|---:|---|---|
| NiBr2 G96／43 | 2.28e−4→3.07e−5 | 比值0.014→0.558；330–594恢复；MAE净降幅80%在396，交换净增幅80%在594 | Br 0.03068→0.01378；Ni 0.05940→0.02779；Br从132后逐步缩小 |
| NiBr2 G96／44 | 2.37e−4→3.03e−5 | 比值1.197→0.669；66–330剧烈非单调，396–594缓慢恢复；MAE净降幅80%在330 | Br 0.02259→0.00756；Ni −0.04260→0.02263；Br在66–198主要缩小，随后反弹 |
| CrI3 G128／43 | 3.52e−4→4.78e−5 | DTR 7.87e−7→1.35e−4；最大上升198–231 | 同训练进度对应NiBr2 387–452：比值升0.073，Br贡献降0.00713，重合 |
| CrI3 G128／44 | 3.55e−4→4.71e−5 | DTR 3.16e−7→3.95e−5；最大上升99–132 | 对应NiBr2 194–258：比值降0.735，Br贡献升0.00538，不重合 |
| CrI3 G160／43 | 3.33e−4→4.54e−5 | DTR 2.69e−6→5.04e−5；最大上升33–66 | 对应NiBr2 65–129：比值升0.225，但Br贡献升0.03251，不重合 |
| CrI3 G160／44 | 3.29e−4→4.60e−5 | DTR 4.19e−6→8.87e−5；最大上升99–132 | 对应NiBr2 194–258：交换回退且Br贡献增加，不重合 |

结论：seed43的价带交换恢复晚于MAE主要下降，但seed44不支持统一的晚期学习阶段，而DTR上升与Br onsite学习仅部分重合，不能据此认定共同机制。

口径：交换比值为train300全样本Huber、纯方向双特征＋截距、排序能带109–288的J1+J3模型／DFT；onsite贡献为共享Huber权重的一阶价带误差J13系数（原始能量单位，推断eV），Br与Ni并不穷尽全部块，完整hopping、总占据能量和validation拟合均归档。不同材料训练终点为661／338，时间对应按epoch／各自final epoch线性插值；此为描述性比较。表中MAE80%使用首个至末个保存checkpoint的净降幅，交换80%使用净增幅，不能解释为达到DFT80%。价带一阶余项相对L2为0.062%–1.228%，共享块加和最大误差1.11e−16；四组CrI3 best DTR精确复现旧结果，NiBr2 best交换比值复现旧结果。旧结果及HANDOFF hash未变。

数据：[逐checkpoint指标](checkpoint-summary.csv)、[交换拟合](band-exchange-Huber.csv)、[块贡献](onsite-contributions.csv)、[分解误差](attribution-closure.csv)、[时段](timing-summary.json)、[核验](verification.json)。当前任务可重算推理HDF5仅在完整能谱、MAE、分解量、SHA256和精确重算配置归档后逐文件清理；清理已停止，原checkpoint和旧结果未删除或修改。
