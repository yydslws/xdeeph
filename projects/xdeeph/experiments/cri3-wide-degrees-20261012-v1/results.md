5–20 度下，long 的 DTR 是 short 的 1.65–2.59 倍。之前的 66–348 倍主要出现在旧小角度拟合窗口，换到大角度后明显缩小，但这不能单凭本实验认定为浮点噪声。Gaussian 更光滑在 short 仍有支持，在 long 的 95% 区间跨过 1，不能再下统一结论。

720/720 个主任务完成；20 个桥接任务和20个旧协议桥接重测完成。旧协议 pilot 的 DTR、R、S、零点噪声、SNR、可靠标记逐项完全一致。全部GPU+CPU、N3 fp64、bs=1、float64 磁矩、complex128 输出；临时输入和原始输出均已删除。

大角度的 R 包含真实高阶物理项，所以 short 的 DTR 也会增大。long/short 是 long 在这条物理基线上多出来的相对残差。S 单独报告，SNR<10 的方向按原定义标记，未剔除。

|basis|旧 long/short（95%区间）|5–20度 long/short（95%区间）|
|---|---|---|
|G96|119.9 [56.9, 241]|2.045 [1.99, 2.108]|
|G128|348.2 [176.2, 681]|2.586 [2.146, 3.517]|
|G160|66.39 [33.8, 118.9]|1.961 [1.723, 2.405]|
|B12|97.11 [47.49, 250.9]|1.73 [1.467, 1.92]|
|B16|118.9 [89.73, 157.5]|1.749 [1.546, 2.156]|
|B20|82.14 [57.47, 117.3]|1.649 [1.075, 2.135]|

|stage|旧 Gaussian/Bessel（95%区间）|5–20度 Gaussian/Bessel（95%区间）|
|---|---|---|
|short|0.4096 [0.2651, 0.6419]|0.8428 [0.7706, 0.8916]|
|long|0.5857 [0.4513, 0.8052]|1.076 [0.9861, 1.183]|
short：整个95%区间低于1，支持Gaussian更光滑。
long：95%区间跨1，不能稳定判断哪一族更光滑。

比值<1 表示 Gaussian 的 DTR 更小。区间是给定三个 seed 的个别层级 bootstrap 95%区间，未做多重比较校正。2000次抽样、seed=20261010，先抽seed、再抽结构；basis和stage配对，与旧报告一致。

short seed=42：旧 G128 < B16 < G96 < G160 < B12 < B20；新 G160 < G128 < G96 < B20 < B16 < B12；排序改变=True。
short seed=43：旧 G128 < G96 < B20 < B12 < G160 < B16；新 G128 < G96 < B20 < B12 < B16 < G160；排序改变=True。
short seed=44：旧 G128 < G96 < G160 < B12 < B16 < B20；新 G128 < G96 < G160 < B12 < B16 < B20；排序改变=False。
short seed=geometric_3seeds：旧 G128 < G96 < G160 < B12 < B16 < B20；新 G128 < G96 < G160 < B20 < B12 < B16；排序改变=True。
short seed=seed_consistency：旧 ；新 False；排序改变=。
long seed=42：旧 G96 < B12 < G160 < B16 < B20 < G128；新 B20 < B12 < G96 < G128 < G160 < B16；排序改变=True。
long seed=43：旧 G160 < B20 < G128 < G96 < B12 < B16；新 B12 < B16 < G128 < G96 < G160 < B20；排序改变=True。
long seed=44：旧 G128 < B12 < G96 < G160 < B16 < B20；新 B20 < G160 < B16 < G96 < B12 < G128；排序改变=True。
long seed=geometric_3seeds：旧 G160 < G128 < G96 < B12 < B20 < B16；新 B20 < B12 < B16 < G160 < G96 < G128；排序改变=True。
long seed=seed_consistency：旧 ；新 False；排序改变=。

新协议 SNR<10：0/23040 个方向。R、S和SNR见 R-S-SNR-model-summary.csv。

桥接曲线中的每个角度点，是该六点共同三次拟合中正负两点的残差/响应贡献，不是拿两点单独拟合三次多项式。旧角度按实际磁矩逐方向换算；1/2/5和5/10/20用不同拟合窗口，5度重叠点可检查窗口影响。

![桥接曲线](/share/lws/projects/xdeeph/experiments/cri3-wide-degrees-20261012-v1/bridge-curves.png)

G160 bridge-old：0.07624度 long/short DTR=169.5，R=169.6，S=1；0.1906度 long/short DTR=108.7，R=108.7，S=1；0.3812度 long/short DTR=109.6，R=109.6，S=1。
G160 bridge：1度 long/short DTR=9.275，R=9.276，S=1；2度 long/short DTR=7.265，R=7.266，S=1；5度 long/short DTR=7.354，R=7.355，S=1。
G160 degrees：5度 long/short DTR=3.037，R=3.038，S=1；10度 long/short DTR=2.252，R=2.253，S=1；20度 long/short DTR=2.272，R=2.272，S=1。
B16 bridge-old：0.07624度 long/short DTR=301.8，R=301.8，S=1；0.1906度 long/short DTR=165.1，R=165.1，S=1；0.3812度 long/short DTR=164.5，R=164.5，S=1。
B16 bridge：1度 long/short DTR=10.94，R=10.94，S=1；2度 long/short DTR=7.654，R=7.655，S=1；5度 long/short DTR=7.797，R=7.797，S=1。
B16 degrees：5度 long/short DTR=2.727，R=2.727，S=1；10度 long/short DTR=2.075，R=2.075，S=1；20度 long/short DTR=2.1，R=2.1，S=1。
G96：long/short R=2.045，S=1.0000978；short/long 最低SNR=4.149e+12/4.146e+12。
G128：long/short R=2.586，S=1.0000892；short/long 最低SNR=4.149e+12/4.145e+12。
G160：long/short R=1.962，S=1.0001194；short/long 最低SNR=2.825e+12/4.146e+12。
B12：long/short R=1.731，S=1.0000780；short/long 最低SNR=4.147e+12/2.672e+12。
B16：long/short R=1.749，S=1.0001108；short/long 最低SNR=4.148e+12/4.145e+12。
B20：long/short R=1.649，S=1.0000817；short/long 最低SNR=4.147e+12/4.146e+12。

开始和结束 SHA256 一致，HANDOFF、36个best checkpoint、源图、旧wide结果和comparison报告保持不变。

桥接要点：同一 seed42 的五个结构中，G160/B16 的 long/short DTR 从旧小角度窗口约 109–302 倍，降到 1/2/5 度窗口约 7.3–10.9 倍，再到 5/10/20 度窗口约 2.1–3.0 倍。相同 5 度在两个拟合窗口的比值不同，说明窗口会影响残差；这些点不能拼成与拟合窗口无关的单角度光滑度曲线。

三 seed 几何平均排序在 short 和 long 都改变，且三个 seed 的新排序并不一致；点估计排序不是显著性排名。S 几乎不变（long 相对 short 仅增加约 0.008%–0.012%），主要变化是 R；SNR<10 的方向为 0/23040，但仅此不能证明旧小角度现象的具体机制。

本轮收尾：缺失任务 19612_77 在本地空间预留检查中读取其他任务回执时报 FileNotFoundError，尚未进入推理；sacct 数据库不可连接，未取得历史状态。CPU 补跑 20319_77 退出码0，11分33秒；汇总20320遇到上次遗留CSV的独占写入冲突，旧表已备份，20321重新汇总成功。全部760个结果回执通过完整校验，保护校验通过。诊断和作业记录见 control/missing-task-diagnosis.json、control/closeout-submission.json。
