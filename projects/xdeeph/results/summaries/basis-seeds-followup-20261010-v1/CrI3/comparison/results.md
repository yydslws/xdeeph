本报告为20个共同结构的 wide DTR（几何平均），与HANDOFF中4结构×2方向的旧协议算术平均分别报告。三个seed的层级区间仍不能建立普适性或强统计显著性。MAE区间仅反映seed波动，未包含validation结构采样不确定性。

MAE逐seed范围及标准差见validation-mae-seed-summary.csv；各seed的MAE/wide-DTR Pareto见pareto-by-seed.csv；long/short配对DTR比值见budget-paired-hierarchical-CI.csv。

Gaussian/Bessel比值<1代表Gaussian DTR更小、更光滑；>1代表Bessel更光滑。

short: Gaussian/Bessel=0.40963, 95% CI [0.26505, 0.64186].

long: Gaussian/Bessel=0.58566, 95% CI [0.45131, 0.80518].

short: DTR B12<B16<B20 在三个seed均成立: False。这表示随basis数增加DTR上升；更光滑对应DTR更小。

long: DTR B12<B16<B20 在三个seed均成立: False。这表示随basis数增加DTR上升；更光滑对应DTR更小。

逐basis几何平均、seed范围与区间见basis-summary.csv；逐seed点和配对层级区间见all-models.csv、basis-paired-hierarchical-CI.csv。区间为给定三个seed及当前basis面板的个别区间，未做多重比较校正。

![basis seed comparison](/share/lws/projects/xdeeph/results/summaries/basis-seeds-followup-20261010-v1/CrI3/comparison/basis-seed-comparison.png)
