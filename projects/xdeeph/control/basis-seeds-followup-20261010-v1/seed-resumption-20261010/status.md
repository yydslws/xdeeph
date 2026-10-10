更新时间：2026-10-10T20:03:13.507870+08:00

本轮实际提交16个seed实验（见effective-training-submission.json）；7个long从原保存best epoch15–28的params/states续跑，保留optimizer与原schedule，9个未启动任务从原seed43/44配置开始。所有原始输出、checkpoint和配置hash校验通过，HANDOFF未改。

7个初次续跑因旧train.toml缺少vr_focus_size退出；仅在独立checkpoint副本补充已有推理兼容流程使用的默认256，原文件不改。修复任务17873/17875/17879/17881/17883/17885/17887已通过配置/Slurm检查并提交；当前排队，尚未验证实际载入和数值续跑。

有效wide评估17889（320个模型×结构任务）和汇总17891依赖有效16训练成功。先前失败依赖作业保持不动，新的有效依赖见effective-evaluation-submission.json。

汇总使用wide几何DTR，与旧4结构×2方向算术DTR分别报告；给出2000次配对层级bootstrap及单独seed/结构区间、MAE seed范围与SD、seed内Pareto、long/short配对DTR比值。三seed结果仍为有限重复下的描述性证据。

本轮补齐CrI3全部6 basis×2 budget×3 seed。NiBr2已有G96重复轨迹测评继续运行，但不代表NiBr2六basis均已有三seed。

```text
           JOBID                                     NAME     STATE NODELIST(REASON)
           17863           bsresume-CrI3-B20-short-seed43   PENDING (Resources)
           17891                  cri-compat-basis-report   PENDING (Dependency)
 17889_[0-319%4]                      cri-compat-wide-new   PENDING (Dependency)
           17887            bscompat-CrI3-B20-long-seed43   PENDING (ReqNodeNotAvail, UnavailableNodes:qdd10nb24a10g1)
           17885            bscompat-CrI3-B16-long-seed44   PENDING (ReqNodeNotAvail, UnavailableNodes:qdd10nb24a10g1)
           17883            bscompat-CrI3-B16-long-seed43   PENDING (ReqNodeNotAvail, UnavailableNodes:qdd10nb24a10g1)
           17881            bscompat-CrI3-B12-long-seed44   PENDING (ReqNodeNotAvail, UnavailableNodes:qdd10nb24a10g1)
           17879            bscompat-CrI3-B12-long-seed43   PENDING (ReqNodeNotAvail, UnavailableNodes:qdd10nb24a10g1)
           17875            bscompat-CrI3-G96-long-seed44   PENDING (ReqNodeNotAvail, UnavailableNodes:qdd10nb24a10g1)
           17873            bscompat-CrI3-G96-long-seed43   PENDING (ReqNodeNotAvail, UnavailableNodes:qdd10nb24a10g1)
           17864           bsresume-CrI3-B20-short-seed44   PENDING (ReqNodeNotAvail, UnavailableNodes:qdd10nb24a10g1)
           17861           bsresume-CrI3-B16-short-seed43   RUNNING qdd10nb24a10g1
           17862           bsresume-CrI3-B16-short-seed44   RUNNING qdd10nb24a10g1
           17858           bsresume-CrI3-G96-short-seed44   RUNNING qdd10nb24a10g1
           17859           bsresume-CrI3-B12-short-seed43   RUNNING qdd10nb24a10g1
           17860           bsresume-CrI3-B12-short-seed44   RUNNING qdd10nb24a10g1
           17856            bsresume-CrI3-B20-long-seed44   RUNNING qdd10nb24a10g1
           17857           bsresume-CrI3-G96-short-seed43   RUNNING qdd10nb24a10g1
```
