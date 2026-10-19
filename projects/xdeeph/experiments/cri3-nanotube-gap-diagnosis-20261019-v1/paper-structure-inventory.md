# 论文结构清点

2026-10-19，完成于 C/D 前。结论：已查来源没有可直接使用的论文纳米管坐标；不能确认论文管是否弛豫，也不能核实数值半径。手性 (16,16)、256 原子可以确认。

| 来源 | 实查证据 | 坐标 / 弛豫 / 半径 / 手性 |
|---|---|---|
| 正文 article.txt | 本地 accuracy-vs-paper-20261016-v1/paper-si/article.txt:803,844,1087（正文 CrI3 段、DFT Methods、Extended Data Fig.1） | (16,16)，256 atoms，轴向 kmesh 1×1×13；没有坐标表、明确弛豫声明或半径数值 |
| SI | paper-si/si.txt 全文及 page-08.txt 的 Section4.3，后接磁结构能带比较；全文搜索 nanotube/relax/radius/rolling 等 | 电极化率和能带图，不提供纳米管原子坐标；未明确弛豫和半径 |
| 原下载论文源数据 xlsx | 工作表 inventory.json：Ext.Data Fig.1b/1d；重新解析 Fig1d 四张表，每张 9088×60 | 数字能带，不是坐标；没有结构或弛豫信息 |
| 本地已下载 CrI3 数据源清单 | zenodo-xdeeph-dataset-check-20261015-v1/zip-listing-CrI3.csv、archive-summary.json；980 个单层样本、100套32原子几何 | 平面训练数据，非256原子纳米管；不能替代论文管坐标 |
| Zenodo 7669862 | API HTTP200；本次下载唯一附件 xDeepH.zip，124221 bytes；MD5 与API一致；逐项清单 control/zenodo-zip-inventory.json | 36项目录/文件，代码、README、训练/推理 ini；没有 POSCAR、CIF、xyz、坐标数据或纳米管结构生成器；README指向单层训练数据7561013 |

Zenodo URL: https://zenodo.org/records/7669862 。下载附件 https://zenodo.org/api/records/7669862/files/xDeepH.zip/content 。附件 SHA256: `b3beef9146e4b3bcb892f628a153d73ea09b64e4ae820507a960c889ba3b345e`。API 原文和完整压缩包均已保存，并未解包执行其中代码。

正文、SI 文本是本地已有论文下载副本，未重新改写。未发现不等于证明作者从未公开坐标；本清点仅覆盖这些明确来源。不由图中画出的圆柱半径推断数值，不将 (16,16) 理想卷曲半径当论文实测半径。D 条件不满足：当前没有可用论文结构，不能开展决定性同结构比较。
