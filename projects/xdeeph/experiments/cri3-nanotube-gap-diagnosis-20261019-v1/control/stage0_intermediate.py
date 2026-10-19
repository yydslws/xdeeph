from common import *
import zipfile,hashlib
zpath=C/'xDeepH-zenodo.zip';assert hashlib.md5(zpath.read_bytes()).hexdigest()=='d41150bfc87992b1973fb4407003a057'
with zipfile.ZipFile(zpath) as z:
 listing=[dict(path=n.filename,bytes=n.file_size) for n in z.infolist()];save(C/'zenodo-zip-inventory.json',listing)
 (C/'zenodo-README.md').write_bytes(z.read('README.md'))
rows=list(csv.DictReader((E/'A-summary.csv').open()));primary=[r for r in rows if r['domain']=='edge20' and r['reference']=='DFT'];bb=list(csv.DictReader((E/'B-coverage.csv').open()))[:8]
text='''# 论文结构清点

2026-10-19，完成于 C/D 前。结论：已查来源没有可直接使用的论文纳米管坐标；不能确认论文管是否弛豫，也不能核实数值半径。手性 (16,16)、256 原子可以确认。

| 来源 | 实查证据 | 坐标 / 弛豫 / 半径 / 手性 |
|---|---|---|
| 正文 article.txt | 本地 accuracy-vs-paper-20261016-v1/paper-si/article.txt:803,844,1087（正文 CrI3 段、DFT Methods、Extended Data Fig.1） | (16,16)，256 atoms，轴向 kmesh 1×1×13；没有坐标表、明确弛豫声明或半径数值 |
| SI | paper-si/si.txt 全文及 page-08.txt 的 Section4.3，后接磁结构能带比较；全文搜索 nanotube/relax/radius/rolling 等 | 电极化率和能带图，不提供纳米管原子坐标；未明确弛豫和半径 |
| 原下载论文源数据 xlsx | 工作表 inventory.json：Ext.Data Fig.1b/1d；重新解析 Fig1d 四张表，每张 9088×60 | 数字能带，不是坐标；没有结构或弛豫信息 |
| 本地已下载 CrI3 数据源清单 | zenodo-xdeeph-dataset-check-20261015-v1/zip-listing-CrI3.csv、archive-summary.json；980 个单层样本、100套32原子几何 | 平面训练数据，非256原子纳米管；不能替代论文管坐标 |
| Zenodo 7669862 | API HTTP200；本次下载唯一附件 xDeepH.zip，124221 bytes；MD5 与API一致；逐项清单 control/zenodo-zip-inventory.json | 36项目录/文件，代码、README、训练/推理 ini；没有 POSCAR、CIF、xyz、坐标数据或纳米管结构生成器；README指向单层训练数据7561013 |

Zenodo URL: https://zenodo.org/records/7669862 。下载附件 https://zenodo.org/api/records/7669862/files/xDeepH.zip/content 。附件 SHA256: `'''+sha(zpath)+'''`。API 原文和完整压缩包均已保存，并未解包执行其中代码。

正文、SI 文本是本地已有论文下载副本，未重新改写。未发现不等于证明作者从未公开坐标；本清点仅覆盖这些明确来源。不由图中画出的圆柱半径推断数值，不将 (16,16) 理想卷曲半径当论文实测半径。D 条件不满足：当前没有可用论文结构，不能开展决定性同结构比较。
'''
(E/'paper-structure-inventory.md').write_text(text)
lines=['A/B/0 已完成；此版在 C/D 之前保存。','', '目前更可能存在结构或计算设置差异，但尚不能把差距主要归因于结构。证据 A 是平滑的共同缩放，B 仅部分 I–I 长程距离越界；D 因论文坐标未找到而无法作决定性检验。','', '|模型|磁结构|平移后MAE meV|s|缩放后MAE meV|','|---|---|---:|---:|---:|']
for r in primary:lines.append(f"|{r['model']}|{r['mag']}|{float(r['shift_MAE_meV']):.4f}|{float(r['s']):.7f}|{float(r['affine_MAE_meV']):.4f}|")
lines+=['','A 的 edge20 口径：自身全路径带隙中点先对齐；再求全20带最佳L1平移或OLS。不能把 s 当作单条带宽缩放：跨越带隙的全局拟合也包含带隙改变。主结论以原始/平移MAE为准，OLS仅诊断形状。原报告能窗口径另列 A-summary.csv 的 original_DFT_window，不与 edge20 混用。','', '逐带和逐 k 分布见 A-by-band.csv、A-by-k.csv。模型对论文 xDeepH 的差仍为数 meV，OLS显著降低误差，且残差沿 k 平滑；因此按用户判读记为“更可能是结构或设置不同”，不是已排除模型共有系统误差。','', '|几何量|越界比例|最大越界|','|---|---:|---:|']
for r in bb:lines.append(f"|{r['quantity']}|{float(r['outside_fraction']):.6%}|{float(r['maximum_excess']):.8g} {r['unit']}|")
lines+=['','四模型 split 的实际训练几何覆盖相同，588记录/100唯一几何。Cr–I、Cr–Cr和桥角均在训练min/max；I–I 内侧5.263%、外侧33.333%越界，主要是截断附近的长距离。边集合拓扑可随曲率改变，边数差异另由原超胞校正规则处理。','', '下一步：只用 G160-long 径向，先 I 高度变体 Γ/Z pilot，再开展 ≤10 点 C；D 条件跳过。']
(E/'intermediate-conclusion.md').write_text('\n'.join(lines)+'\n')
save(C/'stage0-status.json',dict(complete=True,paper_coordinates_found=False,zenodo_accessible=True,zenodo_archive_sha256=sha(zpath),D='conditional_skip_no_coordinates'))
print('0/A/B intermediate saved')
