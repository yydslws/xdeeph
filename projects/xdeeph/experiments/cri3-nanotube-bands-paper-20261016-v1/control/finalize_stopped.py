import os,json,hashlib,time,shutil,re,socket
from pathlib import Path
E=Path(__file__).resolve().parents[1];R=E.parents[1];start=time.time()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
before=json.loads((E/'control/sha256-before.json').read_text());after={p:sha(p) for p in before};mismatches=[p for p in before if before[p]!=after[p]];(E/'control/sha256-after.json').write_text(json.dumps(after,indent=2))
checks=json.loads((E/'validation/checks.json').read_text());assert not checks['passed'],'Use full workflow finalizer after successful validation, not stopped finalizer'
for name in ['cri3-paper-prepare-22891','cri3-paper-source-22896','cri3-overlap-pilot-'+os.environ['SLURM_JOB_ID']]:
 for ext in ['out','err']:
  p=Path('/share/lws/slurm')/(name+'.'+ext)
  if p.exists():shutil.move(p,E/'control'/p.name)
# Generated reference snapshots duplicate protected source graphs; remove only these explicit new files.
removed=[]
for mat in ['NiBr2','CrI3']:
 p=E/f'validation/{mat}/reference.npz'
 if p.exists():removed.append(dict(path=str(p),bytes=p.stat().st_size));p.unlink()
receipts=[]
for file in (E/'control').glob('cri3-*.err'):
 text=file.read_text();sec=re.search(r'Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): (.+)',text);mem=re.search(r'Maximum resident set size \(kbytes\): (\d+)',text)
 receipts.append(dict(log=str(file),elapsed=sec.group(1) if sec else None,peak_RSS_KiB=int(mem.group(1)) if mem else None))
installation=Path('/share/lws/environments/openmx-3.9-overlap');install_hashes={str(p):sha(p) for p in [installation/'openmx3.9-complete.tar.gz',installation/'patch3.9.9.tar.gz',installation/'openmx3.9/source/openmx'] if p.exists()}
retained=sum(p.stat().st_size for p in E.rglob('*') if p.is_file());disk=shutil.disk_usage('/share')
comp=dict(status='stopped_validation_failed',complete=False,jobs=['22891','22896',os.environ['SLURM_JOB_ID']],validation=checks,resource_receipts=receipts,sha256=dict(files=len(before),all_unchanged=not mismatches,mismatches=mismatches),installation_SHA256=install_hashes,removed_only_generated_duplicate_reference_snapshots=removed,experiment_retained_bytes=retained,share_available_bytes=disk.free,not_run=['nanotube geometry','iodine-moment inference gate','calibration','supercell invariance gate','four-model inference','bands'],finalization_seconds=time.time()-start)
(E/'completion.json').write_text(json.dumps(comp,indent=2,ensure_ascii=False))
summary=json.loads((E/'paper-source-data/band-summary.json').read_text());ni=checks.get('NiBr2',{});cr=checks.get('CrI3',{})
text=f'''**结论：第一步 overlap 验证未通过，已按用户“任何一项不过就停下报告”的要求停止；未执行纳米管构建、模型推理或能带计算。未产生四模型的 bands.csv、summary.csv 或复现图，不能声称完成论文复现。**

停止原因：`{checks.get('error')}`。详细数值见 `validation/checks.json`。

## 论文数字对照已经取得

论文源数据为 MOESM3，下载地址：
https://static-content.springer.com/esm/art%3A10.1038%2Fs43588-023-00424-3/MediaObjects/43588_2023_424_MOESM3_ESM.xlsx

大小 24,640,750 字节，SHA256 为 `646e17d13f21019cb1561424e71e4a332976edc9d95d981eb573bbe2f8b84dfe`。文件未修改，下载收据见 `paper-source-data/download.json`。

工作簿共六个工作表：扩展图 1b 的 DFT、xDeepH 各一个，以及扩展图 1d 的 left/right × DFT/xDeepH 四个；没有图 2 工作表。目标图每表包含 9088 条带、60 个 k 点。行是能带编号、列是 k 点编号，首尾标记 1 (Gamma)、60 (Z)，没有带物理单位的横轴距离。对比用线性路径坐标 Γ=0、Z=1（等价于轴向倒格矢分量 0 至 1/2），对齐高对称点。

能量以 eV 解释，与论文图窗口一致；工作簿无单独零点说明。根据数据核查：径向 DFT、径向 xDeepH、铁磁 DFT 的价带顶和导带底对称于 0，符合带隙中点零点；铁磁 xDeepH 的带隙中点为 −0.002 eV。工作簿没有进一步解释这一偏移，因此同时报告保持原始零点和重新按各自带隙中点平移的结果，不推断其原因。

带隙定义为全部 k 的最低未占据带能量（CBM）减最高占据带能量（VBM）；源数据四组在零能以下都恰有 2240 条带。径向 DFT 带隙 0.824122 eV，铁磁 DFT 0.804046 eV，两者相差 20.076 meV；论文 xDeepH 相应为 0.830172、0.807132 eV。

逐带误差：每个 k 对价带从带隙向下排序，导带从带隙向上排序，然后逐序号配对。只选择 DFT 在图示 [−0.9,−0.35] 或 [0.35,0.85] eV 窗口内的点。MAE 是这些配对绝对差的算术平均，最大误差是其中最大绝对差，单位换为 meV。按各自带隙中点平移后再应用窗口；原始零点也单独计算。

| 模型 | 磁结构 | 零点 | MAE (meV) | 最大误差 (meV) |
|---|---|---|---:|---:|
| 论文 xDeepH | 径向 | 各自带隙中点 | 3.079695 | 9.988000 |
| 论文 xDeepH | 铁磁 | 各自带隙中点 | 2.800964 | 9.065000 |
| 论文 xDeepH | 径向 | 源数据原零点 | 3.079695 | 9.988000 |
| 论文 xDeepH | 铁磁 | 源数据原零点 | 1.465391 | 7.065000 |
| 本任务四个模型 | 两种 | — | 未运行 | 未运行 |

完整工作表清单见 `paper-source-data/inventory.json`，数值结果见 `paper-comparison.csv` 和 `paper-source-data/band-summary.json`。

## OpenMX 和第一步检查

安装见 `install.md`。Cr_PBE19、I_PBE19、Ni_PBE19H、Br_PBE19 的 VPS 文件头价电子数分别为 14、7、18、7；CrI3 32 原子胞预期占据带数 8×14+24×7=280，256 原子纳米管为 64×14+192×7=2240，与论文源数据吻合。

NiBr2 图边数：{ni.get('graph_blocks','未执行')}，计算 S 块数：{ni.get('S_blocks','未执行')}，块集合一致：{ni.get('block_sets_equal','未执行')}。逐元最大绝对差定义为纯轨道置换后对全部边块全部矩阵元取 |S_calc−S_graph| 的最大值；结果为 {ni.get('S_graph_max_abs','未执行')}，验收门槛为 1e−6。没有拟合比例、符号或相位。

公开样本首键前三个值和本次计算值见检查 JSON；CrI3 块集合、S 最小本征值、费米能和占据数检查是否执行，以同一 JSON 为准。未执行的检查没有通过结论。

## 执行与保护

只用 CPU，所有数据分析和 overlap 计算在 8 核、32G、4 小时上限的 Slurm 试点中执行；未申请 GPU，显式排除 qdd10nb24a01g1。下载、解包和编译在能联网的登录节点完成。原始 H、S 输出只写本任务节点本地 scratch，最终删除本任务可重算 scratch；没有删除旧数据。

试点作业号：22891（准备、保护哈希），22896（论文源数据），{os.environ['SLURM_JOB_ID']}（overlap 验证）。耗时、峰值内存和本地 scratch 峰值见 completion.json 和 /usr/bin/time 日志。Slurm 站点策略强制将 stdout/stderr 写到 /share/lws/slurm，结束时仅将本任务日志移回实验目录；没有操作其他作业。

开始和结束共 {len(before)} 个受保护文件做 SHA256 校验，一致：{not mismatches}。覆盖指定四模型 checkpoint、原图、split、论文工作簿以及读取的三个旧实验文件；旧实验、checkpoint、数据集、split 和 HANDOFF 未修改。

本次没有生成或弛豫纳米管。原计划是从训练集平均结构理想卷曲、不做弛豫；该结构即使生成，也可能与论文实际结构不完全一致。由于第一步门槛未通过，本次不能给出四模型的带隙差、模型间能带差或对论文 DFT 的误差。
'''
(E/'report.md').write_text(text)
print(json.dumps(dict(status=comp['status'],all_protected_files_unchanged=not mismatches,protected_files=len(before)),ensure_ascii=False),flush=True)
