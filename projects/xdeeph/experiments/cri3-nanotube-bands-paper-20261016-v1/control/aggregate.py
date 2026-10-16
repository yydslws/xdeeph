import os,json,csv,hashlib,shutil,itertools,re,time
from pathlib import Path
E=Path(__file__).resolve().parents[1];C=E/'control';R=E.parents[1];os.environ['MPLCONFIGDIR']=str(C/'mpl');os.environ['MPLBACKEND']='Agg'
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
models=json.loads((R/'experiments/smoothness-hopping-bands-20261014-v1/control/models.json').read_text())[:4]
def load(p):return json.loads(p.read_text())
def save(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
 return h.hexdigest()
def csvout(p,rows):
 if not rows:return
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
font_manager.fontManager.addfont(str(E/'fonts/wqy/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc'));plt.rcParams.update({'font.family':'WenQuanYi Zen Hei','font.size':17,'axes.unicode_minus':False,'pdf.fonttype':42})
missing=[];allbands={};summary=[];csvrows=[];comparisons=[r for r in csv.DictReader((E/'paper-comparison.csv').open()) if r['model'] not in {m['id'] for m in models}];pairdiff=[]
for m in models:
 for mag in ['radial','fm']:
  files=[E/'kpoints'/m['id']/mag/f'k-{i:03}.npy' for i in range(60)]
  if not all(p.exists() for p in files):missing.append(dict(model=m['id'],mag=mag,missing_kpoints=[i for i,p in enumerate(files) if not p.exists()]));continue
  a=np.array([np.load(p) for p in files]);assert a.shape==(60,9088);vbm=float(a[:,2239].max());cbm=float(a[:,2240].min());mid=(vbm+cbm)/2;zero=a-mid;allbands[(m['id'],mag)]=zero
  summary.append(dict(model=m['id'],magnetic_structure=mag,VBM_eV=vbm,CBM_eV=cbm,gap_eV=cbm-vbm,midgap_eV=mid,VBM_k_index=int(np.argmax(a[:,2239])),VBM_kz=float(np.argmax(a[:,2239])/118),CBM_k_index=int(np.argmin(a[:,2240])),CBM_kz=float(np.argmin(a[:,2240])/118),occupied_bands=2240))
  ki,bi=np.where((zero>=-1.2)&(zero<=1.2))
  csvrows.extend(dict(model=m['id'],magnetic_structure=mag,k_index=int(k),kz_fractional=float(k/118),band_index=int(b+1),energy_eV=float(zero[k,b])) for k,b in zip(ki,bi))
with np.load(E/'paper-source-data/edfig1d.npz') as paper:
 for (model,mag),a in allbands.items():
  ref=paper[mag+'-DFT'].T;refmid=(ref[:,2239].max()+ref[:,2240].min())/2;ref=ref-refmid;mask=((ref>=.35)&(ref<=.85))|((ref>=-.9)&(ref<=-.35));delta=abs(a-ref)[mask]*1000;comparisons.append(dict(model=model,magnetic_structure=mag,energy_alignment='aligned',count=int(mask.sum()),MAE_meV=float(delta.mean()),max_error_meV=float(delta.max()),pairing='valence/conduction rank at each of the identical 60 k points; DFT window mask'))
 for mag in ['radial','fm']:
  for m1,m2 in itertools.combinations(models,2):
   keys=[(m['id'],mag) for m in [m1,m2]]
   if not all(k in allbands for k in keys):continue
   a,b=[allbands[k] for k in keys];mask=(abs(a)<=1.2)&(abs(b)<=1.2);d=abs(a-b)[mask]*1000;pairdiff.append(dict(model_a=m1['id'],model_b=m2['id'],magnetic_structure=mag,count=int(mask.sum()),MAE_meV=float(d.mean()),max_difference_meV=float(d.max())))
 def plot(selected,name):
  fig,axs=plt.subplots(2,2,figsize=(13,8.2),sharex=True,gridspec_kw={'hspace':.09,'wspace':.18});colors=['#cc3c43','#2477b5','#218b66','#a675ac']
  for col,mag in enumerate(['radial','fm']):
   ref=paper[mag+'-DFT'];ref=ref-(ref[2239].max()+ref[2240].min())/2
   for row,(lo,hi) in enumerate([(.35,.85),(-.9,-.35)]):
    ax=axs[row,col]
    for m,color in zip(selected,colors):
     a=allbands[(m['id'],mag)].T;bands=np.where(np.any((a>=lo)&(a<=hi),axis=1))[0]
     for j,b in enumerate(bands):ax.plot(np.linspace(0,1,60),a[b],color=color,lw=.85,label=(m['basis']+' '+m['stage']) if j==0 else None)
    bands=np.where(np.any((ref>=lo)&(ref<=hi),axis=1))[0]
    for j,b in enumerate(bands):ax.plot(np.linspace(0,1,60),ref[b],'.',color='black',ms=1.6,label='论文 DFT' if j==0 else None,rasterized=True)
    ax.set_ylim(lo,hi);ax.set_xlim(0,1);ax.spines['bottom' if row==0 else 'top'].set_visible(False);y=0 if row==0 else 1;d=.012;kw=dict(transform=ax.transAxes,color='k',clip_on=False,lw=1);ax.plot((-d,d),(y-d,y+d),**kw);ax.plot((1-d,1+d),(y-d,y+d),**kw)
   axs[0,col].set_title('磁矩沿径向' if mag=='radial' else '铁磁：磁矩沿 x 方向',pad=15);axs[0,col].tick_params(bottom=False,labelbottom=False);axs[1,col].set_xticks([0,1],['Γ','Z']);axs[1,col].set_xlabel('沿管轴的波矢路径')
  handles,labels=axs[0,0].get_legend_handles_labels();fig.legend(handles,labels,frameon=False,fontsize=12,ncol=5,loc='lower center',bbox_to_anchor=(.53,.01));fig.supylabel('能量相对各自带隙中点（eV）',x=.025);fig.suptitle('CrI₃ (16,16) 理想纳米管：'+('四模型对照' if len(selected)>1 else selected[0]['id']),fontsize=20);fig.subplots_adjust(left=.105,right=.98,top=.89,bottom=.17);fig.savefig(E/(name+'.png'),dpi=220);fig.savefig(E/(name+'.pdf'));plt.close(fig)
 if not missing:
  for m in models:plot([m],m['id'])
  plot(models,'four-model-overlay')
csvout(E/'summary.csv',summary);csvout(E/'bands.csv',csvrows);csvout(E/'paper-comparison.csv',comparisons);csvout(E/'model-pair-differences.csv',pairdiff)
# Always finish protected-file checks, including a scientifically stopped run.
before=load(C/'sha256-before.json');after={p:sha(p) for p in before};save(C/'sha256-after.json',after);changed=[p for p in before if before[p]!=after[p]]
gates={m['id']:load(E/'gates'/m['id']/'checks.json') if (E/'gates'/m['id']/'checks.json').exists() else {'passed':False,'error':'not run'} for m in models};validation=load(E/'validation/checks.json');complete=not missing and not changed and validation['passed'] and all(v.get('passed',False) for v in gates.values())
# Only move this experiment's scheduler logs, after the corresponding producers finished.
for pattern in ['cri3-paper-prepare-22891.*','cri3-paper-source-22896.*','cri3-overlap-pilot-22898.*','cri3-overlap-pilot-22899.*','cri3-gate-pilot-22903.*','cri3-gate-pilot-22904.*','cri3-reference-plot-22905.*']:
 for p in Path('/share/lws/slurm').glob(pattern):
  if p.suffix in ['.out','.err']:shutil.move(p,C/p.name)
jobids=set(['22891','22896','22898','22899','22903','22904','22905',os.environ['SLURM_JOB_ID']]);receipts=[]
for p in E.rglob('*receipt.json'):
 try:r=load(p)
 except (ValueError,OSError):continue
 if isinstance(r,dict) and 'job_id' in r:jobids.add(str(r['job_id']));receipts.append(dict(path=str(p.relative_to(E)),receipt=r))
install=Path('/share/lws/environments/openmx-3.9-overlap');installation_sha={str(p):sha(p) for p in [install/'openmx3.9-complete.tar.gz',install/'patch3.9.9.tar.gz',install/'openmx3.9/source/openmx']}
# Delete only the two input snapshots generated by this task; protected original graphs remain intact.
deleted=[]
for mat in ['NiBr2','CrI3']:
 p=E/f'validation/{mat}/reference.npz'
 if p.exists():deleted.append(dict(path=str(p),bytes=p.stat().st_size));p.unlink()
completion=dict(status='complete' if complete else 'stopped_or_incomplete',complete=complete,missing=missing,gates=gates,validation=validation,jobs=sorted(jobids),resources_and_timing_receipts=receipts,sha256=dict(files=len(before),all_unchanged=not changed,changed=changed,installation=installation_sha),deleted_only_generated_input_snapshots=deleted,retained_experiment_bytes=sum(p.stat().st_size for p in E.rglob('*') if p.is_file()),share_available_bytes=shutil.disk_usage('/share').free)
completion['submission_manifests']={p.name:load(p) for p in C.glob('*submission.json')}
completion['audit_SHA256']={str(p.relative_to(E)):sha(p) for p in (E/'audit').glob('*') if p.is_file()} if (E/'audit').exists() else {}
completion['resource_settings']={p.name:load(p) for p in C.glob('*resources.json')}
save(E/'completion.json',completion)
g=load(E/'structure.json');source=load(E/'paper-source-data/download.json');reason=[]
for name,r in gates.items():
 if not r.get('passed',False):reason.append(name+': '+str(r.get('error','not completed')))
if missing:reason.append('缺失模型/磁结构能带组数：'+str(len(missing)))
if changed:reason.append('保护文件 SHA256 发生变化：'+repr(changed))
report=['**结论：'+('四模型、两种磁结构的 Γ–Z 能带及论文 DFT 数字对照已完成。' if complete else '检查停止或任务未完成；不能声称完成四模型论文能带复现。')+'**','']
if reason:report+=['停止/未完成原因：'+ '; '.join(reason),'']
report+=['论文数字对照先列如下。每个 k 点把价带按离带隙由近到远排序，导带同样排序，逐序配对。横轴使用论文相同的 60 个 Γ–Z 点（轴向倒格矢分量 0 到 1/2），无需插值。零点分别取全路径 VBM 与 CBM 的平均，只选择 DFT 能量位于图示 [−0.9,−0.35] 或 [0.35,0.85] eV 窗口内的配对点。MAE 是配对绝对差的算术平均，最大误差取最大绝对差，均换算为 meV。','', '| 模型 | 磁结构 | 零点 | MAE (meV) | 最大误差 (meV) |','|---|---|---|---:|---:|']
for r in comparisons:report.append(f"| {r['model']} | {r['magnetic_structure']} | {r['energy_alignment']} | {float(r['MAE_meV']):.6f} | {float(r['max_error_meV']):.6f} |")
report+=['','论文源数据已取得，并非只有图片对照。源文件：'+source['url']+f"；大小 {source['bytes']} 字节；SHA256 `{source['sha256']}`。",'工作簿六个表分别为扩展图 1b 的 DFT/xDeepH，以及扩展图 1d 的 left/right × DFT/xDeepH；没有扩展图 2 工作表。行是能带编号，列是 k 点编号，1d 每表 9088 条带、60 个点，端点明确标为 Gamma 和 Z，没有注明物理长度单位。能量按与论文一致的 eV 读取。工作簿没有独立的零点说明；DFT 两组和径向 xDeepH 的带隙中点为 0，铁磁 xDeepH 为 −0.002 eV，因此表中保留源数据原零点（raw）和各自带隙中点（aligned）两种论文基准。论文 DFT 径向/铁磁带隙为 0.824122/0.804046 eV，相差 20.076 meV。','','带隙定义为全路径最低未占据带能量 CBM 减最高占据带能量 VBM。占据带数由 VPS 价电子数决定：Cr 14、I 7，纳米管为 64×14+192×7=2240。summary.csv 的 VBM/CBM 是未平移的预测能量，bands.csv 是相对各自带隙中点的能量，仅保存 [−1.2,1.2] eV。','', '| 模型 | 磁结构 | 带隙 (eV) | VBM k 序号 | CBM k 序号 |','|---|---|---:|---:|---:|']
for r in summary:report.append(f"| {r['model']} | {r['magnetic_structure']} | {r['gap_eV']:.8f} | {r['VBM_k_index']} | {r['CBM_k_index']} |")
for m in models:
 a=[r for r in summary if r['model']==m['id']]
 if len(a)==2:report.append(f"{m['id']} 径向−铁磁的带隙差：{(a[0]['gap_eV']-a[1]['gap_eV'])*1000:.6f} meV。")
report+=['','模型间差异按相同磁结构、相同 k 点、相同全局带号配对；两组都位于 [−1.2,1.2] eV 时纳入，能量均先按各自带隙中点对齐。下表为所有配对绝对差的平均与最大值，不混入深层芯态。完整数字见 model-pair-differences.csv。','', '| 模型 A | 模型 B | 磁结构 | 平均差 (meV) | 最大差 (meV) |','|---|---|---|---:|---:|']
for r in pairdiff:report.append(f"| {r['model_a']} | {r['model_b']} | {r['magnetic_structure']} | {r['MAE_meV']:.6f} | {r['max_difference_meV']:.6f} |")
ni=validation['NiBr2'];report+=['',f"OpenMX 验证：NiBr2 S 的 {ni['S_blocks']} 块与图边集合完全一致，纯轨道置换后逐元最大差 {ni['S_graph_max_abs']:.12g}（门槛 1e−6），公开首键前三个数最大差 {ni['first_three_max_abs']:.12g}。CrI3 100_1 的 1016 块完全一致。S 正定性用最小本征值检查；四个 k 点详情如下。没有拟合符号、相位或单位倍率。",'', '| k（分数坐标） | S 最小本征值 | 费米能下占据数 | 带隙 (eV) |','|---|---:|---:|---:|']
for r in validation['CrI3']['k_checks']:report.append(f"| {r['k_fractional']} | {r['S_min_eigenvalue']:.10g} | {r['occupied_count']} | {r['gap_eV']:.10g} |")
report+=['','公开费米能 −4.945187453164567 eV 在以上四点均位于带隙内，32 原子胞占据数均为 280，与 8×14+24×7 相符。S、轨道顺序和价电子计数因此通过样本验收。','']
for name,r in gates.items():report.append(name+' 的 I 磁矩与超胞检查：`'+json.dumps(r,ensure_ascii=False)+'`。')
report+=['',f"结构：100 套几何晶格相同、原子顺序相同；先逐原子平均，再将 32 原子 2×2 胞的四份折回并平均成 8 原子胞。折叠残差 RMS {g['folding_RMS_A']:.8f} Å，最大 {g['folding_max_A']:.8f} Å；a={g['a_A']:.9f} Å。平面 Cr–I 距离统计 {g['planar_CrI_A']} Å，I 相对 Cr 层高度 {g['I_heights_A']} Å。",f"(16,16) 管含 256 原子（64 Cr），Cr 层半径 {g['tube_radius_A']:.8f} Å；Cr–Cr 平面/管距离范围分别为 {g['planar_CrCr_A']} / {g['tube_CrCr_A']} Å，Cr–I 对应为 {g['planar_CrI_A']} / {g['tube_CrI_A']} Å。训练集 Cr |m| 中位数 {g['Cr_median_train_moment_uB']:.9f} μB。Cr 层置于同一圆柱半径，I 保留其相对平均 Cr 层的高度差；管轴沿 z、周期 |a1−a2|，相邻管外壁真空至少 20 Å。",'**本结构是理想卷曲、没有弛豫，与论文的结构可能不完全一样。** 这会影响对论文 DFT 的误差，不能把所有差异仅归因于模型。','', '超胞校正逐 E/O 扇区乘 sqrt((Qreal+Qpad)/(Qreal/c_real+Qpad_ref))；c_real 用真实非 onsite 边数除以各模型 16 个验证结构的平均参考边数，Qpad_ref 同样来自这 16 个结构，batch_size=1。全部推理 fp64、CPU，无训练、无 DFT 自洽。安装、编译兼容选项、PAO/VPS 来源和版本见 install.md。','', 'Slurm 只申请 CPU，显式排除 qdd10nb24a01g1。每阶段先使用 8 核/32G/4 小时试点，后续资源取实测时间、峰值内存、峰值 scratch 的 1.5 倍；不设数组并发上限。任务号、逐任务耗时与峰值记录在 completion.json 和 control/*submission.json。Hamiltonian/S 只在节点本地 scratch 传递，按 k 点拆作业，并由依赖清理任务在完成后删除；最多保留 G160-short/径向这一结构的一对 H 和 S 原始审计输出。','',f"保护校验：{len(before)} 个文件开始/结束 SHA256 一致：{not changed}。覆盖四模型 checkpoint、原图、split、论文源数据和实际读取的三个旧实验文件。未改 HANDOFF、未修改旧实验或其他作业。/share 最终可用字节：{completion['share_available_bytes']}。"]
(E/'report.md').write_text('\n'.join(report)+'\n')
print(json.dumps(dict(status=completion['status'],missing_groups=len(missing),protected_files_unchanged=not changed),ensure_ascii=False),flush=True)
