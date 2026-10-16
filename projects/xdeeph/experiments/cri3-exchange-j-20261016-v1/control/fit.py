import os,sys,csv,json,time,math,tempfile,shutil,socket,traceback
from pathlib import Path
import numpy as np
from step1 import R,E,C,save,sha,Monitor

def rows(p):
 with Path(p).open() as f:return list(csv.DictReader(f))
def design():
 with np.load(C/'features.npz') as a:return {k:a[k] for k in a.files}
def fit_data(data,source,kind,selected,grid,bootstrap=1000):
 d=design();ids=d['ids'];a=np.array([sid in selected for sid in ids]);xx=d['X'][a];gg=d['geometry'][a];ii=ids[a];lookup={(r['structure_id'],r['source'],r['band_range'],r['k_grid']):float(r['energy_eV'])*1000 for r in data}
 y=np.array([lookup[(sid,source,kind,grid)] for sid in ii]);df=np.array([lookup[(sid,'DFT',kind,grid)] for sid in ii]);xc=xx.copy();yc=y.copy();dc=df.copy();groups=np.unique(gg)
 for g in groups:
  mask=gg==g;xc[mask]-=xc[mask].mean(axis=0);yc[mask]-=yc[mask].mean();dc[mask]-=dc[mask].mean()
 assert np.linalg.matrix_rank(xc)==xc.shape[1],('unidentifiable coefficients',source,kind,len(ii))
 beta=np.linalg.lstsq(xc,yc,rcond=None)[0];den=np.linalg.lstsq(xc,dc,rcond=None)[0];res=yc-xc@beta;rmse=float(np.sqrt(np.mean(res**2)));sst=float(yc@yc);r2=float(1-res@res/sst) if sst else float('nan')
 if not bootstrap:return beta,dict(rmse_meV=rmse,r2_within_geometry=r2)
 grams=np.array([xc[gg==g].T@xc[gg==g] for g in groups]);rhs=np.array([xc[gg==g].T@yc[gg==g] for g in groups]);drhs=np.array([xc[gg==g].T@dc[gg==g] for g in groups]);rng=np.random.default_rng(20261016);counts=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=bootstrap);G=np.einsum('bg,gij->bij',counts,grams);B=counts@rhs;D=counts@drhs;bb=[];dd=[]
 for g,b,v in zip(G,B,D):
  assert np.linalg.matrix_rank(g)==g.shape[0],('bootstrap rank deficient',len(groups))
  bb.append(np.linalg.solve(g,b));dd.append(np.linalg.solve(g,v))
 bb=np.array(bb);dd=np.array(dd);ci=np.percentile(bb,[2.5,97.5],axis=0);ratio=beta/den;ratios=bb/dd;rc=np.percentile(ratios,[2.5,97.5],axis=0);out=[]
 for j,name in enumerate(d['names']):out.append(dict(coefficient=str(name),value_meV=float(beta[j]),ci95_low_meV=float(ci[0,j]),ci95_high_meV=float(ci[1,j]),model_DFT_ratio=float(ratio[j]),ratio_ci95_low=float(rc[0,j]),ratio_ci95_high=float(rc[1,j]),DFT_denominator_meV=float(den[j]),DFT_bootstrap_denominator_sign_crossing=bool(np.min(dd[:,j])<=0<=np.max(dd[:,j])),residual_rmse_meV=rmse,R2_within_geometry=r2,n_structures=len(ii),n_geometries=len(groups),bootstrap_replicates=bootstrap))
 return out

def convergence():
 from step2 import protect
 protect([R/'experiments/cri3-nanotube-bands-paper-20261016-v1/control/aggregate.py'])
 data=[]
 for p in (E/'pilot-band').glob('*/energies.csv'):data+=rows(p)
 ids={x['id'] for x in json.loads((C/'convergence-structures.json').read_text())};models=['DFT']+[m['id'] for m in json.loads((C/'models.json').read_text())];out=[]
 for source in models:
  for kind in ['all_occupied','valence']:
   b6,_=fit_data(data,source,kind,ids,'6x6x1',0);b9,_=fit_data(data,source,kind,ids,'9x9x1',0)
   for name,a,b in zip(design()['names'],b6,b9):out.append(dict(source=source,band_range=kind,coefficient=str(name),value_6_meV=float(a),value_9_meV=float(b),relative_difference=float(abs(a-b)/max(abs(b),1e-12))))
 maximum=max(a['relative_difference'] for a in out if a['coefficient'].startswith('J'));grid=9 if maximum>.02 else 6;save(C/'k-convergence.json',dict(structures=sorted(ids),comparison='abs(J6-J9)/abs(J9)',threshold=.02,maximum_J_relative_difference=maximum,selected_grid=grid,rows=out));return grid

def collect():
 data=[];tasks=json.loads((C/'step2-tasks.json').read_text())
 for task in tasks:
  dest=E/'tasks'/('band-'+str(task['index']));assert json.loads((dest/'receipt.json').read_text())['passed'];data+=rows(dest/'energies.csv')
 expected=980*5*2;assert len(data)==expected,(len(data),expected);assert len({(r['structure_id'],r['source'],r['band_range']) for r in data})==expected
 with (E/'band-energies.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(sorted(data,key=lambda r:(r['structure_id'],r['source'],r['band_range'])))
 return data

def fit_all(data):
 models=json.loads((C/'models.json').read_text());splits=[json.loads((Path(m['source']).parent/'dataset_split.json').read_text()) for m in models];assert all(s==splits[0] for s in splits);split=splits[0];ids=set(design()['ids']);train=set(split['train']);held=set(split['validate'])|set(split['test']);assert len(train)==588 and len(held)==392 and train|held==ids and not train&held
 grid=f"{json.loads((C/'k-convergence.json').read_text())['selected_grid']}x{json.loads((C/'k-convergence.json').read_text())['selected_grid']}x1";out=[]
 for source in ['DFT']+[m['id'] for m in models]:
  for subset,chosen in [('all_980',ids),('heldout_392',held),('train_588',train)]:
   if source!='DFT' and subset=='all_980':continue
   for kind in ['all_occupied','valence']:
    rr=fit_data(data,source,kind,chosen,grid)
    for r in rr:r.update(source=source,structure_set=subset,band_range=kind,first_band=1 if kind=='all_occupied' else 113,last_band=280,unit='meV',spin_definition='unit_vector');out.append(r)
 with (E/'fit.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
 return out

def figures(data):
 os.environ['MPLCONFIGDIR']=str(E/'control/mpl');import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 from matplotlib import font_manager
 # Existing CJK font, no downloads or writes outside this experiment.
 candidates=[R/'experiments/cri3-nanotube-bands-paper-20261016-v1/fonts/wqy/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'),Path('/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc')]
 fonts=list(Path('/share/lws').glob('environments/*/lib/python*/site-packages/matplotlib/mpl-data/fonts/ttf/*CJK*'))
 for p in candidates+fonts:
  if p.exists():
   if str(p).startswith(str(R/'experiments/cri3-nanotube-bands-paper-20261016-v1')):
    from step2 import protect
    protect([p])
   font_manager.fontManager.addfont(str(p));plt.rcParams['font.family']=font_manager.FontProperties(fname=str(p)).get_name();break
 plt.rcParams.update({'font.size':20,'axes.unicode_minus':False,'pdf.fonttype':42})
 names=list(map(str,design()['names']));models=['DFT']+[m['id'] for m in json.loads((C/'models.json').read_text())];labels=['DFT','G160 short','B16 short','G160 long','B16 long'];colors=['#555555','#2479b3','#ee973a','#45a16f','#a56aae'];out=E/'figures';out.mkdir(exist_ok=True)
 for kind,title in [('all_occupied','全部占据带（1–280）'),('valence','仅价带（113–280）')]:
  fig,axes=plt.subplots(1,len(names),figsize=(16,7.5),layout='constrained')
  for ax,name in zip(axes,names):
   rr=[next(r for r in data if r['source']==s and r['structure_set']=='heldout_392' and r['band_range']==kind and r['coefficient']==name) for s in models];v=np.array([r['value_meV'] for r in rr]);lo=np.array([r['ci95_low_meV'] for r in rr]);hi=np.array([r['ci95_high_meV'] for r in rr]);ax.bar(np.arange(5),v,color=colors,width=.75);ax.vlines(np.arange(5),lo,hi,color='black',lw=2);ax.hlines(lo,np.arange(5)-.12,np.arange(5)+.12,color='black',lw=2);ax.hlines(hi,np.arange(5)-.12,np.arange(5)+.12,color='black',lw=2);ax.axhline(0,color='black',lw=.8);ax.set_title(name,fontsize=25);ax.set_ylabel('交换系数（meV）' if name.startswith('J') else '各向异性（meV）');ax.set_xticks([]);ax.grid(axis='y',alpha=.2)
  from matplotlib.patches import Patch
  fig.legend(handles=[Patch(facecolor=c,label=l) for c,l in zip(colors,labels)],loc='outside lower center',ncol=5,frameon=False,fontsize=20)
  fig.suptitle(f'CrI₃：{title}；验证＋测试集 392 个结构；95% 几何 bootstrap 区间',fontsize=25);fig.savefig(out/f'coefficients-{kind}.png',dpi=200);fig.savefig(out/f'coefficients-{kind}.pdf');plt.close(fig)

def report(data):
 checks=json.loads((E/'overlap-checks.json').read_text());shell=json.loads((C/'shells.json').read_text());conv=json.loads((C/'k-convergence.json').read_text());models=json.loads((C/'models.json').read_text());names=list(map(str,design()['names']));lines=['# CrI3 磁交换与各向异性：结论','']
 lines+=['以下主结果使用验证＋测试 392 个结构。J、K 都按 Cr 磁矩**单位方向向量**定义，单位 meV；J>0 表示铁磁，K>0 表示垂直易轴。J 是能量对 Cr 原子对方向点积的负回归系数，K 是对各 Cr 方向垂直分量平方和的负回归系数，每套几何单独拟合能量常数 E0。模型/DFT 比值的分母使用完全相同的结构集合。','']
 for kind,label in [('all_occupied','全部占据带'),('valence','仅价带')]:
  pieces=[]
  for m in models:
   rr={r['coefficient']:r for r in data if r['source']==m['id'] and r['structure_set']=='heldout_392' and r['band_range']==kind}
   pieces.append(f"{m['basis']} {m['stage']}：J1 为 DFT 的 {rr['J1']['model_DFT_ratio']:.4g} 倍，K 为 {rr['K']['model_DFT_ratio']:.4g} 倍")
  lines+=['结论（'+label+'）：'+'；'.join(pieces)+'。','']
 lines+=['统计解释：DFT 的 J3、K 在 bootstrap 中出现跨零，模型/DFT 的相应比值不稳定，不能仅用点估计判定 K 的倍率或易轴方向。下表保留配对比值分位数供审计，结论优先看系数本身的 95% 区间；J1 的模型偏大结论与 K 的不确定性应分开解释。','']
 lines+=['95% 区间由整套几何有放回重抽样 1000 次后，取 2.5% 和 97.5% 分位数得到；比值在同一次重抽样中用模型系数除以配对 DFT 系数。','']
 for kind,label in [('all_occupied','全部占据带 1–280'),('valence','仅价带 113–280')]:
  lines += [f'## {label}：主结果','', '| 来源 | 系数 | 数值 [95% 区间]（meV） | 模型/DFT [95% 区间] |','|---|---|---:|---:|']
  for source in ['DFT']+[m['id'] for m in models]:
   for name in names:
    r=next(r for r in data if r['source']==source and r['structure_set']=='heldout_392' and r['band_range']==kind and r['coefficient']==name);lines.append(f"| {source} | {name} | {r['value_meV']:.6g} [{r['ci95_low_meV']:.6g}, {r['ci95_high_meV']:.6g}] | {r['model_DFT_ratio']:.5g} [{r['ratio_ci95_low']:.5g}, {r['ratio_ci95_high']:.5g}] |")
 lines+=['','## DFT 全部 980 个结构','', '| 能带范围 | 系数 | 数值 [95% 区间]（meV） |','|---|---|---:|']
 for r in data:
  if r['source']=='DFT' and r['structure_set']=='all_980':lines.append(f"|{r['band_range']}|{r['coefficient']}|{r['value_meV']:.6g} [{r['ci95_low_meV']:.6g}, {r['ci95_high_meV']:.6g}]|")
 lines+=['','95% 置信区间：以整套几何为抽样单位，有放回抽取与原集合相同数量的几何，重复 1000 次，每次重拟合 E0、J、K，再取 2.5% 和 97.5% 分位数。比值区间用同一次几何抽样中的模型系数除以 DFT 系数，保留两者相关性；抽样种子 20261016。','']
 unstable=[f"{r['source']}/{r['structure_set']}/{r['band_range']}/{r['coefficient']}" for r in data if r['DFT_bootstrap_denominator_sign_crossing']]
 if unstable:lines+=['DFT bootstrap 分母跨零（比值不稳定）：'+ '；'.join(unstable),'']
 lines+=['## 能分开哪些壳层','',f"2×2 胞中得到独立系数：{', '.join(names)}。周期像按全部有序 (i,j,R) 累加后除以 2，每对只计一次；三个壳层分别有 12、24、12 对。检查壳层对原胞内原子对的权重矩阵是否完全相同，合并结果为 {shell['merged_shells']}。去除每套几何均值后设计矩阵秩为 {shell['feature_rank']}，三个 J 与 K 可独立拟合。",'',f"壳层由 100 套几何平均后的 Cr–Cr 距离确定，范围（Å）：{shell['distance_ranges_A']}。平均消除随机小位移对壳层判断的干扰；层法向为 {shell['normal']}。",'','## 两种带能量算法的差异','','带能量由同一个程序解 Hc=ESc，在均匀 Γ 中心 n×n×1 网格求占据本征值之和，再对 k 等权平均；全部占据带为第 1–280 条，仅价带为第 113–280 条。所有 DFT/模型共用同几何的 S；两种能量差包含最深 112 条半芯带的贡献。','', '| 来源 | 系数 | 仅价带−全部占据（meV） | 相对全部占据变化 |','|---|---|---:|---:|']
 for source in ['DFT']+[m['id'] for m in models]:
  for name in names:
   a=next(r for r in data if r['source']==source and r['structure_set']=='heldout_392' and r['band_range']=='all_occupied' and r['coefficient']==name);b=next(r for r in data if r['source']==source and r['structure_set']=='heldout_392' and r['band_range']=='valence' and r['coefficient']==name);delta=b['value_meV']-a['value_meV'];lines.append(f"|{source}|{name}|{delta:.6g}|{delta/abs(a['value_meV'])*100:.4g}%|")
 lines+=['','## 拟合定义与质量','','最小二乘拟合 E=E0(几何)−Σ_s J_s Σ_对 e_i·e_j−KΣ_i(e_i·z)²，使用原始图内 Cr 的极角、方位角（度）恢复单位方向，不乘磁矩大小或 S²。每个结构集合内按几何分别减去能量与特征均值，等价于给每套几何独立 E0。','', '残差均方根 RMSE=√平均(E−E拟合)²，单位 meV/32 原子胞。R²=1−Σ残差²/Σ(E−同几何平均E)²，衡量固定几何下磁构型能量变化的解释程度；这里明确使用几何内 R²，避免几何能量偏移使 R² 虚高。','', '| 来源 | 集合 | 能带范围 | RMSE（meV/胞） | 几何内 R² |','|---|---|---|---:|---:|']
 for r in data:
  if r['coefficient']==names[0]:lines.append(f"|{r['source']}|{r['structure_set']}|{r['band_range']}|{r['residual_rmse_meV']:.6g}|{r['R2_within_geometry']:.6g}|")
 lines+=['','DFT all_980 使用全部 980 个；heldout_392 为主比较；train_588 为训练集参考，均见 fit.csv。','', '## 第一步检查','', f"100 套几何、980 个结构的 S/H 块集合逐个严格相等，均为 1016 个块。S 正定通过：四点所有几何的最小本征值为 {checks['S_min_eigenvalue']:.10g}。正定性由空间 S 的最小本征值 >0 判断，自旋提升不改变其最小值。",'', f"四点为 {checks['kpoints']}。980 个 DFT H 的第 280/281 带直接带隙全部 >0，最小为 {checks['minimum_gap_eV']:.10g} eV；这里报告逐 k 点 CBM−VBM 的最小值，不将其称为全布里渊区间接带隙。",'',f"100 个 S 文件共 {checks['S_total_bytes']/2**20:.3f} MiB，永久保留于 overlap/，包含轨道顺序已转换的 S、原子和晶格信息。",'','## k 网格收敛','',f"20 个结构（完整清单 control/convergence-structures.json），DFT 和四个模型均比较 6×6 与 9×9。对各能带范围、各 J 计算 |J6−J9|/|J9|，最大为 {conv['maximum_J_relative_difference']*100:.5g}%；按超过 2% 的规则，正式使用 {conv['selected_grid']}×{conv['selected_grid']}×1。各数值见 control/k-convergence.json。",'','## 符号合理性','']
 for r in data:
  if r['source']=='DFT' and r['structure_set'] in ['all_980','heldout_392'] and r['coefficient'] in ['J1','K']:
   expected='铁磁' if r['coefficient']=='J1' else '垂直易轴';sign='符合' if r['value_meV']>0 else '**不符合**';lines.append(f"- {r['structure_set']} / {r['band_range']}：{r['coefficient']}={r['value_meV']:.6g} meV，{sign}{expected}预期。")
 lines+=['','本结果是指定占据带能量的有效 J/K 拟合，不含 DFT 总能量中的双计数等项；因此不直接等同于总能量映射或实验交换常数。未训练、未做 DFT 自洽，也未对训练尺寸相同的 32 原子胞施加超胞校正。','', '## 模型与执行收据','']
 for m in models:lines.append(f"- {m['id']}：epoch {m['epoch']}，{m['source']}；fp64、CPU、batch_size=1。")
 lines+=['','全部作业不申请 GPU，排除 qdd10nb24a01g1。每阶段先用 8 核/32G/4 小时试点，再依据试点峰值 ×1.5 申请资源（调度粒度向上取整）；Slurm 数组没有并发百分比限制。集群仅有 gpu 命名分区，作业 AllocTRES 为 CPU/内存，无 GPU。原始模型 H 使用节点本地 scratch，完成带能量即删除；audit-one-structure/ 仅保留一个结构、一个模型原始输出。完整作业号、耗时、峰值与输入保护 SHA256 前后核对见 completion.json。','']
 (E/'report.md').write_text('\n'.join(lines))

def finish():
 for p in [E/'band-energies.csv',E/'fit.csv',E/'report.md']+list((E/'figures').glob('*')):
  assert p.is_file() and p.stat().st_size>0,str(p)
 before=json.loads((C/'sha256-before.json').read_text());after=json.loads((C/'sha256-after.json').read_text());mismatches=[p for p in before if before[p]!=after[p]];assert not mismatches,mismatches
 receipts=[]
 for p in E.rglob('receipt.json'):
  a=json.loads(p.read_text())
  if 'elapsed_seconds' in a:receipts.append(dict(path=str(p.relative_to(E)),**a))
 output_hashes={str(p.relative_to(E)):sha(p) for p in list((E/'overlap').glob('*.npz'))+[E/'band-energies.csv',E/'fit.csv',E/'report.md']+list((E/'figures').glob('*'))+list((E/'audit-one-structure').glob('*')) if p.is_file()}
 submission_jobs={}
 for p in C.glob('*.json'):
  try:
   v=json.loads(p.read_text())
   if isinstance(v,dict) and isinstance(v.get('job_id'),str):submission_jobs[p.name]=v['job_id']
  except (ValueError,TypeError):pass
 assert all(not r.get('node','').startswith('qdd10nb24a01g1') for r in receipts)
 assert all(r.get('passed',True) for r in receipts)
 from datetime import datetime
 from zoneinfo import ZoneInfo
 started=json.loads((C/'experiment-start.json').read_text())['started_at']
 save(E/'completion.json',dict(status='complete',started_at=started,finished_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),wall_clock_elapsed_seconds=time.time()-datetime.fromisoformat(started).timestamp(),share_free_bytes=shutil.disk_usage('/share').free,submission_job_ids=submission_jobs,output_SHA256=output_hashes,job_ids=sorted({r['job_id'] for r in receipts}),receipts=receipts,total_task_elapsed_seconds=sum(r['elapsed_seconds'] for r in receipts),peak_node_local_scratch_bytes=max(r.get('peak_scratch_bytes',0) for r in receipts),peak_RSS_bytes=max(r.get('peak_RSS_bytes',0) for r in receipts),sha256=dict(algorithm='SHA256',protected_file_count=len(before),all_unchanged=True,mismatches=mismatches,before='control/sha256-before.json',after='control/sha256-after.json'),storage=dict(S_count=100,S_bytes=json.loads((E/'overlap-checks.json').read_text())['S_total_bytes'],retained_bytes=sum(p.stat().st_size for p in E.rglob('*') if p.is_file()),raw_model_audit_structure_count=1),outputs=['band-energies.csv','fit.csv','report.md','figures/coefficients-all_occupied.png','figures/coefficients-all_occupied.pdf','figures/coefficients-valence.png','figures/coefficients-valence.pdf'],constraints=dict(cpu_only=True,training=False,DFT_SCF=False,excluded_node='qdd10nb24a01g1')))
def selfcheck():
 d=design();known=np.array([1.7,-.4,.2,.075]);assert d['X'].shape[1]==4
 offsets={g:100+3*i for i,g in enumerate(np.unique(d['geometry']))};fake=[]
 for sid,g,x in zip(d['ids'],d['geometry'],d['X']):
  for source,factor in [('DFT',1),('synthetic_model',.37)]:fake.append(dict(structure_id=str(sid),source=source,band_range='all_occupied',k_grid='6x6x1',energy_eV=(offsets[g]+x@(known*factor))/1000))
 rr=fit_data(fake,'synthetic_model','all_occupied',set(d['ids']),'6x6x1',1000);error=max(abs(r['value_meV']-known[i]*.37) for i,r in enumerate(rr));ratioerror=max(abs(r['model_DFT_ratio']-.37) for r in rr);assert error<1e-9 and ratioerror<1e-9,(error,ratioerror)
 assert all(abs(r['ratio_ci95_low']-.37)<1e-8 and abs(r['ratio_ci95_high']-.37)<1e-8 for r in rr)
 save(C/'fit-selfcheck.json',dict(passed=True,known_coefficients_meV=known.tolist(),known_model_DFT_ratio=.37,maximum_coefficient_error_meV=error,maximum_ratio_error=ratioerror,test='recover known magnetic coefficients and paired geometry-bootstrap ratio with arbitrary geometry offsets',bootstrap_replicates=1000))

def run(pilot):
 start=time.time();scratch=Path(tempfile.mkdtemp(prefix='cri3-exchange-fit-'+os.environ['SLURM_JOB_ID']+'-',dir='/tmp'));monitor=Monitor(scratch);dest=E/'pilot-fit' if pilot else E/'final-fit';dest.mkdir(exist_ok=True);success=False
 try:
  if pilot:selfcheck()
  data=collect();fitted=fit_all(data);figures(fitted);report(fitted)
  before=json.loads((C/'sha256-before.json').read_text());after={p:sha(p) for p in before};save(C/('sha256-pilot-after.json' if pilot else 'sha256-after.json'),after);assert before==after,'protected input SHA256 changed';success=True
 finally:
  monitor.close();shutil.rmtree(scratch);save(dest/'receipt.json',dict(passed=success,job_id=os.environ['SLURM_JOB_ID'],node=socket.gethostname(),elapsed_seconds=time.time()-start,peak_RSS_bytes=monitor.rss,peak_scratch_bytes=monitor.disk,scratch_removed=True,pilot=pilot))
 if not pilot:finish()
if __name__=='__main__':
 if sys.argv[1]=='convergence':convergence()
 elif sys.argv[1]=='pilot':run(True)
 elif sys.argv[1]=='final':run(False)
