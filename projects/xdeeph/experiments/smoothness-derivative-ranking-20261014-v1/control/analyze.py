import os
from pathlib import Path
E=Path(__file__).resolve().parent.parent; R=E.parents[1]; OLD=R/'experiments/smoothness-figure-20261013-v1'; ROB=R/'experiments/smoothness-robustness-20261014-v1'
os.environ.update(CUDA_VISIBLE_DEVICES='',MPLBACKEND='Agg',MPLCONFIGDIR=str(E/'control/mpl'),PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4')
import numpy as np
import json,csv,hashlib,itertools,time
from scipy.stats import spearmanr,rankdata
import matplotlib.pyplot as plt
from matplotlib import font_manager
font=R/'control/energy-validation-20261009-v1/fonts/NotoSansCJKsc-Regular.otf'
font_manager.fontManager.addfont(font)
plt.rcParams.update({'font.family':'Noto Sans CJK SC','axes.unicode_minus':False,'font.size':10,'pdf.fonttype':42})
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
 return h.hexdigest()
def save(name,x): (E/name).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False))
start={}
def frozen(p):
 p=Path(p)
 if str(p) not in start: start[str(p)]=sha(p)
 return p
def load(p): return json.loads(frozen(p).read_text())
def write(name,rs):
 with (E/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def desc(m):return ('Gaussian' if m['basis'][0]=='G' else 'Bessel')+' '+m['basis'][1:]+' 个基函数，'+('短训练' if m['stage']=='short' else '长训练')
models=load(OLD/'control/models.json');tasks=load(OLD/'control/tasks.json');defs=load(OLD/'control/scan-definition.json');pairs=load(OLD/'control/matched-models.json');rm=load(ROB/'control/models.json')
for p in [R/'HANDOFF.md',R/'AGENTS.md',R.parent.parent/'AGENTS.md',OLD/'control/analyze-v2.py',ROB/'control/workflow.py',font]:frozen(p)
selections={mat:load(OLD/f'control/{mat}-figure-selection-v2.json')['first'] for mat in defs}
# Read the exact saved top-half membership; only harmonic 1 is needed.
masks={m['id']:np.zeros((28,28,2),bool) for m in models}
with frozen(OLD/'spectrum-v2.csv').open() as f:
 next(f)
 for line in f:
  v=line.rstrip().split(',')
  if v[8]=='1':masks[v[0]][int(v[5]),int(v[6]),0 if v[7]=='real' else 1]=bool(int(v[-1]))
assert all(x.sum()==784 for x in masks.values())
print('MASKS_READ',flush=True)
n=np.arange(181); h=np.pi/180; rows=[];fdrows=[];cutrows=[];curves={};raw={};sens=[]
def analyze(m,blocks,mask,location=0,maskmode='main-fixed'):
 y=np.stack([blocks.real,blocks.imag],axis=-1).reshape(360,-1)*1000; active=mask.ravel();z=y-y.mean(0);f=np.fft.rfft(z,axis=0)/360
 amp=2*np.abs(f);amp[-1]*=.5;floor=np.median(amp[120:181],axis=0)
 # First sustained 5-order window beneath 10 times the per-component numerical floor.
 def cutoff(factor):
  cut=np.full(y.shape[1],120,int)
  for j in range(1,116):
   hit=(cut==120)&np.all(amp[j:j+5]<=factor*floor,axis=0);cut[hit]=j
  return cut
 cut=cutoff(10); keep=(n[:,None]<cut[None]);keep[0]=False
 if maskmode=='main-fixed':
  for c in np.flatnonzero(active):cutrows.append(dict(model=m['id'],location=location,row=int(c//56),column=int(c//2%28),component='real' if c%2==0 else 'imaginary',first_floor_order=int(cut[c]),floor_amplitude_meV=float(floor[c])))
 p=2*np.abs(f)**2;p[0]=0;p[-1]*=.5
 out=[]
 for k in range(5):
  pk=p*n[:,None]**(2*k)
  # Odd Nyquist derivative vanishes at the 360 sampled angles (real trigonometric interpolant).
  if k%2:pk[-1]=0
  fullD=np.sqrt(pk.sum(0));fullR=np.sqrt(pk[9:].sum(0));sig=pk*keep;D=np.sqrt(sig.sum(0));RR=np.sqrt(sig[9:].sum(0))
  floorD=np.divide((pk*(~keep)).sum(0),pk.sum(0),out=np.zeros_like(D),where=fullD>0)
  floorR=np.divide((pk*(~keep))[9:].sum(0),pk[9:].sum(0),out=np.zeros_like(D),where=fullR>0)
  row=dict(model=m['id'],material=m['material'],basis=m['basis'],stage=m['stage'],seed=m['seed'],location=location,mask_mode=maskmode,k=k,selected_components=int(active.sum()),cutoff_order_median=float(np.median(cut[active])))
  for version,dd,rr in [('prefloor',D,RR),('all',fullD,fullR)]:
   rel=np.divide(rr,dd,out=np.zeros_like(dd),where=dd>0)
   for metric,a in [('D',dd),('R',rr),('r',rel)]:
    row[f'{metric}_{version}_median']=float(np.median(a[active]));row[f'{metric}_{version}_p90']=float(np.quantile(a[active],.9))
  for metric,a in [('D',floorD),('R',floorR)]:
   row[f'{metric}_floor_power_fraction_median']=float(np.median(a[active]));row[f'{metric}_floor_power_fraction_p90']=float(np.quantile(a[active],.9))
  row['floor_dominated']=bool(row['R_floor_power_fraction_median']>=.5 or row['D_floor_power_fraction_median']>=.5)
  row['floor_contaminated_10pct']=bool(row['R_floor_power_fraction_p90']>=.1)
  out.append(row)
  if location==0 and maskmode=='main-fixed':
   for factor in [5,20]:
    ss=pk*(n[:,None]<cutoff(factor)[None]);dd=np.sqrt(ss.sum(0));rr=np.sqrt(ss[9:].sum(0));rel=np.divide(rr,dd,out=np.zeros_like(dd),where=dd>0)
    sens.append(dict(model=m['id'],material=m['material'],stage=m['stage'],basis=m['basis'],k=k,floor_factor=factor,r_median=float(np.median(rel[active]))))
  if k in [1,2] and maskmode=='main-fixed':
   mult=(1j*n)**k;ff=f*mult[:,None];ff[-1]=ff[-1].real
   spectral=np.fft.irfft(ff*360,n=360,axis=0)
   diff=(np.roll(z,-1,axis=0)-np.roll(z,1,axis=0))/(2*h) if k==1 else (np.roll(z,-1,axis=0)-2*z+np.roll(z,1,axis=0))/h**2
   for version,kk in [('all',np.ones_like(keep)),('prefloor',keep)]:
    yf=np.fft.irfft(f*kk*360,n=360,axis=0)
    finite=(np.roll(yf,-1,axis=0)-np.roll(yf,1,axis=0))/(2*h) if k==1 else (np.roll(yf,-1,axis=0)-2*yf+np.roll(yf,1,axis=0))/h**2
    sp=np.fft.irfft(ff*kk*360,n=360,axis=0);err=np.sqrt(np.mean((finite-sp)**2,axis=0));den=np.sqrt(np.mean(sp**2,axis=0));rel=np.divide(err,den,out=np.zeros_like(err),where=den>0)
    fdrows.append(dict(model=m['id'],location=location,k=k,version=version,relative_L2_error_median=float(np.median(rel[active])),relative_L2_error_p90=float(np.quantile(rel[active],.9)),absolute_error_median_meV_per_radian_k=float(np.median(err[active]))))
 if location==0 and m['id'] in pairs[m['material']]['short']+pairs[m['material']]['long']:
  s=selections[m['material']];idx=(s['row']*28+s['column'])*2+(s['component']!='real');curves[m['id']]=[]
  for k in range(4):
   ff=f[:,idx]*(1j*n)**k*keep[:,idx];ff[-1]=ff[-1].real
   curves[m['id']].append(np.fft.irfft(ff*360,n=360))
 return out
for mi,m in enumerate(models):
 points=[]
 for ti,t in enumerate(tasks):
  if t['model_index']!=mi:continue
  for kind,index,value in t['points']:
   if kind!='direction':continue
   path=frozen(OLD/'tasks'/f'{ti:04d}'/f'{defs[m["material"]]["structure_id"]}__{kind}-{index:03}.npz')
   with np.load(path,allow_pickle=False) as zz:
    a=zz['onsite'];assert a.dtype==np.complex128 and a.shape==(28,28) and int(zz['index'])==index;points.append((index,a.copy()))
 points.sort(key=lambda x:x[0]);assert [x[0] for x in points]==list(range(360));blocks=np.stack([x[1] for x in points]);rows.extend(analyze(m,blocks,masks[m['id']]))
 if any(m['id']==x['id'] for x in rm):raw[m['id']]=blocks
 print('MODEL',mi+1,m['id'],flush=True)
robrows=[]
for mi,m in enumerate(rm):
 robrows.extend([dict(x) for x in rows if x['model']==m['id']])
 for loc in range(1,5):
  path=frozen(ROB/'tasks'/f'{mi:02d}-{loc}'/'onsite-audit.npz')
  with np.load(path,allow_pickle=False) as zz:
   b=zz['onsite'].copy();assert b.shape==(360,28,28) and b.dtype==np.complex128;assert np.array_equal(zz['angle_deg'],np.arange(360))
  robrows.extend(analyze(m,b,masks[m['id']],loc))
  yy=np.stack([b.real,b.imag],axis=-1);v=np.sqrt(np.mean((yy-yy.mean(0))**2,axis=0)).ravel();local=np.zeros(1568,bool);local[np.argsort(v,kind='stable')[::-1][:784]]=True
  robrows.extend(analyze(m,b,local.reshape(28,28,2),loc,'local-top-half'))
write('model-derivatives.csv',rows);write('finite-difference-comparison.csv',fdrows);write('component-floor-cutoffs.csv',cutrows);write('robustness-derivatives.csv',robrows);write('floor-threshold-sensitivity.csv',sens)
# No model affected by amplified numerical floor may enter a ranking at that k.
groups=[];ranks=[];corr=[];basis=['G96','G128','G160','B12','B16','B20']
for mat,stage,k in itertools.product(defs,['short','long'],range(5)):
 rr=[r for r in rows if (r['material'],r['stage'],r['k'])==(mat,stage,k)];means=[];sds=[]
 for bs in basis:
  a=np.log10([r['r_prefloor_median'] for r in rr if r['basis']==bs]);means.append(float(a.mean()))
  if len(a)>1:sds.append(float(a.std(ddof=1)))
 within=float(np.sqrt(np.mean(np.array(sds)**2)));between=float(np.std(means,ddof=1));ratio=between/within;valid=not any(r['floor_dominated'] for r in rr)
 order=[basis[i] for i in np.argsort(means)];groups.append(dict(material=mat,stage=stage,k=k,within_seed_log10_sd=within,between_basis_log10_sd=between,separation_ratio=ratio,n_floor_dominated=sum(r['floor_dominated'] for r in rr),eligible_for_ranking=valid,can_distinguish_bases=bool(valid and ratio>=2),basis_order_low_to_high=','.join(order)))
 for ver in ['prefloor','all']:
  sr=sorted(rr,key=lambda x:x[f'r_{ver}_median'])
  for rank,r in enumerate(sr,1):ranks.append(dict(material=mat,stage=stage,k=k,version=ver,rank=rank,model=r['model'],r_median=r[f'r_{ver}_median'],eligible=valid))
for mat,stage,ver,ka,kb in itertools.product(defs,['short','long'],['prefloor','all'],range(5),range(5)):
 if ka>=kb:continue
 aa=sorted([r for r in rows if (r['material'],r['stage'],r['k'])==(mat,stage,ka)],key=lambda r:r['model']);bb=sorted([r for r in rows if (r['material'],r['stage'],r['k'])==(mat,stage,kb)],key=lambda r:r['model'])
 corr.append(dict(material=mat,stage=stage,version=ver,k_a=ka,k_b=kb,spearman=float(spearmanr([r[f'r_{ver}_median'] for r in aa],[r[f'r_{ver}_median'] for r in bb]).statistic),eligible=not any(r['floor_dominated'] for r in aa+bb)))
poscorr=[];posranks=[]
for mat,k,ver,mode in itertools.product(defs,range(5),['prefloor','all'],['main-fixed','local-top-half']):
 locs={}
 for loc in range(5):
  rr=sorted([r for r in robrows if r['material']==mat and r['k']==k and r['location']==loc and r['mask_mode']==('main-fixed' if loc==0 else mode)],key=lambda r:r['model']);locs[loc]=rr
  for rank,r in enumerate(sorted(rr,key=lambda r:r[f'r_{ver}_median']),1):posranks.append(dict(material=mat,k=k,version=ver,mask_mode=mode,location=loc,rank=rank,model=r['model'],floor_dominated=r['floor_dominated']))
 for a,b in itertools.combinations(range(5),2):
  aa,bb=locs[a],locs[b];assert [x['model'] for x in aa]==[x['model'] for x in bb]
  poscorr.append(dict(material=mat,k=k,version=ver,mask_mode=mode,location_a=a,location_b=b,spearman=float(spearmanr([r[f'r_{ver}_median'] for r in aa],[r[f'r_{ver}_median'] for r in bb]).statistic),eligible=not any(r['floor_dominated'] for r in aa+bb)))
write('group-ranking-check.csv',groups);write('model-rankings.csv',ranks);write('rank-correlations.csv',corr);write('position-rank-correlations.csv',poscorr);write('position-rankings.csv',posranks)
chosen={}
for mat in defs:
 eligible=[k for k in range(5) if all(g['eligible_for_ranking'] for g in groups if g['material']==mat and g['k']==k)]
 chosen[mat]=max(eligible,key=lambda k:min(g['separation_ratio'] for g in groups if g['material']==mat and g['k']==k)) if eligible else 0
save('chosen-derivative-order.json',dict(chosen=chosen,rule='Among orders with no median floor-power dominance in either training group, maximize the smaller short/long between-basis / within-seed log10 SD ratio; descriptive selection, not independent validation.'))
colors=dict(zip(basis,['#0072B2','#56B4E9','#009E73','#D55E00','#E69F00','#CC79A7']))
for mat in defs:
 fig=plt.figure(figsize=(18,13),layout='constrained');gs=fig.add_gridspec(3,4,height_ratios=[1,1.2,1.1]);ids=pairs[mat]['short']+pairs[mat]['long']
 for k in range(4):
  ax=fig.add_subplot(gs[0,k])
  for mid in ids:
   m=next(x for x in models if x['id']==mid);ax.plot(np.arange(360),curves[mid][k],color=colors[m['basis']],ls='-' if m['stage']=='short' else '--',label=desc(m))
  ax.set(xlabel='磁矩转动角度（度）',ylabel='减去均值的 onsite 矩阵元（meV）' if k==0 else f'onsite 矩阵元的 {k} 阶角度导数（meV/弧度$^{k}$）',title=f'(a) {k} 阶；仅保留数值底之前的谱');ax.grid(alpha=.2)
  if k==0:ax.legend(fontsize=7)
 ax=fig.add_subplot(gs[1,:])
 for m in models:
  if m['material']!=mat:continue
  rr=[r for r in rows if r['model']==m['id']];ax.semilogy(range(5),[r['r_prefloor_median'] for r in rr],color=colors[m['basis']],ls='-' if m['stage']=='short' else '--',alpha=.6)
  ax.scatter([r['k'] for r in rr if r['floor_dominated']],[r['r_prefloor_median'] for r in rr if r['floor_dominated']],marker='x',color=colors[m['basis']],s=45)
 for bs,stage in itertools.product(basis,['short','long']):ax.plot([],[],color=colors[bs],ls='-' if stage=='short' else '--',label=desc(dict(basis=bs,stage=stage)))
 ax.set(xlabel='对弧度角度求导的阶数',ylabel='第9阶及以上起伏 / 总起伏（无量纲；分量中位数）',title='(b) 每条线一个模型；截断谱；× 表示全谱已被数值底主导，禁用于排名',xticks=range(5));ax.legend(ncol=4,fontsize=8);ax.grid(alpha=.2)
 k=chosen[mat]
 for si,stage in enumerate(['short','long']):
  ax=fig.add_subplot(gs[2,si*2:(si+1)*2])
  for bi,bs in enumerate(basis):
   rr=[r for r in rows if (r['material'],r['stage'],r['basis'],r['k'])==(mat,stage,bs,k)];a=[r['r_prefloor_median'] for r in rr];ax.scatter(bi+np.linspace(-.12,.12,len(a)),a,color=colors[bs]);ax.plot([bi-.18,bi+.18],[10**np.mean(np.log10(a))]*2,color=colors[bs]);
   for x,r in zip(bi+np.linspace(-.12,.12,len(a)),rr):ax.annotate(str(r['seed']),(x,r['r_prefloor_median']),fontsize=7,xytext=(2,3),textcoords='offset points')
  g=next(g for g in groups if (g['material'],g['stage'],g['k'])==(mat,stage,k));ax.set_yscale('log');ax.set(xticks=range(6),xticklabels=[desc(dict(basis=bs,stage=stage)).replace('，','\n') for bs in basis],ylabel='第9阶及以上起伏 / 总起伏（无量纲；分量中位数）',title=f'(c) {k} 阶；基函数/种子离散比 {g["separation_ratio"]:.2f}；'+('达到2倍' if g['can_distinguish_bases'] else '不足以可靠排名'));ax.tick_params(axis='x',labelsize=8);ax.grid(alpha=.2)
 s=selections[mat];fig.suptitle(f'{mat}：角度导数与模型排名；(a) 沿用主图 {s["label"]}\n(c) 选 {k} 阶：避开数值底主导，并使短/长训练中较小的基函数/种子离散比最大',fontsize=13)
 fig.savefig(E/f'{mat}-derivative-ranking.png',dpi=300);fig.savefig(E/f'{mat}-derivative-ranking.pdf');plt.close(fig)
notes=['# 转动曲线求导以后，能不能排名','', '所有数据来自已有 onsite 文件，没有推理。原始数值按 eV 读取，乘1000转为 meV，不采信旧 npz 的 meV 标签。52 个模型均为360点，步长1度。位置检查有8个模型，每个5个位置；第0位置复用主实验，另4位置读取 robustness 的 audit。', '', '先把每个矩阵元分成实部和虚部，各自减去360点均值。傅里叶系数乘 (i n)^k 得到第 k 阶弧度导数；幅度放大 n^k。这里的“精确”指360点的周期三角插值函数，无法保证未采样的真实曲线，也无法消除舍入误差。180阶是奈奎斯特余弦，奇数阶导数在这些采样点为0，偶数阶照常；指标按采样点均方根计算。', '', '总起伏 D_k 是导数减均值后，360个数平方取平均再开方。细碎起伏 R_k 先去掉第0到第8阶，再求同样的均方根。二者单位为 meV/弧度^k。相对细碎度 r_k=R_k/D_k，没有单位；越小表示细碎起伏占比越低。每个分量先算比值，再在 spectrum-v2.csv 标出的变化最大一半（784分量）中取中位数和90%分位数，不是用两个中位数相除。', '', '每个分量用120–180阶幅度的中位数估计数值底，从第1阶开始寻找连续5阶都低于数值底10倍的首阶；只保留它之前的阶。一直没有找到则截到119阶。它是保守经验切分，不是真实误差界。另存5倍和20倍切分敏感性表。CSV 同时给截断谱与全谱；数值底占比是被丢弃部分的平方起伏占全谱平方起伏的比例（功率比例，不是幅度比）。总起伏或细碎起伏的分量中位数占比≥50%即标记主导，该模型所在组的该阶禁用于排名；90%分位占比≥10%另标记污染。', '', '1度中心差分对一阶使用左右邻点之差除2步长，二阶用左右邻点之和减2倍中心值除步长平方，首尾周期衔接。比较相同谱的有限差分与傅里叶导数，报告逐分量相对L2误差（差的均方根/傅里叶导数均方根）的中位数和90%分位数。全谱版本包含被放大的底噪。']
for k in [1,2]:
 for v in ['prefloor','all']:
  rr=[r for r in fdrows if r['location']==0 and r['k']==k and r['version']==v];a=[r['relative_L2_error_median'] for r in rr];b=[r['relative_L2_error_p90'] for r in rr];notes.append(f'{k}阶 {v}：52模型的中位相对L2误差范围 {min(a):.3g}–{max(a):.3g}，分量90%误差范围 {min(b):.3g}–{max(b):.3g}。')
notes+=['','排名按每模型 r_k 分量中位数从小到大排。基函数比较先取 log10，再求各基函数跨种子平均；同基函数种子标准差的平方取平均开根号，是种子内离散；6个基函数平均值的样本标准差，是基函数间离散。CrI3每种有3种子；NiBr2只用G96的3种子作参照，其余5种只有单种子，结论更弱。两种离散比达到2且无底噪主导，才称有区分能力；这不是显著性检验，也不保证相邻每对基函数都有可分辨差异。']
for mat in defs:
 for stage in ['short','long']:
  notes.append('\n'+mat+' '+stage+'：')
  for g in groups:
   if g['material']==mat and g['stage']==stage:notes.append(f'k={g["k"]}：种子内 {g["within_seed_log10_sd"]:.3f}，基函数间 {g["between_basis_log10_sd"]:.3f}（log10），比值 {g["separation_ratio"]:.2f}；底噪主导 {g["n_floor_dominated"]} 个；'+('有区分能力，候选顺序 '+g['basis_order_low_to_high'] if g['can_distinguish_bases'] else '不作为可靠名次')+'。')
  cc=[c for c in corr if c['material']==mat and c['stage']==stage and c['version']=='prefloor' and c['k_a']==0];notes.append('与0阶的模型名次 Spearman：'+', '.join(f'{c["k_b"]}阶 {c["spearman"]:.3f}'+('（禁止排名）' if not c['eligible'] else '') for c in cc)+'。')
for k in range(5):
 rr=[r for r in rows if r['k']==k];notes.append(f'\nk={k}：52模型细碎起伏数值底功率中位占比范围 {min(r["R_floor_power_fraction_median"] for r in rr):.2%}–{max(r["R_floor_power_fraction_median"] for r in rr):.2%}；{sum(r["floor_dominated"] for r in rr)}/52 被底噪主导。')
for mat in defs:
 notes.append(f'\n{mat} 图(c)选 {chosen[mat]} 阶：在短、长训练都没有分量中位底噪主导的阶里，选两组离散比中较小者最大的阶；它是展示性选择，不能当独立验证。')
 for k in range(5):
  a=[c['spearman'] for c in poscorr if c['material']==mat and c['k']==k and c['version']=='prefloor' and c['mask_mode']=='main-fixed'];notes.append(f'{mat} {k}阶：5位置两两 Spearman 范围 {min(a):.3f}–{max(a):.3f}，均值 {np.mean(a):.3f}；只比较该材料的4个模型，包含不同训练长短，不外推到52模型。')
notes+=['','位置主检查固定使用原实验每模型的784个分量，避免换位置时换指标；另表给各位置重新选一半的敏感性结果。所有阶都存了名次供诊断，eligible=false 的名次不能当科学排名。']
# Add threshold rank sensitivity and actual robustness rank agreement to the plain-language answer.
thresholdchecks=[]
for mat,stage,k,factor in itertools.product(defs,['short','long'],range(5),[5,20]):
 aa=sorted([r for r in rows if (r['material'],r['stage'],r['k'])==(mat,stage,k)],key=lambda r:r['model']);bb=sorted([r for r in sens if (r['material'],r['stage'],r['k'],r['floor_factor'])==(mat,stage,k,factor)],key=lambda r:r['model']);thresholdchecks.append(dict(material=mat,stage=stage,k=k,floor_factor=factor,spearman_vs_factor10=float(spearmanr([r['r_prefloor_median'] for r in aa],[r['r_median'] for r in bb]).statistic)))
write('floor-threshold-rank-correlations.csv',thresholdchecks)
answers=[]
for mat,stage in itertools.product(defs,['short','long']):
 gg=[g for g in groups if g['material']==mat and g['stage']==stage and g['can_distinguish_bases']];answers.append(mat+' '+stage+'：'+('在 '+','.join(str(g['k']) for g in gg)+' 阶达到2倍门槛，候选顺序见表，但相邻基函数与位置稳定性需另看，不能据此承诺唯一稳定全排名' if gg else '没有一阶满足可靠排名门槛，种子差异与基函数差异相近或更大'))
notes.append('\n直接回答：求导是否带来稳定排名，不能只看导数变大。'+ '；'.join(answers)+'。高阶会把数值底一起放大，底噪主导阶已剔除；不同阶和不同位置的 Spearman 及每位置名次已列在表中，存在名次互换就不能宣称稳定全排名。')
(E/'figure-notes.md').write_text('\n'.join(notes)+'\n')
end={p:sha(Path(p)) for p in start};save('preservation-check.json',dict(start=start,end=end,unchanged=start==end,files=len(start),no_inference=True,old_code_read_only=True,handoff_unchanged=start[str(R/'HANDOFF.md')]==end[str(R/'HANDOFF.md')]))
assert start==end
save('completion.json',dict(done=True,models=52,model_k_rows=len(rows),robustness_models=8,locations=5,job_id=os.environ.get('SLURM_JOB_ID'),chosen=chosen))
print('COMPLETE',json.dumps(groups,ensure_ascii=False),flush=True)
