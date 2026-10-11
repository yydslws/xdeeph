import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
import json,csv,hashlib,re,warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr,rankdata
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path('/share/lws/projects/xdeeph');D=R/'experiments/dtr-physics-20261011-v1';O=R/'results/summaries/basis-seeds-followup-20261010-v1';M=O/'mechanism'; hashes={}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
 return h.hexdigest()
def protect(p):
 p=Path(p)
 if p.is_file() and str(p) not in hashes:hashes[str(p)]=sha(p)
 return p
def js(p):return json.loads(protect(p).read_text())
def csvread(p):return pd.read_csv(protect(p))
def savehash(end=False):
 after={p:sha(Path(p)) for p in hashes} if end else {}
 (D/'preservation-check.json').write_text(json.dumps(dict(before=hashes,after=after,all_unchanged=all(after[p]==v for p,v in hashes.items()) if end else None),indent=2))
protect(R/'HANDOFF.md');protect(R/'AGENTS.md')
(D/'control/predeclared.md').write_text('先定标准：stage 内及轨迹内 DTR 对 |J13比值−1| 接近零或负、而 MAE 为正，支持毛刺不反映该物理误差；stage 内 DTR 明显正相关且95%区间不含零，支持有物理意义。分定义分析，不把负相关自动解释为无害。bootstrap 2000次 seed20261011，按模型/轨迹成组抽样；单条轨迹只有一个独立组，无法估计有效组bootstrap区间。epoch p值仅描述。\n')
plans=js(O/'models-plan.json')+js(R/'control/basis-seeds-followup-20261010-v1/existing-ni-supplement/models.json')+js(M/'models.json')
modelmap={m['id']:m for m in plans};wide=csvread(O/'NiBr2/trajectory-report/all-wide-models.csv');oldmetrics=csvread(O/'NiBr2/trajectory-report/checkpoint-metrics.csv')
formal=csvread(R/'results/summaries/basis-size-comparison/NiBr2.csv')
robpath=R/'results/NiBr2/robust-implied-exchange-20261010-v1/completed-results/model-summary-all-forms.csv';rob=csvread(robpath)
bandpath=R/'results/NiBr2/band-exchange-first-order-20261010-v1/band-J13-Huber.csv';band=csvread(bandpath)
blockpath=R/'results/NiBr2/band-exchange-first-order-20261010-v1/block-J13-error-contributions.csv';block=csvread(blockpath)
protect(M/'definition.json');protect(R/'results/NiBr2/robust-implied-exchange-20261010-v1/analysis-definition.json')
rows=[];excluded=[]
ids=set(wide.model)|set(modelmap)
for mid in sorted(ids):
 if not mid.startswith('NiBr2'):continue
 m=modelmap.get(mid,{})
 mechpath=M/'models'/mid/'completion.json';mech=js(mechpath) if mechpath.exists() else {}
 basis=m.get('basis',re.search(r'(G\d+|B\d+)',mid)[0]);stage=m.get('stage','long');seed=int(m.get('seed',42));epoch=m.get('epoch') or mech.get('epoch')
 trajectory=m.get('trajectory') or (re.sub(r'-epoch\d+$','',mid) if '-epoch' in mid else '')
 if '-short-' in mid:stage='short'
 source=m.get('source_model');kind=m.get('kind','best')
 if source:
  src=Path(source)
  if epoch is None:
   ep=list((src/f'params/{kind}.pytree').glob('epoch_*'));epoch=int(ep[0].name[6:]) if len(ep)==1 else None
  for f in [src/'train.toml',src/'variables.json',*(src/f'params/{kind}.pytree/epoch_{epoch}').rglob('*')]:
   if f.is_file():protect(f)
  for f in (src/f'states/{kind}.pytree/epoch_{epoch}').rglob('*'):
   if f.is_file():protect(f)
 row=dict(model=mid,basis=basis,stage=stage,seed=seed,epoch=epoch,trajectory=trajectory,cluster=trajectory or mid,checkpoint_source=source,checkpoint_kind=kind)
 # Always recompute wide from exactly20 completed structures; no legacy fallback.
 dirs=O/'NiBr2/jobs'/mid;fs=list(dirs.glob('*/direction-residuals.csv'))
 if len(fs)==20 and all((f.parent/'completion.json').exists() and js(f.parent/'completion.json').get('done') for f in fs):
  vals=[]
  for f in fs:vals.extend(csvread(f)['residual'].tolist())
  row.update(DTR_wide_geometric=float(np.exp(np.log(vals).mean())),DTR_source_files=json.dumps([str(f) for f in fs]),DTR_definition='wide20; equal structure/atom/azimuth log mean; N3 fp64 bs1')
 elif mid in set(wide.model):
  v=wide[wide.model==mid].iloc[0];row.update(DTR_wide_geometric=float(v.DTR),DTR_source_files=str(O/'NiBr2/trajectory-report/all-wide-models.csv'),DTR_definition='wide20 geometric')
 if mech:
  row.update(validation_MAE=mech['validation_mae'],MAE_source=str(mechpath),J13_mechanism_train300_Huber_all_direction_only_valence109_288=mech['valence_exchange_ratio'],J13_mechanism_source=str(mechpath),Br_onsite_gap_abs=abs(mech['Br_onsite_gap']),Ni_onsite_gap_abs=abs(mech['Ni_onsite_gap']),onsite_source=str(mechpath))
 if seed==42 and not trajectory:
  q=formal[(formal.stage==stage)&(formal.absolute_basis_num.astype(int)==int(basis[1:]))&(formal.basis_type==('gaussian' if basis[0]=='G' else 'bessel'))].iloc[0]
  row.update(validation_MAE=float(q.validation_mae),MAE_source=str(R/'results/summaries/basis-size-comparison/NiBr2.csv')+'; '+q.training_log_path);protect(q.training_log_path)
  label=basis+'-'+stage
  b=band[(band.model==label)&(band.method=='Huber_all300')&(band.bands=='109–288')]
  if len(b):row.update(J13_mechanism_train300_Huber_all_direction_only_valence109_288=float(b.iloc[0].model_over_DFT),J13_mechanism_source=str(bandpath))
  blocks=block[block.model==label].set_index('block');col='shared_total_deltaE1_Huber_weights_J13_error'
  if len(blocks):row.update(Br_onsite_gap_abs=abs(blocks.loc['Br_onsite',col]),Ni_onsite_gap_abs=abs(blocks.loc['Ni_onsite_semicore',col]+blocks.loc['Ni_onsite_valence',col]),onsite_source=str(blockpath))
  v=rob[rob.model==label]
  if len(v):
   for c in rob.columns:
    if c.endswith('J1+J3_model_over_DFT'):row['J13_robust_'+c]=float(v.iloc[0][c]);row['source__J13_robust_'+c]=str(robpath)
 if all(k in row for k in ['DTR_wide_geometric','validation_MAE']) and any(k.startswith('J13_') and not k.endswith('source') for k in row):rows.append(row)
 else:excluded.append(dict(model=mid,reason='missing wide20 or MAE or J; no se-taylor-v1 substitution',has_wide='DTR_wide_geometric' in row,has_mechanism=bool(mech)))
print('HASHED',len(hashes),'eligible',len(rows),'excluded',len(excluded),flush=True);savehash()
df=pd.DataFrame(rows);jcols=[c for c in df if c.startswith('J13_') and c!='J13_mechanism_source']
for c in jcols:df['error__'+c]=abs(df[c]-1)
df.to_csv(D/'model-checkpoint-metrics.csv',index=False);pd.DataFrame(excluded).to_csv(D/'excluded.csv',index=False)
rng=np.random.default_rng(20261011);corr=[]
def coef(d,a,b,partial=False):
 if len(d)<3:return np.nan
 x=rankdata(d[a]);y=rankdata(d[b])
 if partial:
  # Ranks within stage, then stage means removed; explicitly requested rank residual definition.
  x=d.groupby('stage')[a].rank().to_numpy();y=d.groupby('stage')[b].rank().to_numpy()
  for st in d.stage.unique():
   ix=d.stage.to_numpy()==st;x[ix]-=x[ix].mean();y[ix]-=y[ix].mean()
 if np.std(x)==0 or np.std(y)==0:return np.nan
 return float(np.corrcoef(x,y)[0,1])
for jc in jcols:
 err='error__'+jc
 for a,b in [('DTR_wide_geometric',err),('validation_MAE',err),('DTR_wide_geometric','validation_MAE')]:
  data=df.dropna(subset=[a,b]);groups=[('all',data,False),('short',data[data.stage=='short'],False),('long',data[data.stage=='long'],False),('stage_rank_partial',data,True)]
  groups += [('trajectory:'+t,g.sort_values('epoch'),False) for t,g in data[data.trajectory.fillna('')!=''].groupby('trajectory') if len(g)>2]
  for label,g,partial in groups:
   if len(g)<3:continue
   clusters=g.cluster.unique();boot=[]
   if len(clusters)>1:
    for _ in range(2000):
     draw=rng.choice(clusters,len(clusters),replace=True);dd=pd.concat([g[g.cluster==c] for c in draw],ignore_index=True);v=coef(dd,a,b,partial)
     if np.isfinite(v):boot.append(v)
   lo,hi=np.quantile(boot,[.025,.975]) if boot else (np.nan,np.nan)
   with warnings.catch_warnings():
    warnings.simplefilter('ignore');p=float(spearmanr(g[a],g[b]).pvalue) if not partial else np.nan
   corr.append(dict(J_definition=jc,scope=label,x=a,y=b,n=len(g),independent_clusters=len(clusters),rho=coef(g,a,b,partial),CI95_low=lo,CI95_high=hi,bootstrap_valid=len(boot),p_descriptive=p,interval_note='trajectory cluster bootstrap 2000; seed20261011' if boot else 'single trajectory cluster: CI not identifiable; do not resample autocorrelated epochs as independent'))
ct=pd.DataFrame(corr);ct.to_csv(D/'correlations.csv',index=False)
# Two figures, each containing separate panels for every J definition, no mixed y column.
for x,name in [('DTR_wide_geometric','dtr-vs-physical-error'),('validation_MAE','mae-vs-physical-error')]:
 n=len(jcols);fig,axes=plt.subplots((n+2)//3,3,figsize=(17,4.2*((n+2)//3)),squeeze=False);colors=dict(zip(sorted(df.basis.unique()),plt.cm.tab10.colors))
 for ax,jc in zip(axes.flat,jcols):
  y='error__'+jc;g=df.dropna(subset=[x,y])
  for (basis,stage),gg in g.groupby(['basis','stage']):ax.scatter(gg[x],gg[y],c=[colors[basis]],marker='o' if stage=='short' else '^',label=basis+' '+stage,s=18)
  for t,gg in g[g.trajectory.fillna('')!=''].groupby('trajectory'):
   gg=gg.sort_values('epoch');ax.plot(gg[x],gg[y],color=colors[gg.iloc[0].basis],alpha=.4,lw=.7)
  ax.set_xscale('log');ax.set_xlabel(x);ax.set_ylabel('|J13 ratio - 1|');ax.set_title(jc.replace('J13_',''),fontsize=7,wrap=True);ax.grid(alpha=.2)
 for ax in list(axes.flat)[n:]:ax.axis('off')
 axes.flat[0].legend(fontsize=6,ncol=2);fig.tight_layout();fig.savefig(D/(name+'.png'),dpi=150);plt.close(fig)
lines=['本轮只读已有数据，没有推理。CrI3 没有 overlap S，不能算交换比值，因此只做 NiBr2。',f'纳入 {len(df)} 个模型/checkpoint。DTR 只用 wide20 几何平均；排除清单见 excluded.csv。原 trajectory-report 没收录的已完成 short seed 周期点，直接从20结构方向 CSV 重算。', '先定的判读标准见 control/predeclared.md。不同 J 定义各占一列、各自相关。mechanism 是训练300结构、不截尾的纯方向 Huber，价带109–288、16 k点。robust 包含 train/validation × OLS/trimmed_Huber × cos_shell_only/cos_full/extended_1000，全部分开。Br/Ni gap 是共享一阶总误差 Huber 权重下的 onsite J13 误差贡献的绝对值（原始单位，推断为eV），不是本征能隙。','bootstrap 按模型或整条轨迹成组抽样2000次，seed=20261011。单条轨迹只有一个独立组，无法给出有效的组bootstrap区间，CI留空；不能把epoch当独立样本凑区间。其p值只作描述。控制stage：stage内各自排秩、去stage均值，再Pearson相关。']
for jc in [jcols[0],'J13_robust_validation_trimmed_Huber_cos_shell_only_J1+J3_model_over_DFT']:
 lines += ['\n'+jc, '|范围|指标|rho|95%区间|点/组|','|---|---|---:|---|---|']
 for q in corr:
  if q['J_definition']==jc and q['y'].startswith('error__'):
   ci=f"[{q['CI95_low']:.3f}, {q['CI95_high']:.3f}]" if np.isfinite(q['CI95_low']) else '单轨迹无法估计'
   lines.append(f"|{q['scope']}|{'DTR' if q['x'].startswith('DTR') else 'MAE'}|{q['rho']:.3f}|{ci}|{q['n']}/{q['independent_clusters']}|")
lines += ['这些结果只检验当前 J13 误差，不代表所有物理量。完整定义、来源及gap绝对值见 model-checkpoint-metrics.csv；其他J形式和DTR对MAE见 correlations.csv。','![DTR](dtr-vs-physical-error.png)','![MAE](mae-vs-physical-error.png)']
(D/'results.md').write_text('\n\n'.join(lines)+'\n');savehash(True);print(ct[ct.J_definition==jcols[0]].to_string(index=False),flush=True)
