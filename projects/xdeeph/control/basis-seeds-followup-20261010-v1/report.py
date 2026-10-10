import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLCONFIGDIR='/share/lws/projects/xdeeph/control/basis-seeds-followup-20261010-v1/mpl')
from wide_followup import *
import re
from scipy.stats import spearmanr,rankdata
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def existing():
 dest=O/'existing-trajectory-inventory';dest.mkdir(exist_ok=False);records=[];hashes={str(R/'HANDOFF.md'):sha(R/'HANDOFF.md')}
 p=R/'results/summaries/basis-size-comparison/training-trajectories/checkpoint-summary.csv';hashes[str(p)]=sha(p)
 for r in csv.DictReader(p.open()):
  records.append(dict(trajectory=r['configuration'],epoch=int(r['epoch']),validation_mae=float(r['validation_mae']),DTR=float(r['DTR']),DTR_protocol='retained se-taylor-v1, 4 structures x2 directions, arithmetic mean',valence_exchange_ratio=None,status='CrI3 has no overlap S; band exchange unavailable' if r['configuration'].startswith('CrI3') else 'checkpoint exchange inference scheduled',joint_best=False))
 write(dest/'available-epochs.csv',records)
 best=[]
 for group in dict.fromkeys(r['trajectory'] for r in records):
  rr=[r for r in records if r['trajectory']==group];ranks=rankdata([r['validation_mae'] for r in rr])+rankdata([r['DTR'] for r in rr]);i=int(np.argmin(ranks));best.append(dict(trajectory=group,two_objective_provisional_epoch=rr[i]['epoch'],three_objective_best=None,reason=rr[i]['status']))
 write(dest/'provisional-checkpoints.csv',best)
 fig,axs=plt.subplots(2,3,figsize=(12,6))
 for ax,(group,rr) in zip(axs.ravel(),[(g,[r for r in records if r['trajectory']==g]) for g in dict.fromkeys(r['trajectory'] for r in records)]):
  rr=sorted(rr,key=lambda r:r['epoch']);ax.plot([r['epoch'] for r in rr],[r['validation_mae'] for r in rr],'-o',label='MAE');other=ax.twinx();other.plot([r['epoch'] for r in rr],[r['DTR'] for r in rr],'-s',color='tab:orange',label='DTR');ax.set_title(group);ax.set_xlabel('epoch');ax.set_ylabel('MAE');other.set_ylabel('retained DTR')
 fig.tight_layout();fig.savefig(dest/'available-trajectories.png',dpi=180);plt.close(fig)
 save(dest/'source-integrity.json',dict(hashes=hashes,unchanged=all(sha(p)==h for p,h in hashes.items())))
 (dest/'results.md').write_text('已有6条训练轨迹的 MAE/DTR 已逐 epoch 盘点。旧 DTR 为 se-taylor-v1，不与 wide DTR 混合。\n\nCrI3 没有 overlap S，当前数据无法计算价带交换比值，因此不能给出三指标综合最佳。NiBr2 G96/G128 的10个已有 checkpoint 已纳入新 CPU 交换/onsite 测量，完成后补充三指标排名。当前仅提供 MAE/DTR 等权平均排名的暂定点，未宣称三指标最优。\n')
 print(json.dumps(best,ensure_ascii=False,indent=2),flush=True)

def summary_rows(material):
 models=[m for m in model_plan() if m['material']==material];sids=read(O/'NiBr2/protocol.json')['structures'] if material=='NiBr2' else read(R/'results/summaries/se-taylor-wide-v1/protocol.json')['structures'];out=[];logs={}
 for m in models:
  scores=[]
  for sid in sids:
   job=O/material/'jobs'/m['id']/sid;assert read(job/'completion.json')['done'];rr=list(csv.DictReader((job/'direction-residuals.csv').open()));scores.append(np.log([float(r['residual']) for r in rr]).mean())
  logs[m['id']]=np.array(scores);runtime=read(O/material/'models'/m['id']/'provenance.json')
  out.append(dict(model=m['id'],basis=m['basis'],stage=m['stage'],seed=m['seed'],epoch=runtime['epoch'],trajectory=m['trajectory'],DTR=float(np.exp(np.mean(scores)))))
 return out,logs

def basis():
 dest=O/'CrI3/comparison';dest.mkdir(exist_ok=False);rr,logs=summary_rows('CrI3')
 old=list(csv.DictReader((R/'results/summaries/se-taylor-wide-v1/models.csv').open()));directions=list(csv.DictReader((R/'results/summaries/se-taylor-wide-v1/directions.csv').open()));sids=read(R/'results/summaries/se-taylor-wide-v1/protocol.json')['structures']
 for r in old:
  mid=r['model'];logs[mid]=np.array([np.log([float(v['residual']) for v in directions if v['model']==mid and v['structure_id']==sid]).mean() for sid in sids]);rr.append(dict(model=mid,basis=r['basis'],stage=r['stage'],seed=int(r['seed']),epoch=None,trajectory=None,DTR=float(np.exp(logs[mid].mean()))))
 assert len(rr)==36 and len(logs)==36
 formal=list(csv.DictReader((R/'results/summaries/basis-size-comparison/CrI3.csv').open()))
 retained={m['id']:m for m in read(R/'results/summaries/se-taylor-wide-v1/models-plan.json')}
 sources={m['id']:m for m in model_plan() if m['material']=='CrI3'}
 for row in rr:
  if row['seed']==42:
   source=next(v for v in formal if v['stage']==row['stage'] and ('G' if v['basis_type']=='gaussian' else 'B')+v['absolute_basis_num']==row['basis'])
   row['validation_mae']=float(source['validation_mae']);row['mae_source']=source['training_log_path']
  else:
   if row['model'] in sources:
    directory=Path(read(Path(sources[row['model']]['training_directory'])/'completion.json')['output'])
   else:directory=Path(retained[row['model']]['split']).parent
   log=directory/'deepx.log';history=[float(v) for v in re.findall(r'Epoch\s+\d+.*?Val-Loss\s+([0-9.eE+-]+)',log.read_text())];assert history
   # A continued attempt's source best may remain the best of the full trajectory.
   if row['model'] in sources:
    meta=read(Path(sources[row['model']]['training_directory'])/'preparation.json')
    if meta['mode']=='continued':history += [float(v) for v in re.findall(r'Epoch\s+\d+.*?Val-Loss\s+([0-9.eE+-]+)',(Path(meta['resume_output'])/'deepx.log').read_text())]
   row['validation_mae']=min(history);row['mae_source']=str(log)
 write(dest/'all-models.csv',rr)
 summaries=[];pairs=[];families=[];monotonic=[];rng=np.random.default_rng(20261010);seed_draw=rng.integers(0,3,(2000,3));structure_draw=rng.integers(0,20,(2000,3,20));bs=['G96','G128','G160','B12','B16','B20']
 for stage in ['short','long']:
  means={};boots={}
  for b in bs:
   x=np.stack([logs[f'CrI3-{b}-{stage}-seed{s}'] for s in [42,43,44]]);means[b]=x.mean()
   boot=np.array([x[seed_draw[k,:,None],structure_draw[k]].mean() for k in range(2000)]);boots[b]=boot;v=np.exp(x.mean(1));lo,hi=np.exp(np.quantile(boot,[.025,.975]));summaries.append(dict(stage=stage,basis=b,geometric_mean=float(np.exp(x.mean())),seed_min=float(v.min()),seed_max=float(v.max()),CI95_low=float(lo),CI95_high=float(hi)))
   structure_boot=np.array([x[np.arange(3)[:,None],structure_draw[k]].mean() for k in range(2000)])
   sl,sh=np.exp(np.quantile(structure_boot,[.025,.975]));el,eh=np.exp(np.quantile(x.mean(1)[seed_draw].mean(1),[.025,.975]))
   summaries[-1].update(structure_only_CI95_low=float(sl),structure_only_CI95_high=float(sh),seed_only_CI95_low=float(el),seed_only_CI95_high=float(eh))
  for a,b in itertools.combinations(bs,2):
   lo,hi=np.exp(np.quantile(boots[a]-boots[b],[.025,.975]));pairs.append(dict(stage=stage,basis_a=a,basis_b=b,ratio=float(np.exp(means[a]-means[b])),CI95_low=float(lo),CI95_high=float(hi)))
  delta=np.mean([boots[b] for b in bs[:3]],axis=0)-np.mean([boots[b] for b in bs[3:]],axis=0);lo,hi=np.exp(np.quantile(delta,[.025,.975]));families.append(dict(stage=stage,Gaussian_over_Bessel=float(np.exp(np.mean([means[b] for b in bs[:3]])-np.mean([means[b] for b in bs[3:]]))),CI95_low=float(lo),CI95_high=float(hi)))
  for seed in [42,43,44]:
   v=[float(np.exp(logs[f'CrI3-{b}-{stage}-seed{seed}'].mean())) for b in bs[3:]];monotonic.append(dict(stage=stage,seed=seed,B12=v[0],B16=v[1],B20=v[2],DTR_B12_lt_B16_lt_B20=bool(v[0]<v[1]<v[2]),DTR_B12_gt_B16_gt_B20=bool(v[0]>v[1]>v[2])))
 mae_summary=[];seed_pareto=[];budget=[]
 for stage in ['short','long']:
  for b in bs:
   x=np.array([next(v['validation_mae'] for v in rr if v['basis']==b and v['stage']==stage and v['seed']==seed) for seed in [42,43,44]])
   lo,hi=np.quantile(x[seed_draw].mean(1),[.025,.975]);mae_summary.append(dict(stage=stage,basis=b,mean=float(x.mean()),seed_min=float(x.min()),seed_max=float(x.max()),seed_SD=float(x.std(ddof=1)),CI95_low=float(lo),CI95_high=float(hi)))
  for seed in [42,43,44]:
   group=[v for v in rr if v['stage']==stage and v['seed']==seed]
   for row in group:seed_pareto.append(dict(stage=stage,seed=seed,basis=row['basis'],Pareto=not any(v['validation_mae']<=row['validation_mae'] and v['DTR']<=row['DTR'] and (v['validation_mae']<row['validation_mae'] or v['DTR']<row['DTR']) for v in group)))
 for b in bs:
  delta=np.stack([logs[f'CrI3-{b}-long-seed{s}']-logs[f'CrI3-{b}-short-seed{s}'] for s in [42,43,44]])
  draws=np.array([delta[seed_draw[k,:,None],structure_draw[k]].mean() for k in range(2000)])
  lo,hi=np.exp(np.quantile(draws,[.025,.975]));budget.append(dict(basis=b,long_over_short=float(np.exp(delta.mean())),CI95_low=float(lo),CI95_high=float(hi)))
 write(dest/'validation-mae-seed-summary.csv',mae_summary);write(dest/'pareto-by-seed.csv',seed_pareto);write(dest/'budget-paired-hierarchical-CI.csv',budget)
 write(dest/'basis-summary.csv',summaries);write(dest/'basis-paired-hierarchical-CI.csv',pairs);write(dest/'family-CI.csv',families);write(dest/'bessel-monotonic-by-seed.csv',monotonic)
 save(dest/'bootstrap-definition.json',dict(replicates=2000,seed=20261010,outer='resample three seed IDs with replacement, paired between basis',inner='resample20 structures independently per drawn seed slot, paired between basis; retain all atoms/azimuths',estimand='equal seed, structure, atom and tangent weight in log residual',interval='individual unadjusted percentile95%, conditional on three seeds'))
 lines=['本报告为20个共同结构的 wide DTR（几何平均），与HANDOFF中4结构×2方向的旧协议算术平均分别报告。三个seed的层级区间仍不能建立普适性或强统计显著性。MAE区间仅反映seed波动，未包含validation结构采样不确定性。', 'MAE逐seed范围及标准差见validation-mae-seed-summary.csv；各seed的MAE/wide-DTR Pareto见pareto-by-seed.csv；long/short配对DTR比值见budget-paired-hierarchical-CI.csv。', 'Gaussian/Bessel比值<1代表Gaussian DTR更小、更光滑；>1代表Bessel更光滑。']
 for f in families:lines.append(f"{f['stage']}: Gaussian/Bessel={f['Gaussian_over_Bessel']:.5g}, 95% CI [{f['CI95_low']:.5g}, {f['CI95_high']:.5g}].")
 for stage in ['short','long']:lines.append(f"{stage}: DTR B12<B16<B20 在三个seed均成立: {all(r['DTR_B12_lt_B16_lt_B20'] for r in monotonic if r['stage']==stage)}。这表示随basis数增加DTR上升；更光滑对应DTR更小。")
 fig,axes=plt.subplots(1,2,figsize=(12,4.5))
 for ax,stage in zip(axes,['short','long']):
  group=[r for r in summaries if r['stage']==stage]
  for i,b in enumerate(bs):
   q=next(v for v in group if v['basis']==b);color='tab:blue' if b.startswith('G') else 'tab:orange'
   values=[v['DTR'] for v in rr if v['basis']==b and v['stage']==stage]
   ax.scatter([i-.12,i,i+.12],values,color=color,s=20)
   ax.errorbar(i,q['geometric_mean'],yerr=[[q['geometric_mean']-q['CI95_low']],[q['CI95_high']-q['geometric_mean']]],fmt='k_',capsize=4)
  ax.set_xticks(range(6),bs);ax.set_yscale('log');ax.set_title('CrI3 '+stage);ax.set_ylabel('geometric DTR (lower=smoother)');ax.grid(axis='y',alpha=.2)
 fig.suptitle('Three seeds per basis; black: mean and hierarchical 95% CI');fig.tight_layout();fig.savefig(dest/'basis-seed-comparison.png',dpi=180);plt.close(fig)
 lines+=['逐basis几何平均、seed范围与区间见basis-summary.csv；逐seed点和配对层级区间见all-models.csv、basis-paired-hierarchical-CI.csv。区间为给定三个seed及当前basis面板的个别区间，未做多重比较校正。',f'![basis seed comparison]({dest}/basis-seed-comparison.png)']
 (dest/'results.md').write_text('\n\n'.join(lines)+'\n');print('\n'.join(lines),flush=True)

def trajectories(dest_name='trajectory-report'):
 dest=O/'NiBr2'/dest_name;dest.mkdir(exist_ok=False);wide,_=summary_rows('NiBr2');write(dest/'all-wide-models.csv',wide);mech=[]
 for m in read(O/'mechanism/models.json'):mech.append(read(O/'mechanism/models'/m['id']/'completion.json'))
 points=[]
 for r in mech:
  d=next((v for v in wide if v['model']==r['model']),None)
  if d is None:
   basis=r['model'].split('-')[2];p=R/'results/summaries/basis-size-comparison/training-trajectories'/('NiBr2-gaussian-'+basis[1:])/'checkpoint-summary.csv';old=next(v for v in csv.DictReader(p.open()) if int(v['epoch'])==r['epoch']);DTR=float(old['DTR']);protocol='retained se-taylor-v1'
  else:DTR=d['DTR'];protocol='se-taylor-wide-v1'
  points.append({k:r[k] for k in ['model','trajectory','epoch','validation_mae','valence_exchange_ratio','Br_onsite_gap','Ni_onsite_gap','Ni_semicore_onsite_gap','Ni_valence_onsite_gap']}|dict(DTR=DTR,DTR_protocol=protocol))
 keys=['DTR','validation_mae','valence_exchange_ratio','Br_onsite_gap','Ni_onsite_gap'];corr=[];best=[]
 for trajectory in dict.fromkeys(r['trajectory'] for r in points):
  rr=sorted([r for r in points if r['trajectory']==trajectory],key=lambda r:r['epoch']);assert len({r['epoch'] for r in rr})==len(rr)
  for a,b in itertools.combinations(keys,2):
   s=spearmanr([r[a] for r in rr],[r[b] for r in rr]);corr.append(dict(trajectory=trajectory,a=a,b=b,n=len(rr),rho=float(s.statistic) if np.isfinite(s.statistic) else None,p_value=float(s.pvalue) if np.isfinite(s.pvalue) else None))
  ranks=np.column_stack([rankdata([r['validation_mae'] for r in rr]),rankdata([r['DTR'] for r in rr]),rankdata([abs(r['valence_exchange_ratio']-1) for r in rr])]).mean(1)
  for r,v in zip(rr,ranks):r['three_objective_mean_rank']=float(v);r['joint_best']=bool(v==ranks.min());r['Pareto']=not any(all(t[k]<=r[k] for k in ['validation_mae','DTR']) and abs(t['valence_exchange_ratio']-1)<=abs(r['valence_exchange_ratio']-1) and (any(t[k]<r[k] for k in ['validation_mae','DTR']) or abs(t['valence_exchange_ratio']-1)<abs(r['valence_exchange_ratio']-1)) for t in rr)
  for r in rr:
   if r['joint_best']:best.append(r.copy())
  fig,axes=plt.subplots(5,1,figsize=(9,11),sharex=True)
  for ax,k in zip(axes,keys):
   ax.plot([r['epoch'] for r in rr],[r[k] for r in rr],'-o');ax.set_ylabel(k);ax.grid(alpha=.2)
   if k=='valence_exchange_ratio':ax.axhline(1,color='gray',ls='--')
   for r in rr:
    if r['joint_best']:ax.axvline(r['epoch'],color='green',ls=':')
  axes[0].set_title(trajectory+'; green: equal-rank three-objective choice');axes[-1].set_xlabel('epoch');fig.tight_layout();fig.savefig(dest/(trajectory+'.png'),dpi=180);plt.close(fig)
 write(dest/'checkpoint-metrics.csv',points);write(dest/'spearman-by-trajectory.csv',corr);write(dest/'best-checkpoints.csv',best)
 save(dest/'selection-definition.json',dict(objectives=['validation MAE lower','DTR lower','absolute valence J_model/J_DFT -1 lower'],composite='equal average within-trajectory ranks; ties retained; Pareto flags also supplied',correlations='per seed raw signed metrics, all ten pairs; overlapping late best/latest checkpoints retained; descriptive epochs autocorrelated, p-values not independent-replicate evidence'))
 assert all(sha(p)==h for p,h in read(O/'protected-sources.json').items())
 save(dest/'completion.json',dict(done=True,NiBr2_wide_models=len(wide),checkpoint_mechanism_points=len(points),old_results_and_HANDOFF_unchanged=True))
 lines=[f'NiBr2 wide模型/seed/checkpoint共{len(wide)}个；交换/onsite测量共{len(points)}个checkpoint。全部新推理为N3 fp64、bs1、float64磁矩，旧结果与HANDOFF保持不变。','综合选择为MAE、DTR、|价带交换比值−1|等权平均组内排名；并列及Pareto点保留。Br/Ni onsite gap为共享一阶Huber权重下的J13误差贡献，原始单位（推断为eV）。Spearman按每条轨迹分别计算，epoch之间相关，p值仅作描述。']
 for group in dict.fromkeys(r['trajectory'] for r in points):
  chosen=[r for r in best if r['trajectory']==group];epochs=', '.join(str(r['epoch']) for r in chosen)
  lines+=['### '+group,'三指标综合最好epoch：'+epochs,'![epoch metrics]('+str(dest)+'/'+group+'.png)','| epoch | MAE | DTR | valence ratio | Br onsite gap | Ni onsite gap | best |','|---:|---:|---:|---:|---:|---:|---|']
  for r in sorted([r for r in points if r['trajectory']==group],key=lambda r:r['epoch']):lines.append('| '+str(r['epoch'])+' | '+' | '.join(f'{r[k]:.6g}' for k in ['validation_mae','DTR','valence_exchange_ratio','Br_onsite_gap','Ni_onsite_gap'])+' | '+('yes' if r['joint_best'] else '')+' |')
  lines+=['','| metric A | metric B | Spearman rho | n |','|---|---|---:|---:|']
  for q in corr:
   if q['trajectory']==group:lines.append('| '+q['a']+' | '+q['b']+' | '+(f'{q["rho"]:.5g}' if q['rho'] is not None else 'undefined')+' | '+str(q['n'])+' |')
  lines+=['']
 lines+=['已有CrI3轨迹没有overlap S，无法提供价带交换比值及三指标最优。其他已有seed轨迹的未测checkpoint保持缺失标记，见existing-trajectory-inventory目录。']
 rendered=''
 for i,line in enumerate(lines):
  separator='\n' if i and line.startswith('|') and lines[i-1].startswith('|') else '\n\n'
  rendered+=(separator if i else '')+line
 (dest/'results.md').write_text(rendered+'\n')
 print('REPORT READY',dest,flush=True)

if __name__=='__main__':{'existing':existing,'basis':basis,'trajectories':trajectories}[sys.argv[1]]()
