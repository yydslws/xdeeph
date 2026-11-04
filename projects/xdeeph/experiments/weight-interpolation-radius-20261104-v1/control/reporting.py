"""Radius decision from measured full validation curves, with explicit unavailable physics."""
import os,json,csv,hashlib
from pathlib import Path
import numpy as np

def write(E,handoff):
 C=E/'control';R=E.parents[1];load=lambda p:json.loads(Path(p).read_text());save=lambda p,v:Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
 ms=load(C/'models.json');pairs=load(C/'pairs.json');dist=load(C/'weight-distance.json');prior=load(C/'prior-712.json');gate=load(C/'endpoint-gate.json') if (C/'endpoint-gate.json').exists() else None
 refs=[x['id'] for x in load(R/'experiments/tangential-response-matrix-20261018-v1/control/selection.json')['NiBr2']['selected']]
 out={};responses=[]
 for m in ms:
  split=load(m['split']);data={}
  for j,sid in enumerate(split['train']+split['validate']):
   path=E/'metrics'/m['id']/'inference'/f'{j//50:03d}'/'structures'/f'{sid}.json'
   if path.exists():data[sid]=load(path)
  vals=[data[sid]['supervised_MAE'] for sid in split['validate'] if sid in data];energy=[data[sid]['energy_eV'] for sid in split['train'] if sid in data and 'energy_eV' in data[sid]]
  row=dict(model=m['id'],validation_structures=len(vals),training_energy_structures=len(energy),H_MAE_eV=float(np.mean(vals)) if len(vals)==100 else None,mean_training_band_energy_eV=float(np.mean(energy)) if len(energy)==300 else None,band_J13_DFT=None,frozen_J13_DFT=None,frozen_status='not_requested',frozen_structures=0)
  if len(energy)==300:
   from regression import regress
   M=R/'results/summaries/basis-seeds-followup-20261010-v1/mechanism'
   with np.load(M/'reference.npz') as z:ids=list(map(str,z['structures']));X=z['X'].copy()
   ev=np.load(M/'DFT-training-occupied-eigenvalues.npy',mmap_mode='r');dft=ev[:,:,108:288].sum(2).mean(1);yy=np.column_stack([dft,[data[s]['energy_eV'] for s in ids]]);j=-regress(X,yy,huber=True)[0][0,0,:]/27;row['band_J13_DFT']=float(j[1]/j[0])
  if m['alpha']==.5:
   values=[];inapplicable=0
   for sid in refs:
    root=E/'metrics'/m['id']/'response'/sid;f=root/'model/result.json';d=root/'DFT/result.json';bad=root/'inapplicable.json'
    status='pending_or_failed';reason=None
    if f.exists() and d.exists() and load(f).get('converged') and load(d).get('converged'):
     values.append((load(f),load(d)));status='converged'
    elif bad.exists():inapplicable+=1;status='frozen_J_protocol_inapplicable';reason=load(bad)['reason']
    responses.append(dict(model=m['id'],structure=sid,status=status,reason=reason))
   row['frozen_structures']=len(values);row['frozen_status']='converged' if len(values)==4 else 'frozen_J_protocol_inapplicable' if inapplicable and len(values)+inapplicable==4 else 'pending_or_failed'
   if len(values)==4:row['frozen_J13_DFT']=float(np.mean([a['J13_meV'] for a,b in values])/np.mean([b['J13_meV'] for a,b in values]))
  out[m['id']]=row
 save(C/'response-outcomes.json',responses)
 pointrows=[];summaries=[]
 for pair in pairs:
  ep=pair['epoch_A'];points=[dict(epoch_A=ep,epoch_B=1246,alpha=a,**out[mid]) for a,mid in zip(pair['alphas'],pair['models'])];pointrows+=points;st=dist[str(ep)]['overall'];mid=next(x for x in points if x['alpha']==.5)
  row=dict(epoch_A=ep,epoch_B=1246,relative_distance=st['relative_distance'],cosine_similarity=st['cosine_similarity'],peak_MAE_eV=None,peak_alpha=None,B=None,verdict='待完整评估',midpoint_J13_DFT=mid['frozen_J13_DFT'],midpoint_J_status=mid['frozen_status'],source='new 7-point evaluation')
  if gate and gate['passed'] and all(x['H_MAE_eV'] is not None for x in points):
   v=np.array([x['H_MAE_eV'] for x in points]);a=np.array(pair['alphas']);barrier=float(np.max(v-((1-a)*v[0]+a*v[-1]))/((v[0]+v[-1])/2));imax=int(np.argmax(v));row.update(peak_MAE_eV=float(v[imax]),peak_alpha=float(a[imax]),B=barrier,verdict='线性连通' if barrier<.1 else '存在明显能垒' if barrier>1 else '弱能垒')
  elif gate and not gate['passed']:row['verdict']='端点复现失败，停止'
  summaries.append(row)
 oldrows=list(csv.DictReader((Path(prior['source'])/'metrics.csv').open()));oldA=[x for x in oldrows if x['path']=='A'];peak=max(oldA,key=lambda x:float(x['H_MAE_eV']));mid=next(x for x in oldA if float(x['alpha'])==.5)
 summaries.append(dict(epoch_A=712,epoch_B=1246,relative_distance=prior['relative_distance'],cosine_similarity=prior['cosine_similarity'],peak_MAE_eV=float(peak['H_MAE_eV']),peak_alpha=float(peak['alpha']),B=prior['B'],verdict=prior['verdict'],midpoint_J13_DFT=float(mid['frozen_J13_DFT']),midpoint_J_status='reused_previous_converged',source='previous 11-point result, not recomputed'))
 nearest=next((x for x in summaries if x['epoch_A']==1157),None);allcurves=all(x['B'] is not None for x in summaries);rstar=None
 if gate and not gate['passed']:decision='端点复现失败，按规则停止，不作线性半径决策'
 elif nearest is None:decision='指定最近对1157缺失，无法按预声明作项目决策'
 elif nearest['B'] is None:decision='待1157↔1246完整评估，尚不能判定线性半径'
 elif nearest['B']>=.1:decision='不存在可用线性半径，放弃权重加减路线'
 elif allcurves:
  rstar=max(x['relative_distance'] for x in summaries if x['B']<.1);decision=f'采样线性半径r*={rstar:.9g}；后续任务向量相对范数须小于r*才可能支持权重加减'
 else:decision='最近对线性连通，等待其余指定对以确定r*'
 physics_done=all(x['status']!='pending_or_failed' for x in responses);fullmetrics=all(x['H_MAE_eV'] is not None and x['mean_training_band_energy_eV'] is not None for x in out.values())
 save(E/'verdicts.json',dict(decision=decision,r_star=rstar,MAE_curves_complete=allcurves,mae_energy_complete=fullmetrics,midpoint_physics_resolved=physics_done,pairs=summaries))
 for filename,rows in [('metrics.csv',pointrows),('pair-summary.csv',summaries)]:
  with (E/filename).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 text='决策：'+decision+'。\n\n'
 text+='仅NiBr2同一double-long训练输出；θ_A为较早epoch，θ_B=1246；α=0,0.2,0.4,0.5,0.6,0.8,1.0。相对距离分母为较早端点范数，与旧712点一致。全部新模型统一保留1246的优化器states，无前向归一化运行统计量。公共1246模型共用一次构建和评估。\n\n'
 availability=load(C/'checkpoint-availability.json');text+='checkpoint核实：'+ '；'.join(str(x['epoch'])+('存在' if x['available'] else '缺失，跳过') for x in availability)+'。\n\n'
 text+='原train.toml：`'+load(C/'endpoints.json')[0]['source_model']+'/train.toml`。推理bs1/by_structure、原完整dataloader、fp64与moment_clip规则均沿用原冻结协议；每chunk保留clipped-moments.json。100验证结构、厄米后处理有效监督复数矩阵元逐结构MAE均值；300训练结构带能量，4×4 k网格与第108:288占据带本征值和。没有训练、DFT或DTR。\n\n'
 text+='预声明SHA256：`'+load(C/'predeclared-sha256.json')['sha256']+'`。父实验协议SHA256：`'+load(C/'predeclared-sha256.json')['source_protocol_sha256']+'`。本实验无协议修订。端点树逐叶hash见control/endpoint-build-check.json，原始checkpoint前后hash见control/source-sha256-*-build.json。\n\n'
 if gate:text+='端点复现门槛：'+('全部通过，六个原始路径与构建端点100验证结构逐值完全一致。' if gate['passed'] else '未通过，停止全部中间点评估。')+'详见control/endpoint-gate.json；没有近似容差，日志Val-Loss仅作参考。\n\n'
 text+='B=maxα[MAE(α)−((1−α)MAE(0)+αMAE(1))]/((MAE(0)+MAE(1))/2)。B<0.10线性连通、B>1.00明显能垒、其余弱能垒。\n\n'
 text+='|epoch A↔1246|相对距离|余弦相似度|峰值MAE/μeV|峰值α|B|判定|α=0.5冻结J13/DFT|\n|---|---:|---:|---:|---:|---:|---|---|\n'
 def fmt(x):return '待测' if x is None else f'{x:.9g}'
 for r in summaries:
  j='冻结J协议不适用' if r['midpoint_J_status']=='frozen_J_protocol_inapplicable' else fmt(r['midpoint_J13_DFT'])
  text+='|'+'|'.join([str(r['epoch_A'])+('（引用）' if r['epoch_A']==712 else ''),fmt(r['relative_distance']),fmt(r['cosine_similarity']),fmt(r['peak_MAE_eV']*1e6 if r['peak_MAE_eV'] is not None else None),fmt(r['peak_alpha']),fmt(r['B']),r['verdict'],j])+'|\n'
 text+='\n712点引用父实验完整11点结果，不重算；新五对为7点网格，峰值与能垒只代表各自离散采样。r*不是连续权重空间的已证明安全球，任务向量范数小于r*只是可能支持权重加减的必要筛选条件，方向依赖仍未检验。\n\n'
 text+='冻结J沿用原四结构129、470、243、181，四结构模型J13均值除以DFT均值；仅每对中点评估，不能与带能量拟合的J13/DFT混同。无全局绝缘带隙时注明协议不适用，不填零，不切换积分方法；其它错误停止并报告。逐结构状态见control/response-outcomes.json。\n\n'
 text+='逐α指标：\n\n|epoch A|α|完整验证H MAE/μeV|平均训练带能量/eV|带能量J13/DFT|\n|---|---:|---:|---:|---:|\n'
 for row in pointrows:text+='|'+'|'.join([str(row['epoch_A']),fmt(row['alpha']),fmt(row['H_MAE_eV']*1e6 if row['H_MAE_eV'] is not None else None),fmt(row['mean_training_band_energy_eV']),fmt(row['band_J13_DFT'])])+'|\n'
 os.environ['MPLCONFIGDIR']=str(C/'mpl');import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 available=[r for r in summaries if r['B'] is not None];fig,ax=plt.subplots(figsize=(8,5));positive=[r['B'] for r in available if r['B']>0];floor=min([.01,*positive])/10
 for r in available:
  y=r['B'] if r['B']>0 else floor;ax.scatter(r['relative_distance'],y,marker='s' if r['epoch_A']==712 else 'v' if r['B']==0 else 'o',label=f"{r['epoch_A']} - 1246"+(' (prior, 11 samples)' if r['epoch_A']==712 else ''))
  ax.annotate(str(r['epoch_A'])+(' B=0' if r['B']==0 else ''),(r['relative_distance'],y),xytext=(5,5),textcoords='offset points')
 ax.axhline(.1,color='red',linestyle='--',label='B = 0.10');ax.set(xlabel='Relative parameter distance (earlier epoch denominator)',ylabel='MAE barrier B',yscale='log');ax.grid(alpha=.3);ax.legend(fontsize=8);fig.tight_layout();fig.savefig(E/'barrier-distance.png',dpi=180);plt.close(fig)
 text+='\n![能垒与相对距离](barrier-distance.png)\n\n图中B=0的点（若有）用底部倒三角标注真实零值；对数轴展示位置不替代数值。所有Slurm实际提交记录见control/submission-*.json。\n'
 (E/'report.md').write_text(text);handoff(decision)
 if allcurves and fullmetrics and physics_done:save(C/'status.json',dict(status='complete' if all(r['midpoint_J_status']!='frozen_J_protocol_inapplicable' for r in summaries) else 'finished_with_inapplicable_frozen_J',decision=decision,r_star=rstar))
 elif os.environ.get('SLURM_JOB_NAME')=='wir-final-report':save(C/'status.json',dict(status='stopped_incomplete_or_failed_evaluation',decision=decision,MAE_curves_complete=allcurves,mae_energy_complete=fullmetrics,midpoint_physics_resolved=physics_done,reason='All submitted evaluation jobs have ended; inspect job logs. No protocol changed.'))
 print('REPORT',decision,'MAE_COMPLETE',allcurves,'PHYSICS_RESOLVED',physics_done,flush=True)
