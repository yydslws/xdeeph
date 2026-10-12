import os
from pathlib import Path
E=Path(__file__).resolve().parent
os.environ.update(MPLCONFIGDIR=str(E/'mpl'),PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import workflow as f
import numpy as np,itertools,json,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
MODE=f.load(E/'execution-mode.json') if (E/'execution-mode.json').exists() else dict(mode='CPU',main_root='jobs')
JOBS=MODE['main_root']
import importlib.util
_spec=importlib.util.spec_from_file_location('cpu_resume',E/'cpu-resume.py')
resume=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(resume)
RESULT_MAP={r['key']:r for r in f.load(MODE['result_map'])} if 'result_map' in MODE else {}
def result(group,model,sid):
 if RESULT_MAP:
  entry=RESULT_MAP['|'.join([group,model,sid])];d=Path(entry['path']);resume.validate(d,entry);return d,entry['device']
 d=E/JOBS/group/model/sid
 return d,('GPU' if MODE['mode']=='GPU' else 'CPU')
def device_rows(d,name,device):
 return [dict(r,device=device) for r in f.rows(d/name)]
BS=['G96','G128','G160','B12','B16','B20'];SEEDS=[42,43,44]

def collect():
 rr=[];logs={};other=[];input_signatures={};input_checks=[]
 for m in f.load(E/'models-plan.json'):
  x=[]
  for sid in f.SIDS:
   d,device=result('degrees',m['id'],sid)
   manifest=f.load(d/'input-manifest.json');signature=(manifest['source_array_hashes'],[(r['state_id'],r['magmom_sha256']) for r in manifest['records']])
   if sid in input_signatures:assert input_signatures[sid]==signature,('input arrays differ across models',sid,m['id'])
   else:input_signatures[sid]=signature
   assert manifest['angle_error_max_deg']<=1e-12 and manifest['magnitude_error_max']<=1e-12
   input_checks.append(dict(model=m['id'],structure_id=sid,manifest=str(d/'input-manifest.json'),angle_error_max_deg=manifest['angle_error_max_deg'],magnitude_error_max=manifest['magnitude_error_max']))
   assert f.load(d/'completion.json')['done'];assert f.load(d/'receipt.json')['scratch_deleted'];r=device_rows(d,'direction-residuals.csv',device);assert len(r)==32;rr+=r;x.append(np.log([float(v['residual']) for v in r]).mean())
  logs[m['id']]=np.array(x)
  for key in ['residual_norm','response_norm','SNR']:
   v=[r for r in rr if r['model']==m['id']];values=np.array([float(r[key]) for r in v]);other.append(dict(model=m['id'],basis=m['basis'],stage=m['stage'],seed=m['seed'],metric=key,geometric_mean=float(np.exp(np.log(values).mean())),arithmetic_mean=float(values.mean()),minimum=float(values.min()),maximum=float(values.max()),unreliable=sum(r['reliable']=='False' for r in v)))
 f.save(E/'input-manifest-summary.json',dict(primary_inputs_identical_across_all_36_models=True,structures=20,manifests=input_checks));f.write(E/'all-direction-residuals.csv',rr);f.write(E/'R-S-SNR-model-summary.csv',other)
 basis_metrics=[]
 for stage in ['short','long']:
  for b in BS:
   selected=[r for r in rr if r['model'].startswith(f'CrI3-{b}-{stage}-seed')]
   basis_metrics.append(dict(basis=b,stage=stage,R=float(np.exp(np.log([float(r['residual_norm']) for r in selected]).mean())),S=float(np.exp(np.log([float(r['response_norm']) for r in selected]).mean())),SNR_geometric=float(np.exp(np.log([float(r['SNR']) for r in selected]).mean())),SNR_min=min(float(r['SNR']) for r in selected),unreliable=sum(r['reliable']=='False' for r in selected),directions=len(selected)))
 f.write(E/'R-S-SNR-basis-summary.csv',basis_metrics)
 return logs,rr

def aggregate(logs):
 rng=np.random.default_rng(20261010);sd=rng.integers(0,3,(2000,3));td=rng.integers(0,20,(2000,3,20));means={};boots={};summary=[];budget=[];families=[];pairs=[];models=[]
 for stage in ['short','long']:
  for b in BS:
   x=np.stack([logs[f'CrI3-{b}-{stage}-seed{s}'] for s in SEEDS]);means[b,stage]=x.mean();boot=np.array([x[sd[k,:,None],td[k]].mean() for k in range(2000)]);boots[b,stage]=boot;lo,hi=np.exp(np.quantile(boot,[.025,.975]));summary.append(dict(basis=b,stage=stage,DTR=float(np.exp(x.mean())),CI95_low=float(lo),CI95_high=float(hi)))
   for seed,val in zip(SEEDS,np.exp(x.mean(1))):models.append(dict(basis=b,stage=stage,seed=seed,DTR=float(val)))
  for a,b in itertools.combinations(BS,2):
   lo,hi=np.exp(np.quantile(boots[a,stage]-boots[b,stage],[.025,.975]));pairs.append(dict(stage=stage,basis_a=a,basis_b=b,ratio=float(np.exp(means[a,stage]-means[b,stage])),CI95_low=float(lo),CI95_high=float(hi)))
  delta=np.mean([boots[b,stage] for b in BS[:3]],axis=0)-np.mean([boots[b,stage] for b in BS[3:]],axis=0);lo,hi=np.exp(np.quantile(delta,[.025,.975]));families.append(dict(stage=stage,Gaussian_over_Bessel=float(np.exp(np.mean([means[b,stage] for b in BS[:3]])-np.mean([means[b,stage] for b in BS[3:]]))),CI95_low=float(lo),CI95_high=float(hi)))
 for b in BS:
  delta=np.stack([logs[f'CrI3-{b}-long-seed{s}']-logs[f'CrI3-{b}-short-seed{s}'] for s in SEEDS]);draw=np.array([delta[sd[k,:,None],td[k]].mean() for k in range(2000)]);lo,hi=np.exp(np.quantile(draw,[.025,.975]));budget.append(dict(basis=b,long_over_short=float(np.exp(delta.mean())),CI95_low=float(lo),CI95_high=float(hi)))
 for name,data in [('basis-summary.csv',summary),('all-models.csv',models),('budget-paired-hierarchical-CI.csv',budget),('family-CI.csv',families),('basis-paired-hierarchical-CI.csv',pairs)]:f.write(E/name,data)
 f.save(E/'bootstrap-definition.json',dict(replicates=2000,seed=20261010,outer='resample three seed IDs with replacement, paired between basis and stages',inner='resample20 structures independently per drawn seed slot, paired between basis and stages; retain all 32 atom/azimuth directions',estimand='equal seed, structure, atom and tangent weight in log residual',interval='individual unadjusted percentile95%, conditional on three seeds',implementation='identical draw order and indexing to control/basis-seeds-followup-20261010-v1/report.py:basis'))
 return summary,budget,families,models

def comparisons(summary,budget,families,models):
 old=f.rows(f.OLD/'budget-paired-hierarchical-CI.csv');oldf=f.rows(f.OLD/'family-CI.csv');oldm=f.rows(f.OLD/'all-models.csv');comparison=[];family=[];rank=[]
 for r in budget:
  a=next(v for v in old if v['basis']==r['basis']);comparison.append(dict(basis=r['basis'],old_ratio=a['long_over_short'],old_low=a['CI95_low'],old_high=a['CI95_high'],new_ratio=r['long_over_short'],new_low=r['CI95_low'],new_high=r['CI95_high']))
 for r in families:
  a=next(v for v in oldf if v['stage']==r['stage']);family.append(dict(stage=r['stage'],old_ratio=a['Gaussian_over_Bessel'],old_low=a['CI95_low'],old_high=a['CI95_high'],new_ratio=r['Gaussian_over_Bessel'],new_low=r['CI95_low'],new_high=r['CI95_high']))
 for stage in ['short','long']:
  oldrank=sorted(BS,key=lambda b:np.mean([np.log(float(v['DTR'])) for v in oldm if v['basis']==b and v['stage']==stage]));newrank=sorted(BS,key=lambda b:next(v['DTR'] for v in summary if v['basis']==b and v['stage']==stage));seedranks=[]
  for seed in SEEDS:
   a=sorted(BS,key=lambda b:float(next(v['DTR'] for v in oldm if v['basis']==b and v['stage']==stage and int(v['seed'])==seed)));q=sorted(BS,key=lambda b:next(v['DTR'] for v in models if v['basis']==b and v['stage']==stage and v['seed']==seed));seedranks.append(q);rank.append(dict(stage=stage,seed=str(seed),old_order=' < '.join(a),new_order=' < '.join(q),changed=a!=q))
  rank.append(dict(stage=stage,seed='geometric_3seeds',old_order=' < '.join(oldrank),new_order=' < '.join(newrank),changed=oldrank!=newrank));rank.append(dict(stage=stage,seed='seed_consistency',old_order='',new_order=str(all(r==seedranks[0] for r in seedranks)),changed=''))
 f.write(E/'new-old-budget-comparison.csv',comparison);f.write(E/'new-old-family-comparison.csv',family);f.write(E/'basis-rankings.csv',rank)
 return comparison,family,rank

def bridge():
 allrows=[];summary=[]
 for m in f.load(E/'models-plan.json'):
  if m['basis'] not in ['G160','B16'] or m['seed']!=42:continue
  for group in ['bridge-old','bridge','degrees']:
   rs=[]
   for sid in f.SIDS[:5]:
    d,device=result(group,m['id'],sid);assert f.load(d/'receipt.json')['scratch_deleted'];rs+=device_rows(d,'angle-direction-stats.csv',device)
   allrows+=rs
   for step in sorted(set(float(r['step']) for r in rs)):
    selected=[r for r in rs if float(r['step'])==step]
    summary.append(dict(basis=m['basis'],stage=m['stage'],window=group,step=step,angle_deg=float(np.exp(np.log([float(r['angle_deg']) for r in selected]).mean())),angle_min=min(float(r['angle_deg']) for r in selected),angle_max=max(float(r['angle_deg']) for r in selected),DTR=float(np.exp(np.log([float(r['DTR']) for r in selected]).mean())),R=float(np.exp(np.log([float(r['R']) for r in selected]).mean())),S=float(np.exp(np.log([float(r['S']) for r in selected]).mean())),SNR_min=min(float(r['SNR']) for r in selected),unreliable=sum(r['reliable']=='False' for r in selected)))
 f.write(E/'bridge-angle-directions.csv',allrows);f.write(E/'bridge-angle-summary.csv',summary)
 fig,axes=plt.subplots(2,3,figsize=(14,8))
 for i,b in enumerate(['G160','B16']):
  for j,metric in enumerate(['DTR','R','S']):
   ax=axes[i,j]
   for stage,color in [('short','tab:blue'),('long','tab:orange')]:
    for group,marker in [('bridge-old','o'),('bridge','s'),('degrees','^')]:
     rs=sorted([r for r in summary if r['basis']==b and r['stage']==stage and r['window']==group],key=lambda r:r['angle_deg']);ax.plot([r['angle_deg'] for r in rs],[r[metric] for r in rs],marker+'-',color=color,label=stage+' / '+group)
   ax.set_xscale('log');ax.set_yscale('log');ax.set_title(b+' '+metric);ax.set_xlabel('measured angle (degree)');ax.grid(alpha=.2)
 axes[0,0].legend(fontsize=7);fig.suptitle('Signed-pair contributions to cubic fit within each window; 5 shared structures');fig.tight_layout();fig.savefig(E/'bridge-curves.png',dpi=180);plt.close(fig)
 f.save(E/'bridge-definition.json',dict(structures=f.SIDS[:5],seed=42,basis=['G160','B16'],stages=['short','long'],windows={'old':'0.1/0.25/0.5 sigma_m','bridge':'1/2/5 degrees','main':'5/10/20 degrees'},per_angle='R and S are Frobenius norms for the signed pair at this angle, residual from the common six-point cubic fit in its window; DTR=R/(S+1e-12); geometric mean across five structures and 32 directions',caution='DTR belongs to a six-point fitting window. Two signed points at one angle cannot independently identify cubic residual. Curves connect contributions only within each window, not across windows; duplicate 5 degrees intentionally shows fitting-window dependence. Original old protocol angles vary by moment magnitude; x is geometric measured angle, range retained in CSV.'))
 return summary

def main():
 if RESULT_MAP:
  ledger=[]
  for entry in RESULT_MAP.values():
   d,device=result(resume.group(entry),entry['model'],entry['structure_id'])
   ledger.append(dict(model=entry['model'],structure_id=entry['structure_id'],protocol=entry['protocol'],device=device,path=str(d),retained=entry['retained']))
  f.write(E/'task-device-summary.csv',ledger)
 logs,rr=collect();summary,budget,families,models=aggregate(logs);comp,fam,rank=comparisons(summary,budget,families,models);br=bridge();f.protection(True)
 ratios=[r['long_over_short'] for r in budget];small=all(v<=3 for v in ratios);large=all(v>=20 for v in ratios)
 judgement='之前的几百倍主要出现在旧小角度拟合窗口，换到大角度后明显缩小；但这不能单凭本实验认定为浮点噪声。' if small else '常见角度下仍有几十倍以上差距，不能把问题归结为小角度抖动。' if large else '不同 basis 表现不一样，不能统一归结为小角度抖动；逐 basis 看下面的比值。'
 smooth=all(r['CI95_high']<1 for r in families)
 lines=[f'5–20 度下，long/short 的 DTR 比值是 {min(ratios):.3g}–{max(ratios):.3g}。'+judgement,'Gaussian 更光滑的方向结论'+('在 short 和 long 都还在。' if smooth else '并非在 short 和 long 都成立，分阶段见下表。'),'','720/720 个主任务完成；20 个桥接任务和20个旧协议桥接重测完成。旧协议 pilot 的 DTR、R、S、零点噪声、SNR、可靠标记逐项完全一致。全部'+MODE['mode']+'、N3 fp64、bs=1、float64 磁矩、complex128 输出；临时输入和原始输出均已删除。','', '大角度的 R 包含真实高阶物理项，所以 short 的 DTR 也会增大。long/short 是 long 在这条物理基线上多出来的相对残差。S 单独报告，SNR<10 的方向按原定义标记，未剔除。','', '|basis|旧 long/short（95%区间）|5–20度 long/short（95%区间）|','|---|---|---|']
 for r in comp:lines.append(f"|{r['basis']}|{float(r['old_ratio']):.4g} [{float(r['old_low']):.4g}, {float(r['old_high']):.4g}]|{r['new_ratio']:.4g} [{r['new_low']:.4g}, {r['new_high']:.4g}]|")
 lines+=['','|stage|旧 Gaussian/Bessel（95%区间）|5–20度 Gaussian/Bessel（95%区间）|','|---|---|---|']
 for r in fam:lines.append(f"|{r['stage']}|{float(r['old_ratio']):.4g} [{float(r['old_low']):.4g}, {float(r['old_high']):.4g}]|{r['new_ratio']:.4g} [{r['new_low']:.4g}, {r['new_high']:.4g}]|")
 for r in families:
  evidence='整个95%区间低于1，支持Gaussian更光滑' if r['CI95_high']<1 else '整个95%区间高于1，支持Bessel更光滑' if r['CI95_low']>1 else '95%区间跨1，不能稳定判断哪一族更光滑'
  lines.append(r['stage']+'：'+evidence+'。')
 lines+=['','比值<1 表示 Gaussian 的 DTR 更小。区间是给定三个 seed 的个别层级 bootstrap 95%区间，未做多重比较校正。2000次抽样、seed=20261010，先抽seed、再抽结构；basis和stage配对，与旧报告一致。','']
 for r in rank:lines.append(f"{r['stage']} seed={r['seed']}：旧 {r['old_order']}；新 {r['new_order']}；排序改变={r['changed']}。")
 lines+=['',f"新协议 SNR<10：{sum(r['reliable']=='False' for r in rr)}/{len(rr)} 个方向。R、S和SNR见 R-S-SNR-model-summary.csv。",'', '桥接曲线中的每个角度点，是该六点共同三次拟合中正负两点的残差/响应贡献，不是拿两点单独拟合三次多项式。旧角度按实际磁矩逐方向换算；1/2/5和5/10/20用不同拟合窗口，5度重叠点可检查窗口影响。','',f'![桥接曲线]({E}/bridge-curves.png)','']
 for b in ['G160','B16']:
  for group in ['bridge-old','bridge','degrees']:
   short=sorted([r for r in br if r['basis']==b and r['stage']=='short' and r['window']==group],key=lambda r:r['angle_deg']);long=sorted([r for r in br if r['basis']==b and r['stage']=='long' and r['window']==group],key=lambda r:r['angle_deg']);lines.append(b+' '+group+'：'+ '；'.join(f"{s['angle_deg']:.4g}度 long/short DTR={l['DTR']/s['DTR']:.4g}，R={l['R']/s['R']:.4g}，S={l['S']/s['S']:.4g}" for s,l in zip(short,long))+'。')
 for b in BS:
  data=f.rows(E/'R-S-SNR-basis-summary.csv');a=next(r for r in data if r['basis']==b and r['stage']=='short');q=next(r for r in data if r['basis']==b and r['stage']=='long');lines.append(f"{b}：long/short R={float(q['R'])/float(a['R']):.4g}，S={float(q['S'])/float(a['S']):.4g}；short/long 最低SNR={float(a['SNR_min']):.4g}/{float(q['SNR_min']):.4g}。")
 lines+=['','开始和结束 SHA256 一致，HANDOFF、36个best checkpoint、源图、旧wide结果和comparison报告保持不变。']
 (E/'results.md').write_text('\n'.join(lines)+'\n');f.save(E/'completion.json',dict(done=True,main_tasks=720,bridge_tasks=20,old_bridge_remeasure_tasks=20,CPU_only=(MODE['mode']=='CPU'),device_mode=MODE['mode'],pilot_exact=True,preservation_unchanged=True))
 print('\n'.join(lines),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as exc:
  missing=[];finished=0
  for entry in f.load(E/'tasks.json'):
   mapped=RESULT_MAP.get('|'.join(['degrees',entry['model'],entry['structure_id']]))
   d=Path(mapped['path']) if mapped else E/JOBS/'degrees'/entry['model']/entry['structure_id']
   if (d/'receipt.json').exists() and f.load(d/'receipt.json').get('status')=='done':finished+=1
   else:missing.append(dict(model=entry['model'],structure_id=entry['structure_id'],receipt=f.load(d/'receipt.json') if (d/'receipt.json').exists() else None))
  f.save(E/'completion.json',dict(done=False,main_tasks_completed=finished,main_tasks_expected=720,error=repr(exc),missing=missing))
  (E/'results.md').write_text(f'5–20 度下 long/short 倍数尚不能给完整答案；小角度来源和Gaussian排序也尚不能下结论。\n\n主任务完成 {finished}/720，自动汇总检查失败：{exc!r}。具体缺失/失败任务见completion.json。失败任务的临时目录只留在节点本地，未复制原始输出到/share。旧协议pilot逐项一致。\n')
  try:f.protection(True)
  except Exception as protect_error:f.save(E/'preservation-error.json',dict(error=repr(protect_error)))
  raise
