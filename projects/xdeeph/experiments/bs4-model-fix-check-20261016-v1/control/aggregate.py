"""CPU Slurm aggregation; never infer or change source files."""
import os,sys,csv,json,subprocess
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).parent));from workflow import E,C,D,load,save,verify,csvout
assert os.environ.get('SLURM_JOB_ID')
models={m['name']:m for m in D['models']};completions={name:load(E/name/'completion.json') for name in models};passed=all(x['status']=='complete' for x in completions.values());rows=[];summary=[];batches={};calibration={};checks={};natural=[]
old=list(csv.DictReader((E.parent/'deps-cuda12-stable-20261011-v1/bs4-retest.csv').open()))
for name in models:
 dest=E/name
 if (dest/'checks.json').exists():checks[name]=load(dest/'checks.json')
 if (dest/'calibration.json').exists():calibration[name]=load(dest/'calibration.json')
 if (dest/'batches.json').exists():batches[name]=load(dest/'batches.json')
 if not (dest/'per-structure.csv').exists():continue
 rr=list(csv.DictReader((dest/'per-structure.csv').open()));rows+=rr;byalg={}
 for alg in ['a','a2','b','c1','c2']:
  ar=[r for r in rr if r['algorithm']==alg]
  if len(ar)!=196:continue
  assert len(set(r['structure_id'] for r in ar))==196
  row=dict(model=name,algorithm=alg,precision='fp64',structures=len(ar))
  for typ in ['all','onsite','hopping']:
   values=np.array([float(r[typ+'_MAE_u_eV']) for r in ar]);n=np.array([int(r[typ+'_elements']) for r in ar]);row[typ+'_structure_mean_u_eV']=float(values.mean());row[typ+'_pooled_u_eV']=float(np.average(values,weights=n))
  row['relative_to_a_mean']=float(np.mean([float(r['relative_to_a']) for r in ar]));summary.append(row);byalg[alg]=row
 if len(byalg)==5:
  a=byalg['a']['all_structure_mean_u_eV'];a2=byalg['a2']['all_structure_mean_u_eV'];natural.append(dict(model=name,grouping_MAE_change_u_eV=abs(a2-a),grouping_relative_prediction_mean=byalg['a2']['relative_to_a_mean'],corrections={alg:dict(relative_MAE_change=abs(byalg[alg]['all_structure_mean_u_eV']/a-1),fixed_can_use_alone=abs(byalg[alg]['all_structure_mean_u_eV']/a-1)<.05,within_grouping_MAE_fluctuation=abs(byalg[alg]['all_structure_mean_u_eV']-a)<=abs(a2-a),within_grouping_prediction_fluctuation=byalg[alg]['relative_to_a_mean']<=byalg['a2']['relative_to_a_mean']) for alg in ['c1','c2']}))
for judgement in natural:
 rr=[r for r in rows if r['model']==judgement['model']];lookup={(r['algorithm'],r['structure_id']):r for r in rr};sids=[r['structure_id'] for r in rr if r['algorithm']=='a']
 paired={alg:float(np.mean([abs(float(lookup[alg,s]['all_MAE_u_eV'])-float(lookup['a',s]['all_MAE_u_eV'])) for s in sids])) for alg in ['a2','c1','c2']}
 judgement['mean_per_structure_absolute_MAE_change_u_eV']=paired
 for alg in ['c1','c2']:judgement['corrections'][alg]['within_grouping_per_structure_MAE_fluctuation']=paired[alg]<=paired['a2']
 judgement['closer_to_a_by_mean_MAE']=min(['c1','c2'],key=lambda a:judgement['corrections'][a]['relative_MAE_change'])
 judgement['closer_to_a_by_prediction_Frobenius']=min(['c1','c2'],key=lambda a:next(s['relative_to_a_mean'] for s in summary if s['model']==judgement['model'] and s['algorithm']==a))
verification=verify();assert verification['passed'];save(E/'checks.json',checks);save(E/'calibration.json',calibration);save(E/'batches.json',batches);csvout(E/'per-structure.csv',rows) if rows else None;csvout(E/'summary.csv',summary) if summary else None;save(E/'judgement.json',natural)
previous=(E/'report.md').read_text();rules=previous[previous.index('本实验仅'):]
canuse=passed and all(any(c['fixed_can_use_alone'] for c in r['corrections'].values()) for r in natural) and len(natural)==3
conclusion='结论：三个模型均有修正方法达到与训练分组误差相差 <5%，修正后可以单独用。' if canuse else '结论：'+('尚不能认定三个模型都已修好；请见逐模型判定。' if passed else '检查或执行未全部通过，停止；不能认定修正后可以单独用。')
text=conclusion+'\n\n'+rules+'\n\n主表（均为 test 的结构平均 MAE；单位 μeV）：\n\n| 模型 | 算法 | 精度 | 全部 | onsite | hopping |\n|---|---|---|---:|---:|---:|\n'
for r in summary:text+=f"| {r['model']} | {r['algorithm']} | fp64 | {r['all_structure_mean_u_eV']:.8g} | {r['onsite_structure_mean_u_eV']:.8g} | {r['hopping_structure_mean_u_eV']:.8g} |\n"
for r in old:
 if r['model'] in models:text+=f"| {r['model']} | 旧 bs={r['inference_bs']} 参考 | fp32 | {float(r['test_MAE_structure_mean'])*1e6:.8g} | — | — |\n"
text+='\n元素合并平均（μeV）：\n\n| 模型 | 算法 | 全部 | onsite | hopping |\n|---|---|---:|---:|---:|\n'
for r in summary:text+=f"| {r['model']} | {r['algorithm']} | {r['all_pooled_u_eV']:.8g} | {r['onsite_pooled_u_eV']:.8g} | {r['hopping_pooled_u_eV']:.8g} |\n"
text+='\n逐模型判定及自然波动：平均误差相差比例为 |MAE方法/MAEa−1|；逐结构 MAE 变化为每个结构 |MAE方法−MAEa| 的算术平均。后者与 a2 的同口径变化比较，避免正负变化相互抵消；同时比较预测 Frobenius 相对差的结构平均。\n\n| 模型 | 修正 | 平均 MAE 相差 | <5%，可单独用 | 逐结构误差变化不超过 a/a2 | 预测相对差不超过 a/a2 |\n|---|---|---:|---|---|---|\n'
yn=lambda value:'是' if value else '否'
for judgement in natural:
 for alg,result in judgement['corrections'].items():text+=f"| {judgement['model']} | {alg} | {100*result['relative_MAE_change']:.6g}% | {yn(result['fixed_can_use_alone'])} | {yn(result['within_grouping_per_structure_MAE_fluctuation'])} | {yn(result['within_grouping_prediction_fluctuation'])} |\n"
for judgement in natural:text+='\n'+judgement['model']+'：按平均 MAE 更接近 a 的是 '+judgement['closer_to_a_by_mean_MAE']+'；按预测 Frobenius 相对差更接近 a 的是 '+judgement['closer_to_a_by_prediction_Frobenius']+'。\n'
text+='\n检查结果：\n\n'
for name,c in checks.items():
 text+='- '+name+'：'+('全部通过' if c.get('passed') else '未通过')+'。TRLayerNorm：'+', '.join(v['path'] for v in c.get('inventory',[]))+'。\n'
 for row in c.get('structures',[]):text+='  '+row['structure_id']+'：恒等相对差 '+str(row.get('identity_relative_difference'))+'；复制等价相对差 '+str(row.get('duplicate_equivalence_relative_difference'))+'；T1 相对误差 '+str(row.get('T1_relative_error','不适用'))+'。\n'
text+='\n校准 16 组之间的波动：相对标准差用 16 组的总体标准差除以平均值，相对极差为(最大−最小)/平均。均值及全部观测均为零时，相对波动约定记为零。\n\n| 模型 | 层 | E/O | 量 | 平均 | 最小 | 最大 | 标准差/平均 | 极差/平均 |\n|---|---|---|---|---:|---:|---:|---:|---:|\n'
for name,cal in calibration.items():
 for path,sectors in cal['fluctuations'].items():
  for sec,metrics in sectors.items():
   for metric,v in metrics.items():text+=f"| {name} | {path} | {sec} | {metric} | {v['mean']:.8g} | {v['min']:.8g} | {v['max']:.8g} | {v['relative_std']:.6g} | {v['relative_range']:.6g} |\n"
text+='\n全部旧文件 SHA256 校验：'+('一致' if verification['passed'] else '不一致')+'，共 '+str(verification['files'])+' 个文件。资源和作业信息见 completion.json。\n';(E/'report.md').write_text(text)
save(E/'completion.json',dict(status='complete' if passed else 'stopped',pilot=load(E/'pilot/completion.json'),models=completions,aggregation_job_id=os.environ['SLURM_JOB_ID'],sha256=verification,share_additional_bytes=sum(p.stat().st_size for p in E.rglob('*') if p.is_file())))
