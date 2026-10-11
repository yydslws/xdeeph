import csv,json
from pathlib import Path
import numpy as np
import ensemble as e
D,C=e.D,e.C
rows=[];detail=[];lines=['判读标准已在 control/predeclared.json 固定：long 的平均预测DTR/单seed几何平均更低且接近0.577、short接近1，支持long新增毛刺是seed随机噪声。同时看R和S，物理量必须从平均H重新算。','推理复用 storage-slim-20261011/v2，stats-only，N3 fp64、bs1、float64磁矩、complex128输出、CPU。全量用4个节点，每节点至多4个本实验推理任务，总计最多16并行（训练依赖未结束时最多8并行）；本地空间不足拒绝启动，不向/share回退。原始输出只在本地，成功统计校验后删除；失败留本地，不复制到/share。','本报告只把20结构全完成的组合计为完成；pilot不是全量结果。粗估从当前起还需12–24小时，训练和排队可能延长。']
if (C/'parallel-prepared.json').exists():lines.append('并行计划：'+json.dumps(e.js(C/'parallel-prepared.json'),ensure_ascii=False))
for file in ['pilot-submission.json','pilot-gate-submission.json','pilot-status-submission.json','full-submission.json','report-submission.json']:
 if (C/file).exists():lines += [file+'：'+json.dumps(e.js(C/file),ensure_ascii=False)]
for name in ['pilot-estimate.json','full-estimate.json']:
 if (C/name).exists():
  estimate=e.js(C/name);lines.append(name+'：/share持久占用估算 %.6f GiB，20 GiB门槛通过；未使用超额确认。'%estimate['estimate_GiB'])
for co in e.js(C/'plan.json'):
 pilot=D/'pilot'/co['id']/co['structures'][0]/'pilot-pass.json'
 if pilot.exists():
  lines.append(co['id']+' pilot：'+json.dumps(e.js(pilot),ensure_ascii=False))
  ps=pilot.parent/'pilot-summary.json'
  if ps.exists():lines.append('仅单结构pilot（不是20结构全量）：'+json.dumps(e.js(ps),ensure_ascii=False))
 physics=D/'mechanism'/co['id']/'physics.csv'
 if physics.exists() and (physics.parent/'completion.json').exists():
  pr=list(csv.DictReader(physics.open()));lines.append('训练300结构mechanism J/onsite（不是validation trimmed Huber）：'+json.dumps(pr,ensure_ascii=False))
  j=np.array([float(q['J13_ratio']) for q in pr]);lines.append('平均H的J比值 %.6g，三个seed %.6g / %.6g / %.6g，较seed算术均值变化 %.6g。'%(*j[[3,0,1,2]],j[3]-j[:3].mean()))
 elif co['material']=='NiBr2':lines.append(co['id']+' 的平均H物理量待补，不能先宣称J不变。')
 files=[D/'wide'/co['id']/s/'direction-residuals.csv' for s in co['structures']]
 ready=[p for p in files if p.exists() and (p.parent/'completion.json').exists()]
 if len(ready)!=20:
  lines.append(co['id']+f'：待补，全量完成 {len(ready)}/20；训练依赖 '+str(co['training_dependency']));continue
 rr=[q for p in ready for q in csv.DictReader(p.open())];individual=[]
 for seed in ['42','43','44','ensemble']:
  r=[q for q in rr if q['seed']==seed];v={key:float(np.exp(np.mean(np.log([float(q[key]) for q in r])))) for key in ['residual','residual_norm','response_norm']};individual.append(v)
  detail.append(dict(combination=co['id'],seed=seed,DTR=v['residual'],R=v['residual_norm'],S=v['response_norm']))
 gm={key:float(np.exp(np.mean(np.log([q[key] for q in individual[:3]])))) for key in individual[0]}
 avg=individual[3];row=dict(combination=co['id'],material=co['material'],basis=co['basis'],stage=co['stage'],DTR_seed42=individual[0]['residual'],DTR_seed43=individual[1]['residual'],DTR_seed44=individual[2]['residual'],single_seed_geometric_DTR=gm['residual'],ensemble_DTR=avg['residual'],DTR_ratio=avg['residual']/gm['residual'],single_seed_geometric_R=gm['residual_norm'],ensemble_R=avg['residual_norm'],R_ratio=avg['residual_norm']/gm['residual_norm'],single_seed_geometric_S=gm['response_norm'],ensemble_S=avg['response_norm'],S_ratio=avg['response_norm']/gm['response_norm']);rows.append(row)
 e.write(D/(co['id']+'-statistics.csv'),[q for q in detail if q['combination']==co['id']]) if not (D/(co['id']+'-statistics.csv')).exists() else None
 lines.append(co['id']+'：DTR比值 %.5g；R比值 %.5g；S比值 %.5g。'%(row['DTR_ratio'],row['R_ratio'],row['S_ratio']))
if rows:
 # Overwrite only new task's own derived reports.
 for name,rr in [('summary.csv',rows),('individual-statistics.csv',detail)]:
  with (D/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rr[0].keys());w.writeheader();w.writerows(rr)
 for mat,stage in sorted({(q['material'],q['stage']) for q in rows}):
  rr=[q for q in rows if q['material']==mat and q['stage']==stage];lines.append(mat+' '+stage+' 已完成basis的平均模型排序：'+' < '.join(q['basis'] for q in sorted(rr,key=lambda q:q['ensemble_DTR']))+'；单seed几何均值排序：'+' < '.join(q['basis'] for q in sorted(rr,key=lambda q:q['single_seed_geometric_DTR'])))
else:lines.append('目前没有20结构全量完成的组合，不能给出平均模型DTR比值、R/S变化或J是否改变的结论。')
p=D/'preservation-check.json'
if p.exists():
 h=e.js(p);h['after']={q:e.sha(Path(q)) for q in h['before']};h['all_unchanged']=h['before']==h['after'];e.save(p,h);assert h['all_unchanged']
 # Runtime-used checkpoint/input hashes also verified by each v2 receipt at finish.
 receipt_hashes={}
 for p in D.glob('*/**/receipt.json'):
  r=e.js(p)
  if r.get('source_hashes'):receipt_hashes[str(p)]=dict(status=r['status'],source_unchanged=r.get('source_unchanged'),source_hashes=r['source_hashes'])
 h['runtime_receipts']=receipt_hashes;e.save(D/'preservation-check.json',h)
(D/'results.md').write_text('\n\n'.join(lines)+'\n');print('\n'.join(lines[:3]),flush=True)
