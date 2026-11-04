"""Report measured interpolation curves; never fill missing results."""
import json,csv
from pathlib import Path
import numpy as np

def write(E,handoff):
 C=E/'control';R=E.parents[1];load=lambda p:json.loads(p.read_text());save=lambda p,v:p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
 outcomes=load(C/'response-outcomes.json') if (C/'response-outcomes.json').exists() else []
 ms=load(C/'models.json');gate=load(C/'endpoint-gate.json') if (C/'endpoint-gate.json').exists() else None;endpoints=load(C/'endpoints.json');rows=[]
 T=R/'experiments/tangential-response-matrix-20261018-v1';refs=[s['id'] for s in load(T/'control/selection.json')['NiBr2']['selected']]
 for m in ms:
  split=load(Path(m['split']));allids=split['train']+split['validate'];data={}
  for j,s in enumerate(allids):
   p=E/'metrics'/m['id']/'inference'/f'{j//50:03d}'/'structures'/f'{s}.json'
   if p.exists():data[s]=load(p)
  val=[data[s]['supervised_MAE'] for s in split['validate'] if s in data];energies=[data[s]['energy_eV'] for s in split['train'] if s in data and 'energy_eV' in data[s]]
  row=dict(path=m['path'],alpha=m['alpha'],model=m['id'],validation_structures=len(val),training_energy_structures=len(energies),H_MAE_eV=float(np.mean(val)) if len(val)==len(split['validate']) else None,mean_training_band_energy_eV=float(np.mean(energies)) if len(energies)==len(split['train']) else None,band_J13_DFT=None,frozen_structures=0,frozen_J13_DFT=None,frozen_J1_DFT=None,frozen_J2_DFT=None,frozen_J3_DFT=None)
  if len(energies)==len(split['train']):
   from regression import regress
   M=R/'results/summaries/basis-seeds-followup-20261010-v1/mechanism'
   with np.load(M/'reference.npz') as z:ids=list(map(str,z['structures']));X=z['X'].copy()
   ev=np.load(M/'DFT-training-occupied-eigenvalues.npy',mmap_mode='r');dft=ev[:,:,108:288].sum(2).mean(1);yy=np.column_stack([dft,[data[s]['energy_eV'] for s in ids]]);j=-regress(X,yy,huber=True)[0][0,0,:]/27;row['band_J13_DFT']=float(j[1]/j[0])
  results=[]
  for sid in refs:
   p=E/'metrics'/m['id']/'response'/sid;f=p/'model/result.json';d=p/'DFT/result.json'
   if f.exists() and d.exists():
    a,b=load(f),load(d)
    if a.get('converged') and b.get('converged'):results.append((a,b))
  row['frozen_structures']=len(results)
  outcomes_m=[x for x in outcomes if x['model']==m['id']]
  row['frozen_status']='converged' if len(results)==4 else 'inapplicable_no_global_insulating_gap' if len(outcomes_m)==4 and all(x['status']=='inapplicable_no_global_insulating_gap' for x in outcomes_m) else 'incomplete'
  if len(results)==4:
   for key in ['J13_meV']:
    row['frozen_J13_DFT']=float(np.mean([a[key] for a,b in results])/np.mean([b[key] for a,b in results]))
   for i in range(3):row[f'frozen_J{i+1}_DFT']=float(np.mean([a['J_meV'][i] for a,b in results])/np.mean([b['J_meV'][i] for a,b in results]))
  rows.append(row)
 with (E/'metrics.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 verdicts={}
 for path in ['A','B']:
  rs=[r for r in rows if r['path']==path]
  if gate and gate['passed'] and all(r['H_MAE_eV'] is not None for r in rs):
   v=np.array([r['H_MAE_eV'] for r in rs]);alpha=np.array([r['alpha'] for r in rs]);barrier=float(np.max(v-((1-alpha)*v[0]+alpha*v[-1]))/((v[0]+v[-1])/2));verdicts[path]=dict(B=barrier,verdict='线性连通' if barrier<.1 else '存在明显能垒' if barrier>1 else '弱能垒')
  else:verdicts[path]=dict(B=None,verdict='端点复现未通过，停止' if gate and not gate['passed'] else '待完整验证集评估' if gate else '待端点复现')
 complete=all(r['H_MAE_eV'] is not None and r['mean_training_band_energy_eV'] is not None and r['frozen_structures']==4 for r in rows) and gate and gate['passed'];save(E/'verdicts.json',dict(paths=verdicts,complete=bool(complete)))
 text='结论：'+'；'.join(f'路径 {k}：{v["verdict"]}'+(f'（B={v["B"]:.6g}）' if v['B'] is not None else '') for k,v in verdicts.items())+'。\n\n'
 text+='仅NiBr2，α=0,0.1,…,1.0；不训练、不微调、不运行DFT或DTR。协议修正2已按用户授权放行checkpoint保存设置差异；日志/输出路径及seed差异列入白名单，其它训练配置相同，split内容完全相同。配置核验见control/config-whitelist-check.json。\n\n'
 text+='路径A为同一double-long轨迹latest周期点epoch712→1246；路径B为seed42 best epoch661→seed43 best epoch658，均存在，且best与全程日志最小Val-Loss对应。\n\n'
 text+='两路径均为原训练bs1/by_structure；推理复制原完整data.dataloader配置，未修改归一化。来源：\n\n'
 for m in endpoints:text+=f'- {m["id"]}：`{m["source_model"]}/train.toml`。\n'
 text+='\n所有插值点使用各自端点A的states（924叶优化器动量/计数，无前向归一化运行统计量）。params树729叶，路径、shape、dtype严格一致；StandardCheckpointer保存恢复逐叶字节哈希核实。原checkpoint文件构建前后SHA256不变，见control/source-sha256-*-build.json；α=0/1与原params完全一致证据见control/endpoint-build-check.json。\n\n'
 revision=load(C/'predeclared-sha256.json').get('revision',2)
 text+='预声明SHA256：`'+load(C/'predeclared-sha256.json')['sha256']+'`。主H MAE采用SWA厄米后处理有效监督复数元素口径，先逐结构再平均。\n\n'
 if revision>=3:
  text+='协议修正3发生在任何中间点评估之前：以同一评估脚本直接读取四个原始checkpoint得到的逐结构结果作为端点参照，容差为逐值完全一致；400结构的正式H MAE、physical MAE及原始前向观察值均精确相等；400个预测HDF5文件SHA256也全部一致（control/endpoint-original-hdf5-hash-check.json）。日志Val-Loss仅作参考，不再是放行条件。完整诊断见[endpoint-metric-diagnosis.md](control/endpoint-metric-diagnosis.md)，逐值证据见control/endpoint-original-exact-check.json。\n\n'
  diagnostic=load(C/'endpoint-metric-diagnosis.json')
  text+='训练原生验证函数不做厄米化，按每batch有效监督复数矩阵元平均，再对batch等权平均；原训练为fp32及原始磁矩，正式评估为fp64及训练范围截断磁矩，验证子集均为相同100结构。本次bs1且每结构有效元素数相同，batch平均与跨batch有效元素合并平均在这份数据上等价。以下原生重算是否达到日志相对差<0.01%逐端点报告，未通过部分仍标为未解释差异。\n\n'
  text+='|端点|日志Val-Loss/eV|原生fp32重算/eV|重算相对差|正式H MAE/eV|正式H MAE−日志/eV|日志差异解释状态|\n|---|---:|---:|---:|---:|---:|---|\n'
  for endpoint,r in zip(endpoints,diagnostic['log_reproduction']):
   base=next(m for m in ms if m['path']==endpoint['path'] and m['alpha']==endpoint['alpha']);formal=next(x['H_MAE_eV'] for x in rows if x['model']==base['id']);logged=r['recorded_Val_Loss']
   text+='|'+ '|'.join([base['id'],f'{logged:.12g}',str(r.get('native_trainer_loss','未完成')),str(r.get('relative_difference','未完成')),f'{formal:.12g}',f'{formal-logged:.12g}','原生协议复现<0.01%' if r['reproduced'] else '未解释差异'])+'|\n'
  text+='\n'
 else:text+='原始停止版按日志Val-Loss设置rtol=0.001、atol=1e-9 eV门槛；本表保留该诊断。\n\n'
 if gate and revision<3:
  text+='|端点|原日志Val-Loss/eV|复测原始前向MAE/eV|相对差|后处理H MAE/eV|通过|\n|---|---:|---:|---:|---:|---|\n'
  for r in gate['checks']:text+=f'|{r["model"]}|{r["recorded_native_MAE"]:.10g}|{r["native_MAE"]:.10g}|{r["relative_difference"]:.6g}|{r["postprocessed_H_MAE"]:.10g}|{r["passed"]}|\n'
  if not gate['passed']:text+='\n端点门槛未全部通过；未提交任何中间点或物理评估，以下端点结果仅为诊断，不计算能垒。这里的失败表示复测原始前向MAE未复现日志Val-Loss；尚未确认日志内部聚合细节与本次显式label/mask指标完全等价，也未定位fp32/fp64与规定磁矩截断的各自影响，不能据此归因于checkpoint构建错误。epoch1246的后处理H MAE与既有SWA记录逐位一致。磁矩截断记录已逐chunk保留，未绕过截断规则以追求日志数值一致。\n'
 text+='\n|路径|α|H MAE/μeV|平均训练带能量/eV|带能量J13/DFT|冻结J13/DFT|冻结J1/DFT|冻结J2/DFT|冻结J3/DFT|\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n'
 def fmt(x):return '待测' if x is None else f'{x:.9g}'
 for r in rows:text+='|'+'|'.join([r['path'],f'{r["alpha"]:.1f}',fmt(r['H_MAE_eV']*1e6 if r['H_MAE_eV'] is not None else None)]+[('不适用：无绝缘带隙' if k.startswith('frozen_') and r['frozen_status']=='inapplicable_no_global_insulating_gap' else fmt(r[k])) for k in ['mean_training_band_energy_eV','band_J13_DFT','frozen_J13_DFT','frozen_J1_DFT','frozen_J2_DFT','frozen_J3_DFT']])+'|\n'
 if outcomes:
  bad=[x for x in outcomes if x['status']=='inapplicable_no_global_insulating_gap']
  if bad:text+='\n冻结J结果审计：88项结构评估中52项收敛；路径B的α=0.1–0.9共36项均在求解器初始化时因无全局绝缘带隙而退出，gap范围'+f"{min(x['gap_eV'] for x in bad):.6g}至{max(x['gap_eV'] for x in bad):.6g} eV"+'。这些比值在本次绝缘体系积分协议下不适用，并非仍在排队或可填零；逐项结构、作业号、错误日志见control/response-outcomes.json。金属积分需要另立协议，本实验没有切换协议或重跑。此限制不影响完整MAE曲线的预声明能垒判定。\n'
 text+='\n带能量按SWA原流程，对300训练结构计算4×4 k网格的第108:288条带占据本征值和的k均值，再报告结构均值，并拟合原band_J13/DFT。冻结J为原四参考结构模型J均值除以DFT J均值，保留SWA冻结场收敛检查，J13=J1+J3；主物理曲线为冻结J13，J1/J2/J3及带能量J13单独列出，不参与能垒判定。未完成的结构不参与四结构比值。\n\n'
 dist=load(C/'weight-distance.json');text+='|路径/顶层模块|‖θ_A‖|‖θ_B‖|相对距离|余弦相似度|\n|---|---:|---:|---:|---:|\n'
 for path,v in dist.items():
  for label,st in [('整体',v['overall']),*v['top_level_modules'].items()]:text+=f'|{path}/{label}|{st["norm_A"]:.10g}|{st["norm_B"]:.10g}|{st["relative_distance"]:.10g}|{st["cosine_similarity"]:.10g}|\n'
 text+='\n两树只有一个顶层模块nn_main_net，故顶层分组与整体相同。距离和余弦本身不替代MAE能垒。\n\n'
 import os
 os.environ['MPLCONFIGDIR']=str(C/'mpl');import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 for file,keys,ylabel in [('mae-alpha.png',['H_MAE_eV'],'Validation H MAE (micro-eV)'),('j-dft-alpha.png',['frozen_J13_DFT','frozen_J1_DFT','frozen_J2_DFT','frozen_J3_DFT'],'Frozen J / DFT')]:
  fig,ax=plt.subplots(figsize=(8,5));anydata=False
  for path in ['A','B']:
   rs=[r for r in rows if r['path']==path]
   for key in keys:
    vals=[r[key]*1e6 if key=='H_MAE_eV' and r[key] is not None else r[key] for r in rs];valid=[i for i,v in enumerate(vals) if v is not None]
    if valid:
     # Missing samples create gaps; isolated endpoint observations are never connected across unmeasured alpha.
     ax.plot([r['alpha'] for r in rs],[np.nan if v is None else v for v in vals],marker='o',label=f'{path}: {key}');anydata=True
  if anydata:
   ax.set(xlabel='alpha',ylabel=ylabel)
   if file=='mae-alpha.png':ax.set_yscale('log')
   ax.grid(alpha=.3);ax.legend(fontsize=8);fig.tight_layout();fig.savefig(E/file,dpi=180);text+=f'![{ylabel}]({file})\n\n'
  plt.close(fig)
 text+='与SWA的关系：已有static-progress.json中epoch1246后处理MAE=28.06415436 μeV，last3平均=29.05141843 μeV、last5平均=44.30501977 μeV，完整冻结J结论尚未收口。'
 if verdicts['A']['B'] is not None:
  text+=('本次同轨迹两端线性连通，说明两点连线保持低误差；这不保证多checkpoint平均精度优于末点，SWA平均相对末点退化与线性连通并不矛盾。' if verdicts['A']['B']<.1 else '本次同轨迹连线出现能垒，与SWA平均可能损害误差的静态观察相容；两点连线和多个checkpoint的平均不是同一组权重，不能相互替代。')
 else:text+='本次尚无完整同轨迹曲线，不能判断与SWA的关系。'
 text+='\n\n所有Slurm提交记录保存为control/submission-*.json。初次检查导入失败记录30927及成功30929均保留；此前停止版报告和预声明已归档，当前以predeclared.md最新冻结修正为准。\n'
 (E/'report.md').write_text(text);handoff('；'.join(f'路径{k}{v["verdict"]}'+(f' B={v["B"]:.6g}' if v['B'] is not None else '') for k,v in verdicts.items()))
 if complete:save(C/'status.json',dict(status='complete',paths=verdicts))
 elif outcomes and all(r['H_MAE_eV'] is not None and r['mean_training_band_energy_eV'] is not None and r['frozen_status']!='incomplete' for r in rows):save(C/'status.json',dict(status='finished_with_inapplicable_frozen_J',paths=verdicts,mae_energy_complete=True,frozen_J_converged=sum(x['status']=='converged' for x in outcomes),frozen_J_inapplicable=sum(x['status']=='inapplicable_no_global_insulating_gap' for x in outcomes),all_requested_metrics_available=False,reason='36 path-B intermediate structures have no global insulating gap under the frozen insulating solver protocol',outcome_evidence=str(C/'response-outcomes.json')))
 print('REPORT',verdicts,'COMPLETE',complete,flush=True)
