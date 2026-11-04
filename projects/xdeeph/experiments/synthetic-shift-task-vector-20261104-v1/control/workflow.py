from common_local import *
import sys,re,tomllib

def model_record(task,idx,epoch,live=False):
 root=E/'training'/task/f'lr{idx}'
 if not live:assert load(root/'exit.json')['returncode']==0
 output_parent=root/load(root/'plan.json').get('output_subdir','outputs')
 outputs=[p for p in output_parent.iterdir() if (p/'model/train.toml').exists()];assert len(outputs)==1
 out=outputs[0];effective=tomllib.loads((out/'model/train.toml').read_text());orig=tomllib.loads((SRC/'model/train.toml').read_text());text=(out/'deepx.log').read_text()
 assert 'loading the `latest` model' in text and 'applying new optimizer' in text
 epochs=re.findall(r'\[train\] Epoch (\d+) .*?Val-Loss ([\deE.+-]+).*?Scale ([\deE.+-]+)',text);assert (epoch<=len(epochs)<=50 if live else len(epochs)==50) and [int(v[0]) for v in epochs]==list(range(1,len(epochs)+1))
 assert all(float(v[2])==1 for v in epochs);assert effective['data']['dataloader']==orig['data']['dataloader'];assert load(out/'dataset_split.json')==load(SRC/'dataset_split.json');assert effective['system']['float_type']=='fp32'
 lr=load(root/'plan.json')['lr'];assert effective['process']['train']['optimizer']['init_learning_rate']==lr
 assert (out/'model/params/latest.pytree'/f'epoch_{epoch}/default').exists()
 ident=f'{task}-lr{idx}-epoch{epoch:02d}'
 m=dict(id=ident,source_model=str(out/'model'),epoch=epoch,new_epoch=epoch,kind='latest',material='NiBr2',split=str(out/'dataset_split.json'),dataloader=orig['data']['dataloader'],direct_checkpoint=True,alpha=.5,label_N=.020 if task in ['N','NP'] else 0.,label_P=.010 if task in ['P','NP'] else 0.,lr=lr,lr_index=idx,task=task)
 save(C/'model-records'/f'{ident}.json',m);save(root/'native-loading-check.json',dict(passed=True,loaded_epoch1246=True,new_optimizer=True,epochs=len(epochs),lr=lr,dataloader_exact=True,split_exact=True))
 return m

def evaluate(ident):
 cmd=[PYCPU,'-B',str(C/'evaluation.py'),ident];subprocess.run(cmd,check=True);return load(E/'metrics'/ident/'summary.json')

def protect():
 before=load(C/'source-sha256-before.json');after={p:sha(p) for p in before};save(C/'source-sha256-final.json',after);same=before==after
 save(C/'source-protection-final.json',dict(all_unchanged=same,file_count=len(before),files={p:dict(before=before[p],after=after[p],unchanged=before[p]==after[p]) for p in before}));assert same

def report():
 state=load(C/'experiment-state.json');lines=[f"第 1 关：{state.get('gate1','执行中')}；第 2 关：{state.get('gate2','未执行')}。",'','科学判据：control/predeclared.md。人造在位平移不等于真实 DFT+U，本实验只检验方法机制。','', '基准：NiBr2 double-long epoch1246；原调度峰值 lr_peak=0.00025；拟合门槛为2×28.0641544=56.1283088 μeV；半径门槛严格小于4.04%。推理沿用冻结fp64、bs1/by_structure、原完整dataloader、moment_clip、厄米后处理有效监督复数矩阵元逐结构MAE。', '', '|标签|学习率档位|学习率|保存点epoch|标签验证H MAE / μeV|拟合|相对范数|权重余弦|','|---|---|---:|---:|---:|---|---:|---:|']
 for a in state.get('assessments',[]):
  d=a.get('distance',{}).get('overall',{});fmt=lambda v:'未测' if v is None else f'{v:.12g}'
  lines.append('|'+ '|'.join([a['task'],str([.01,.03,.10][a['lr_index']])+'×lr_peak',f"{a['lr']:.12g}",str(a['epoch']),f"{a['mae_eV']*1e6:.12g}",'是' if a['fit'] else '否',fmt(d.get('relative_norm')),fmt(d.get('cosine'))])+'|')
 if state.get('scaling'):
  lines+=['','|λ|Ni d 平移 / eV|理想值 / eV|相对偏差|验证H MAE / μeV|','|---:|---:|---:|---:|---:|']
  for v in state['scaling']:
   lines.append(f"|{v['lambda']:g}|{v['Ni_d_shift_eV']:.12g}|{v['ideal_eV']:.12g}|"+('不适用' if v['lambda']==0 else f"{v['relative_error']:.12g}")+f"|{v['validation_H_MAE_eV']*1e6:.12g}|")
  lines+=['','![λ vs Ni d 平移量](lambda-vs-Ni-d-shift.png)']
 if state.get('stage2_comparison'):
  v=state['stage2_comparison'];lines+=['','|模型|相对范数|权重余弦|NP验证H MAE / μeV|Ni d 平移 / eV|Br p 平移 / eV|','|---|---:|---:|---:|---:|---:|']
  for name in ['P','sum','NP']:
   row=v[name];d=row['distance']['overall'];m=row['metrics'];lines.append(f"|{name}|{d['relative_norm']:.12g}|{d['cosine']:.12g}|{m['validation_H_MAE_eV']*1e6:.12g}|{m['Ni_d_shift_eV']:.12g}|{m['Br_p_shift_eV']:.12g}|")
  lines+=['',f"相加/NP直接微调 MAE 比值：{v['MAE_ratio']:.12g}。"]
 lines+=['','整体及逐顶层模块范数与余弦见 control/distances/；优化器计数见 control/optimizer-checks/；标签逐结构校验见 control/label-check-*.json；逐结构指标与 clipped-moments.json 见 metrics/；Slurm 提交记录见 control/submission-*.json。','', '## 技术备注','', '项目自有对象元数据采用 allow_pickle=True；人工标签以complex128保存指定平移的fp64加法值，重新读盘逐值核实，训练保持fp32。兼容配置仅在本实验副本补vr_focus_size=256并设置人工标签路径，原始文件只读；从上一实验只读复制已有编译缓存到本实验目录，未改写共享或旧缓存。']
 if state.get('technical_note'):lines+=['',state['technical_note']]
 if state.get('closed'):lines+=['','实验已结束，36个原始保护文件前后SHA256全部不变，见 control/source-protection-final.json。']
 (E/'report.md').write_text('\n'.join(lines)+'\n')
 h=R/'HANDOFF.md';text=h.read_text();prefix='- `'+E.name+'`：';new=prefix+f"第1关{state.get('gate1','执行中')}，第2关{state.get('gate2','未执行')}"+'。来源：`experiments/'+E.name+'/report.md`。';rows=text.splitlines();matches=[i for i,r in enumerate(rows) if r.startswith(prefix)];assert len(matches)==1;rows[matches[0]]=new;h.write_text('\n'.join(rows)+'\n')

def write_state(state):save(C/'experiment-state.json',state);report()
def close(state):
 state['closed']=True;protect();write_state(state);save(C/'status.json',dict(status='completed',gate1=state.get('gate1'),gate2=state.get('gate2'),job_id=os.environ.get('SLURM_JOB_ID')))

def start():
 from training import launch
 manifest=tomllib.loads((SRC/'model/train.toml').read_text());save(C/'run-manifest.json',dict(source=str(SRC),dataloader=manifest['data']['dataloader'],lr_peak=.00025))
 base=dict(id='baseline',source_model=str(SRC/'model'),epoch=1246,kind='latest',material='NiBr2',split=str(SRC/'dataset_split.json'),dataloader=manifest['data']['dataloader'],direct_checkpoint=True,alpha=.5,label_N=0.,label_P=0.)
 save(C/'model-records/baseline.json',base);state=dict(gate1='执行中',gate2='未执行',assessments=[],selected={});write_state(state);launch('N',0)

def assess(task,idx,live=False):
 from weights import distance,optimizer_check
 from training import launch
 state=load(C/'experiment-state.json')
 if state.get('closed') or task in state.get('selected',{}) or f'{task}:{idx}' in state.get('assessed_runs',[]):return
 assert state.get('gate1')!='负面' and state.get('gate2')!='负面'
 if not (E/'metrics/baseline/summary.json').exists():evaluate('baseline')
 fitted=None
 for epoch in [10,20,30,40,50]:
  if live:
   import time
   root=E/'training'/task/f'lr{idx}'
   while True:
    outputs=list((root/load(root/'plan.json').get('output_subdir','outputs')).glob('*/deepx.log'))
    ready=False
    if len(outputs)==1:
     text=outputs[0].read_text();ready=bool(re.search(r'\[train\] Epoch '+str(epoch)+r' .*?Val-Loss',text)) and (outputs[0].parent/'model/states/latest.pytree'/f'epoch_{epoch}/default').exists()
    if ready:break
    if (root/'exit.json').exists():assert load(root/'exit.json')['returncode']==0,'Native training failed before checkpoint ready'
    time.sleep(15)
  m=model_record(task,idx,epoch,live);optimizer_check(m);v=evaluate(m['id']);fit=v['validation_H_MAE_eV']<=2*28.0641544e-6
  a=dict(task=task,lr_index=idx,lr=m['lr'],epoch=epoch,mae_eV=v['validation_H_MAE_eV'],fit=fit)
  if fit:a['distance']=distance(m,m['id'])
  state['assessments'].append(a);write_state(state)
  if fit:
   fitted=m;state['selected'][task]=m;write_state(state)
   if live:
    job=load(E/'training'/task/f'lr{idx}/job.json')['job_id']
    save(E/'training'/task/f'lr{idx}/early-stop.json',dict(selected_epoch=epoch,reason='First predeclared saved checkpoint fits; stop remaining epochs in this experiment-owned training job',job_id=job))
    cancel=subprocess.run(['scancel',str(job)],capture_output=True,text=True)
    save(E/'training'/task/f'lr{idx}/early-stop-result.json',dict(returncode=cancel.returncode,stdout=cancel.stdout,stderr=cancel.stderr))
   break
 state.setdefault('assessed_runs',[]).append(f'{task}:{idx}');write_state(state)
 if fitted is None:
  if task=='N' and idx<2:launch('N',idx+1);return
  state['gate1' if task=='N' else 'gate2']='负面';close(state);return
 if task=='N':
  if a['distance']['overall']['relative_norm']>=.0404:state['gate1']='负面';close(state);return
  scaling(state)
 elif task=='P':launch('NP',idx)
 else:addition(state)

def scaling(state):
 from weights import build
 m=state['selected']['N'];jobs=[]
 for lam in [0.,.25,.5,.75,1.]:
  ident=f'lambda-{int(lam*1000):03d}';build(ident,[(lam,m)],.020*lam,0.)
  jobs.append(submit('syn-eval-'+ident,'evaluation.py',[ident],hours=12,mem='24G',cpus=4))
 j=submit('syn-scaling-decision','workflow.py',['scaling_finish'],dep=jobs,hours=2,mem='8G',cpus=2)
 save(C/'scaling-submission.json',dict(evaluation_jobs=jobs,decision_job=j));save(C/'status.json',dict(status='scaling_evaluation',jobs=jobs,decision_job=j));write_state(state)

def scaling_finish():
 import numpy as np
 state=load(C/'experiment-state.json');rows=[]
 for lam in [0.,.25,.5,.75,1.]:
  ident=f'lambda-{int(lam*1000):03d}';v=load(E/'metrics'/ident/'summary.json');ideal=.020*lam;rel=abs(v['Ni_d_shift_eV']-ideal)/ideal if lam else None
  rows.append(dict(**v,**{'lambda':lam},ideal_eV=ideal,relative_error=rel))
 state['scaling']=rows
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 plt.figure(figsize=(5.5,4));x=[r['lambda'] for r in rows];plt.plot(x,[r['Ni_d_shift_eV']*1000 for r in rows],'o-',label='Measured Ni d shift');plt.plot(x,np.array(x)*20,'--',label='Ideal');plt.xlabel('lambda');plt.ylabel('Ni d onsite shift (meV)');plt.legend();plt.tight_layout();plt.savefig(E/'lambda-vs-Ni-d-shift.png',dpi=180);plt.close()
 positive=all(r['relative_error']<.05 for r in rows[1:]);state['gate1']='正面' if positive else '负面';write_state(state)
 if not positive:close(state);return
 j=submit('syn-stage2-labels','workflow.py',['stage2'],hours=4,mem='16G',cpus=2);save(C/'status.json',dict(status='stage2_preparation',job_id=j))

def stage2():
 from prepare_labels import prepare
 from training import launch
 assert load(C/'experiment-state.json')['gate1']=='正面'
 # Both copies and projected experiment total are checked before writing either graph.
 current=sum(p.stat().st_size for p in E.rglob('*') if p.is_file())
 copy_estimate=int(load(C/'label-check-N.json')['actual_bytes']*1.02)
 projected=current+2*copy_estimate+2*1024**3
 save(C/'stage2-space-estimate.json',dict(current_bytes=current,two_graph_copy_estimate_bytes=2*copy_estimate,remaining_training_model_allowance_bytes=2*1024**3,projected_total_bytes=projected,limit_bytes=20*1024**3))
 if projected>20*1024**3:
  state=load(C/'experiment-state.json');state['technical_note']='第二关预计总空间超过20 GiB，已在复制前停止，等待用户确认空间授权；见 control/stage2-space-estimate.json。';write_state(state)
  save(C/'status.json',dict(status='needs_user_space_confirmation',projected_total_bytes=projected));protect();return
 prepare('P');prepare('NP');state=load(C/'experiment-state.json');state['gate2']='执行中';write_state(state);launch('P',state['selected']['N']['lr_index'])

def addition(state):
 from weights import build,distance,restore,BASE
 import numpy as np,jax
 n=state['selected']['N'];p=state['selected']['P'];npmodel=state['selected']['NP'];m=build('sum',[(1.,n),(1.,p)],.020,.010);v=evaluate('sum');d=distance(m,'sum')
 # Re-evaluate P against NP labels for a comparable stage2 table, no extra training.
 pm=dict(p,id='P-on-NP',label_N=.020,label_P=.010);save(C/'model-records/P-on-NP.json',pm);pv=evaluate('P-on-NP');pd=load(C/'distances'/f"{p['id']}.json");nd=load(C/'distances'/f"{npmodel['id']}.json");nv=load(E/'metrics'/npmodel['id']/'summary.json')
 ta=restore(BASE,'params');tn=restore(n,'params');tp=restore(p,'params');aa=bb=ab=0.
 for x,y,z in zip(jax.tree_util.tree_leaves(ta),jax.tree_util.tree_leaves(tn),jax.tree_util.tree_leaves(tp)):
  a=np.asarray(y).astype(np.float64)-np.asarray(x).astype(np.float64);b=np.asarray(z).astype(np.float64)-np.asarray(x).astype(np.float64);aa+=float(np.vdot(a,a));bb+=float(np.vdot(b,b));ab+=float(np.vdot(a,b))
 taskcos=ab/np.sqrt(aa*bb) if aa*bb else None
 ratio=v['validation_H_MAE_eV']/nv['validation_H_MAE_eV'];state['stage2_comparison']=dict(P=dict(metrics=pv,distance=pd),sum=dict(metrics=v,distance=d),NP=dict(metrics=nv,distance=nd),MAE_ratio=ratio,task_vector_cosine=taskcos)
 good=ratio<=1.20 and abs(v['Ni_d_shift_eV']-.020)/.020<.05 and abs(v['Br_p_shift_eV']-.010)/.010<.05 and pd['overall']['relative_norm']<.0404 and d['overall']['relative_norm']<.0404
 state['gate2']='正面' if good else '负面';close(state)

if __name__=='__main__':
 assert os.environ.get('SLURM_JOB_ID'),'Numerical experiment work must run in Slurm'
 mode=sys.argv[1]
 try:
  if mode=='start':start()
  elif mode in ['assess','assess_live']:
   import fcntl
   with (C/'assessment.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX);assess(sys.argv[2],int(sys.argv[3]),mode=='assess_live')
  elif mode=='stage2':stage2()
  elif mode=='scaling_finish':scaling_finish()
  elif mode=='report':report()
  else:raise ValueError(mode)
 except Exception as exc:
  save(C/'engineering-error.json',dict(mode=mode,args=sys.argv,error=repr(exc),job_id=os.environ.get('SLURM_JOB_ID'),time_unix=time.time()));raise
