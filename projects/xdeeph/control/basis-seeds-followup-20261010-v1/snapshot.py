from pathlib import Path
import json,re,subprocess,hashlib,datetime
R=Path('/share/lws/projects/xdeeph');C=R/'control/basis-seeds-followup-20261010-v1';O=R/'results/summaries/basis-seeds-followup-20261010-v1'
def read(p):return json.loads(p.read_text())
state=read(C/'status.json');state['timestamp']=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat();state['queue']=subprocess.run(['squeue','-u','lws','-o','%.18i %.36j %.2t %R'],capture_output=True,text=True,check=True).stdout
progress=[]
for job in read(C/'training-submission.json'):
 logs=list(Path(job['config']).parent.glob('outputs/*/deepx.log'));text=logs[0].read_text() if logs else '';epochs=re.findall(r'\[train\] Epoch\s+(\d+)',text);progress.append(dict(name=job['name'],job_id=job['job_id'],latest_epoch=int(epochs[-1]) if epochs else None,log=str(logs[0]) if logs else None))
state['training_progress']=progress;state['NiBr2_wide_structures_complete']=sum((Path(t['directory'])/'completion.json').exists() for t in read(O/'NiBr2/tasks.json'));state['NiBr2_wide_structures_total']=720;state['mechanism_checkpoints_complete']=sum((O/'mechanism/models'/m['id']/'completion.json').exists() for m in read(O/'mechanism/models.json'));state['mechanism_checkpoints_total']=32;state['method_verified']=read(O/'mechanism/retained-method-verification.json');state['NiBr2_pilot_verified']=True;state['extra_actual_submissions']=read(C/'extra-submission.json') if (C/'extra-submission.json').exists() else None
protected=read(O/'protected-sources.json');state['old_results_and_HANDOFF_hashes_verified']=all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in protected.items());assert state['old_results_and_HANDOFF_hashes_verified']
state['existing_trajectory_supplements']={}
for name,material in [('existing-ni-supplement','NiBr2'),('existing-cri-supplement','CrI3')]:
 folder=C/name
 if (folder/'tasks.json').exists():
  tasks=read(folder/'tasks.json');state['existing_trajectory_supplements'][name]=dict(wide_complete=sum((Path(t['directory'])/'completion.json').exists() for t in tasks),wide_total=len(tasks),jobs=read(folder/'submission.json') if (folder/'submission.json').exists() else None)
state['aggregate_reports']={str(p):p.exists() for p in [O/'CrI3/comparison/results.md',O/'NiBr2/trajectory-report/results.md']};(C/'status.json').write_text(json.dumps(state,indent=2,ensure_ascii=False)+'\n')
lines=[f"更新时间：{state['timestamp']}", '资源：gpu / deeph / normal；a01,a02,a03,a04,a09,a10通过单GPU提交检查。所有实际作业固定a10。初始5张空闲GPU；他人排队因PrivateData=jobs无法确认。', '第1项：16训练17470–17485，long先提交；新seed wide17499，层级bootstrap/组内比较17501依赖训练成功。', f"第2项：NiBr2 wide已完成{state['NiBr2_wide_structures_complete']}/720个结构任务；机制已完成{state['mechanism_checkpoints_complete']}/32个checkpoint。pilot和旧方法复现均通过。其余wide17497、机制17505正在运行，汇总17507在成功后生成两条seed轨迹图、各自Spearman及综合checkpoint选择。", '第3项：4份配置检查通过；GPU估计分别32.5/20.8/16.1/16.1小时，计划预留40.0/26.0/20.3/20.3小时。资源门17521在第1项完成后仅按a10空闲GPU数量提交；不足时每15分钟重新确认并补交未提交配置，不迁移。', '第4项：6条已有完整MAE/DTR轨迹图表、12条seed轨迹的132个checkpoint和3258个validation MAE点已盘点。补交NiBr2两条short seed轨迹（17566/17568/17570），CrI3八条seed轨迹80个周期checkpoint wide（17572/17574/17576）；CPU均固定a10，排在第2项后。CrI3无overlap S，不能计算同一定义的价带交换比值，报告两指标暂定点。', '旧结果与HANDOFF hash检查通过。共享训练缓存的实际路径为code/CrI3/.jax_jit_cache。', f"[已有轨迹盘点]({O}/existing-trajectory-inventory/results.md)", f"[实验及方法定义]({R}/experiments/basis-seeds-followup-20261010-v1/PLAN.md)"]
(C/'status.md').write_text('\n\n'.join(lines)+'\n');print(state['queue']);print('Snapshot saved',state['timestamp'])
