from pathlib import Path
import json,hashlib,subprocess,datetime
E=Path(__file__).resolve().parents[1];C=E/'control'
def save(q,v):q.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
def sha(q):return hashlib.sha256(q.read_bytes()).hexdigest()
snapshot=subprocess.check_output(['squeue','-h','-u','lws','-o','%i|%T|%j'],text=True)
(C/'scope-reduction-queue-before.txt').write_text(snapshot)
scope=dict(post_hoc=True,reason='缩短交付时间；已读取A结果后由用户明确要求缩减',primary=[[0,0],[0,1]]+[[mi,si] for mi in [1,3] for si in range(4)],appendix=[[0,2]]+[[4,si] for si in range(4)],k_structures=['57_3','44_3'],k_grids=[12,16,24],legacy_coordinator='30118',legacy_audit='30120',predeclared_sha256=sha(C/'predeclared.md'),timestamp=datetime.datetime.now().isoformat())
scope['included']=scope['primary']+scope['appendix'];save(C/'reduced-scope.json',scope)
(C/'scope-reduction-20261019.md').write_text('''# 2026-10-19 事后范围缩减

这是读取 A 的结果之后，按用户后续明确要求作出的事后调整，原因仅为缩短交付时间；不是原预声明，不修改 control/predeclared.md，不将此调整称为预设筛选。

A 已完成的10模型×4结构结果全部保留。B 正式比较保留 CrI3 G160-short/G160-long 各4结构及 NiBr2 G96-long 的129、470。当前已运行的 Ni 243 与 B16-long 四结构继续完成，作为附加数据，不能伪装成预设完整比较；尚未开始的B16-short、Ni181取消，冗余待运行副本也取消，所有正在运行的数值作业不打断。

C 独立提交 DFT H/S 的 k=16、24 占据能带求和，57_3 与其余结构中DFT转矩中位数最小的44_3（2.26455 meV）。基准为原k=12；复用原response.at_k，不推理模型、不运行DFT。它们与B并行排队；资源实际启动由调度器决定。

运行中的原pilot和G160-long/57_3保持完整，包含它们原有的k检查，即使与独立检查重复也保留并核对。尚未开始的G160-long/44_3、76_7只算B，不再在B之后串行算k。16_9原运行作业的k结果保留为附加；76_7不补做k检查。

D 保留G160四结构short/long配对；B16-short未开始而取消，因此不能回答B16的块归因short/long比较，A的B16比较仍可报告。C只有两个正式结构做加密k，不能判定四结构均收敛。附加数据与正式数据在报告中标明覆盖结构。

新数值任务一次提交，不等待pilot或B完成。原运行协调/审计作业不取消、不修改；它们不支持缩减范围，另加范围门禁阻止被排除组合被旧协调器重新启动，新增协调/审计入口负责最终收口。旧协调器若因取消/门禁退出，属调度范围变化，不视为数值失败。最终审计仅合并实际报告A、正式B/C和附加数据的输入与实现；不要求取消组合存在结果。
''')
worker=(C/'full_worker.py').read_text().replace("if mat=='CrI3' and m['id']=='CrI3-G160-long-seed42':","if False:  # post-hoc scope: independent DFT k jobs")
(C/'reduced_worker.py').write_text(worker)
entry=(C/'full-entry.sh').read_text();pos=entry.index('exec 9>')
entry=entry[:pos]+'/share/lws/environments/deeph/bin/python -B "$TASK_CONTROL/scope_gate.py" "$1" "$2" || exit 0\n'+entry[pos:]
entry=entry.replace('"$TASK_CONTROL/full_worker.py"','"$TASK_CONTROL/reduced_worker.py"');(C/'full-entry.sh').write_text(entry)
(C/'scope_gate.py').write_text("import sys,json\nfrom pathlib import Path\nC=Path(__file__).resolve().parent\nv=json.loads((C/'reduced-scope.json').read_text())\nsys.exit(0 if list(map(int,sys.argv[1:3])) in v['included'] else 3)\n")
q=C/'implementation-scope-amendment.json';v=json.loads(q.read_text());v['scope_reduction_note']='scope-reduction-20261019.md';v['authorized_after'][str(C/'full-entry.sh')]=sha(C/'full-entry.sh');save(q,v)
save(C/'scope-implementation-sha256-before.json',{str(C/n):sha(C/n) for n in ['predeclared.md','full_worker.py','diagnose.py','analyze.py','full-entry.sh','reduced_worker.py','scope_gate.py','scope-reduction-20261019.md','reduced-scope.json']})
rows=[line.split('|') for line in snapshot.splitlines()];pending=[j for j,state,name in rows if state=='PENDING' and name.startswith('torque-diag')];cancel=[]
for j in pending:
 state=subprocess.check_output(['squeue','-h','-j',j,'-o','%T'],text=True).strip()
 if state=='PENDING':subprocess.run(['scancel','--state=PENDING',j],check=True);cancel.append(j)
save(C/'scope-cancelled-pending.json',dict(job_ids=cancel,rule='scancel --state=PENDING; running jobs untouched'))
print('Cancelled pending',cancel)
