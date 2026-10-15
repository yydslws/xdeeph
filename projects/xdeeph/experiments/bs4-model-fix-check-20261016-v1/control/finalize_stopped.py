import os,csv,json,sys,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from workflow import E,C,D,load,save,verify
assert os.environ.get('SLURM_JOB_ID')
check=load(E/'pilot/checks.json');completion=load(E/'pilot/completion.json');assert completion['status']!='passed'
verification=verify();assert verification['passed'];save(E/'checks.json',dict(status='stopped_on_first_failure',models={'batch-4':check,**{m['name']:dict(status='not_run_due_to_pilot_failure') for m in D['models'] if m['name']!='batch-4'}}))
save(E/'calibration.json',dict(status='not_run_due_to_pilot_failure',models={}))
actual={}
for p in sorted((E/'pilot').glob('*-receipt.json')):
 r=load(p);actual[r['tag']]=[b['structure_ids'] for b in r['batches']]
save(E/'batches.json',dict(status='formal_and_calibration_not_run',pilot_observed_batches=actual,models={}))
with (E/'per-structure.csv').open('w',newline='') as f:csv.writer(f).writerow(['model','structure_id','algorithm','all_MAE_u_eV','onsite_MAE_u_eV','hopping_MAE_u_eV','relative_to_a'])
previous=(E/'report.md').read_text();text=previous.split('\n停止原因：')[0]+'\n\n第 1 步检查结果（相对差为有效 H 元素的 Frobenius 范数差除以参考范数）：\n\n| 结构 | 恒等相对差（≤1e-12） | 复制等价相对差（≤1e-10） | 复制 MAE（μeV） | T1 相对误差（≤1e-8） |\n|---|---:|---:|---:|---:|\n'
for row in check['structures']:
 text+='| '+row['structure_id']+' | '+str(row.get('identity_relative_difference','未执行'))+' | '+str(row.get('duplicate_equivalence_relative_difference','未执行'))+' | '+str(row.get('duplicate_MAE_eV',0)*1e6 if 'duplicate_MAE_eV' in row else '未执行')+' | '+str(row.get('T1_relative_error','不适用/未执行'))+' |\n'
text+='\n停止原因：'+str(completion.get('error'))+'\n\n模型模块清单：\n\n'
for item in check.get('inventory',[]):text+='- `'+item['path']+'`\n'
text+='\n其余两个模型的动态模块清单与数值检查未执行；停止点之前的静态模型路径、epoch、配置及 196 个 test split 核对均通过。\n\n主表（fp64 的 a、a2、b、c1、c2 均因门槛失败未运行，不据此判断“修好了”）：\n\n| 模型 | 算法 | 精度 | 全部 MAE（μeV） | onsite | hopping |\n|---|---|---|---:|---:|---:|\n'
for model in D['models']:
 for alg in ['a','a2','b','c1','c2']:text+=f"| {model['name']} | {alg} | fp64 | 未运行 | 未运行 | 未运行 |\n"
old=list(csv.DictReader((E.parent/'deps-cuda12-stable-20261011-v1/bs4-retest.csv').open()))
for r in old:
 if r['model'] in [m['name'] for m in D['models']]:text+=f"| {r['model']} | 旧 bs={r['inference_bs']} 参考 | fp32 | {float(r['test_MAE_structure_mean'])*1e6:.8g} | — | — |\n"
text+='\n校准未执行，未产生 Qpad_ref/Qbar_ref 的 16 组统计。per-structure.csv 仅保留表头，防止将检查结构或缺失值误当成正式 test 结果。batches.json 包含从实际前向输入和输出 ID 核对的试点批次。\n\n试点资源：作业 '+completion['job_id']+'，节点 '+completion['node']+'，8 核、32 GiB、4 小时上限，不申请 GPU。总耗时 '+str(completion['elapsed_seconds'])+' 秒，采样峰值 RSS '+str(completion['peak_rss_bytes']/2**30)+' GiB，节点本地 scratch 峰值 '+str(completion['peak_scratch_bytes']/2**30)+' GiB（0.5 秒采样，可能遗漏短瞬时峰值）。\n\n所有已读旧文件的 SHA256 结束校验一致，共 '+str(verification['files'])+' 个文件。原始 H 除至多一个审计结构外均已从本任务 scratch 删除；旧实验与 HANDOFF 未修改。\n'
(E/'report.md').write_text(text)
completion.update(status='stopped_on_check_failure',finalization_job_id=os.environ['SLURM_JOB_ID'],sha256=verification,share_additional_bytes=sum(p.stat().st_size for p in E.rglob('*') if p.is_file()),formal_jobs_submitted=False,calibration_executed=False);save(E/'completion.json',completion)
