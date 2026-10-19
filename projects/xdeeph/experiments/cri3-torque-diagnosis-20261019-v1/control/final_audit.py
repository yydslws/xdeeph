"""Final independent read-only source audit and execution-scope disclosure."""
import os,json,time,hashlib,csv,statistics,shutil,subprocess
from pathlib import Path
E=Path(__file__).resolve().parents[1];C=E/'control'
def load(q):return json.loads(q.read_text())
def save(q,v):
 t=q.with_name(q.name+'.audit-new');t.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');t.replace(q)
def sha(q):
 h=hashlib.sha256()
 with Path(q).open('rb') as f:
  for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
 return h.hexdigest()
while True:
 if (E/'completion.json').exists():
  v=load(E/'completion.json')
  if v.get('done'):break
  if v.get('status')=='incomplete':raise RuntimeError(v)
 time.sleep(20)
expected={}
for q in E.rglob('sha256-before.json'):
 for path,digest in load(q).items():
  if path in expected:assert expected[path]==digest,('inconsistent baseline hash',path)
  expected[path]=digest
save(C/'all-inputs-sha256-before-union.json',expected)
after={path:sha(path) for path in expected};changed=[path for path,digest in expected.items() if after[path]!=digest]
save(C/'all-inputs-sha256-after.json',dict(files=after,changed=changed,all_unchanged=not changed));assert not changed,changed
implementation=load(C/'implementation-sha256-before.json');implementation.update(load(C/'implementation-scope-amendment.json')['authorized_after']);actual={path:sha(path) for path in implementation};assert actual==implementation
save(C/'implementation-sha256-after.json',dict(files=actual,matches_recorded_revisions=True))
# Clarify the mixed intercept/slope interpretation without changing any statistic.
report=(E/'report.md').read_text();report=report.replace('CrI3 四模型中 1/4 满足预设“固定底噪主导”标准','CrI3 的误差总体为固定底噪与比例项并存（四模型 a、b 的95%区间均大于0），其中1/4满足预设“固定底噪主导”标准',1)
report+='\n补充执行说明：Cr截断要求仅用于Cr，四个Cr结构均为空操作；Ni对照保留原始输入。NiBr2 129中1个Ni磁矩在训练范围外，已记录而未截断，确保与原表一致；不能将Ni原输入范围检查误写为全部Ni都在训练范围内。见control/Ni-input-clarification.md。扩展调度在pilot模型/DFT逐分量及torques.csv复现通过、scratch占用核验后进行；pilot剩余块诊断与其余19结构并行，原运行作业不取消/不修改，最终仍等待全部完成。见control/post-reproduction-expansion.md。\n'
report+='\n独立结束审计：control/all-inputs-sha256-before-union.json 合并各输入首次数值使用前的SHA256；control/all-inputs-sha256-after.json在全部计算结束后再次读取原输入核验，全部未变。实现的明确修订也与记录一致（implementation-sha256-after.json）。/share最终剩余字节与新增目录大小见completion.json；未删除任何旧实验输出、checkpoint或持久数据。\n'
(E/'report.md').write_text(report)
v=load(E/'completion.json');v.update(independent_final_source_audit=True,all_original_inputs_unchanged=True,all_input_files_checked=len(expected),implementation_matches_recorded_revisions=True,Ni_control_original_input=True,Ni129_outside_training_range_atoms=1,Cr_clipping_all_noop=True,execution_scope_notes=['control/Ni-input-clarification.md','control/post-reproduction-expansion.md'],share_bytes=sum(q.stat().st_size for q in E.rglob('*') if q.is_file()),share_free_bytes=shutil.disk_usage('/share').free);assert v['share_bytes']<5*2**30;save(E/'completion.json',v)
save(C/'final-audit-completion.json',dict(done=True,files=len(expected),all_unchanged=True,report_sha256=sha(E/'report.md'),completion_sha256=sha(E/'completion.json'),job_id=os.environ['SLURM_JOB_ID']));print('INDEPENDENT FINAL AUDIT COMPLETE',len(expected),flush=True)
