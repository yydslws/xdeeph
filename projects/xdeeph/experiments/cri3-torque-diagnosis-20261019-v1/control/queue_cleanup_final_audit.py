"""Audit only combinations actually included in the reduced report."""
import json,hashlib,shutil,os
from pathlib import Path
E=Path(__file__).resolve().parents[1];C=E/'control'
def load(q):return json.loads(q.read_text())
def save(q,v):q.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
def sha(q):
 h=hashlib.sha256()
 with Path(q).open('rb') as f:
  for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
 return h.hexdigest()
scope=load(C/'reduced-scope.json');ms=load(E.parent/'tangential-response-matrix-20261018-v1/control/models.json');ms=[m for m in ms if m['material']=='CrI3' or m['id']=='NiBr2-G96-long'];sel=load(E.parent/'tangential-response-matrix-20261018-v1/control/selection.json')
roots=[E/'A/protection',E/'final-protection']
for mi,si in scope['included']:
 m=ms[mi];sid=sel[m['material']]['selected'][si]['id'];r=E/'tasks'/m['id']/sid
 assert load(r/'completion.json')['done'];assert load(r/'completion.json')['raw_deleted'];assert load(r/'resources.json')['passed'];roots.append(r/'protection')
for sid in scope['k_structures']:
 r=E/'k-only'/sid;assert load(r/'completion.json')['done'];assert load(r/'resources.json')['passed'];roots.append(r/'protection')
expected={}
for root in roots:
 q=root/'sha256-before.json';assert q.exists(),q
 for path,digest in load(q).items():
  if path in expected:assert expected[path]==digest,('conflicting initial hashes',path)
  expected[path]=digest
save(C/'reduced-inputs-sha256-before-union.json',expected)
auth=load(C/'queue-cleanup-append-authorization.json');note=C/'scope-reduction-20261019.md';data=note.read_bytes();prefix=data[:auth['original_bytes']]
assert hashlib.sha256(prefix).hexdigest()==auth['original_sha256']
assert data[auth['original_bytes']:]==auth['append'].encode()
if str(note) in expected:
 assert expected[str(note)]==auth['original_sha256']
 expected[str(note)]=sha(note)
save(C/'queue-cleanup-authorized-document-after.json',dict(path=str(note),before=auth['original_sha256'],after=sha(note),append_only=True))
after={path:sha(path) for path in expected};changed=[path for path in expected if expected[path]!=after[path]];save(C/'reduced-inputs-sha256-after.json',dict(files=after,changed=changed,all_unchanged=not changed));assert not changed,changed
implementation=load(C/'implementation-sha256-before.json');implementation.update(load(C/'implementation-scope-amendment.json')['authorized_after'])
for manifest in ['scope-implementation-sha256-before.json','reduced-new-scripts-sha256-before.json','reduced-finalization-sha256-before.json']:
 implementation.update(load(C/manifest))
implementation[str(note)]=sha(note)
actual={q:sha(q) for q in implementation};assert actual==implementation,[(q,actual[q],implementation[q]) for q in actual if actual[q]!=implementation[q]]
save(C/'implementation-sha256-after.json',dict(files=actual,matches_recorded_revisions=True))
assert sha(C/'predeclared.md')==scope['predeclared_sha256']
report=(E/'report.md').read_text();report+='\n结束审计仅核对本报告实际使用的A、4组正式B、5组附加B、两个独立DFT k检查及运行中保留的k输出；全部来源首/末SHA256一致，原实验和HANDOFF未变。事后范围调整与提交/取消记录见control/scope-reduction-20261019.md、reduced-submission.json、scope-cancelled-pending.json。旧协调器因不再要求排除组合而退出的记录仅为调度范围变化，不是数值结果。Cr截断均为空操作，Ni保持原输入；没有训练、DFT计算或超参数搜索。\n';(E/'report.md').write_text(report)
v=load(E/'completion.json');v.update(independent_final_source_audit=True,all_original_inputs_unchanged=True,all_input_files_checked=len(expected),implementation_matches_recorded_revisions=True,predeclared_unchanged=True,scope_reduced_post_hoc=True,primary_combinations=scope['primary'],appendix_combinations=scope['appendix'],execution_scope_notes=['control/scope-reduction-20261019.md','control/scope-reduction-six-B-cancel-20261019.md','control/Ni-input-clarification.md'],share_bytes=sum(q.stat().st_size for q in E.rglob('*') if q.is_file()),share_free_bytes=shutil.disk_usage('/share').free);assert v['share_bytes']<5*2**30;save(E/'completion.json',v)
save(C/'final-audit-completion.json',dict(done=True,reduced_scope=True,files=len(expected),all_unchanged=True,report_sha256=sha(E/'report.md'),completion_sha256=sha(E/'completion.json'),job_id=os.environ['SLURM_JOB_ID']));print('REDUCED FINAL AUDIT COMPLETE',len(expected),flush=True)
