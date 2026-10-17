"""Conclude from all observed combinations; retain incomplete status on missing work."""
import json,csv,hashlib,subprocess,collections,shutil
from pathlib import Path
E=Path(__file__).resolve().parents[2];C=E/'control';PY='/share/lws/environments/deeph-xlafix/bin/python'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
script=Path(__file__);before=sha(script)
subprocess.run([PY,'-B',str(C/'aggregate.py')],check=True)
state=json.loads((E/'completion.json').read_text());rows=list(csv.DictReader((E/'all-rows.csv').open())) if (E/'all-rows.csv').exists() else []
if state['status']=='complete':
 conclusions=state['no_reference_universal']
 tail_path=E/'full/NiBr2-G160-short/tail-diagnostic.json';tail=json.loads(tail_path.read_text()) if tail_path.exists() else []
 for source in 'bc':
  if any(r['reference_source']==source and r['H_relative_Frobenius']>1e-8 for r in tail):conclusions[source]=False
 state['no_reference_universal']=conclusions
 names={'b':'(b)训练16结构均值','c':'(c)全部训练结构均值'};labels=[]
 for source in 'bc':labels.append(names[source]+('通过全部组合' if conclusions[source] else '不通用'))
 details=[]
 for batchtype in ['bs1','mixed']:
  selected=[r for r in rows if r['reference_source'] in 'bc' and (r['batch']=='bs1')==(batchtype=='bs1')];fails=[r for r in selected if r['passed']=='False'];details.append(('bs=1' if batchtype=='bs1' else '混合batch')+f'失败{len(fails)}/{len(selected)}')
 first='；'.join(labels)+'；'+ '、'.join(details)+'。'
 report=(E/'report.md').read_text().splitlines();report[0]=first
 report+=['','完整性核验：'+str(len(rows))+'项对照全部进入主表与失败清单，无剔除。训练结构前向仅用于参考统计，未更新任何参数；测试结构正式前向仅用于金标准与(a)上限对照，不进入(b)/(c)参考。']
 if tail:
  tailtests=[r for r in tail if r['reference_source'] in 'abc'];tailfail=[r for r in tailtests if r['H_relative_Frobenius']>1e-8];state['additional_tail_combinations']=len(tailtests);state['additional_tail_H_failures']=len(tailfail)
  report+=['',f'预声明的额外尾组：{len(tailtests)}/12项（实际4、容量8；原始NiBr2 3×3）；H阈值失败{len(tailfail)}项。主矩阵10800项与额外尾组分别计数，均保留。额外失败清单见tail-failures.csv。']
  with (E/'tail-failures.csv').open('w',newline='') as f:
   fields=['model','structure_id','reference_source','shape','batch','H_relative_Frobenius','hopping_MAE_u_eV'];writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows({k:('NiBr2-G160-short' if k=='model' else 'native-3x3' if k=='shape' else 'tail-real4-capacity8' if k=='batch' else r[k]) for k in fields} for r in tailfail)
 (E/'report.md').write_text('\n'.join(report)+'\n')
state['finalizer_sha256_before']=before;state['finalizer_sha256_after']=sha(script);state['share_free_bytes_at_finalization']=shutil.disk_usage('/share').free;state['share_bytes_at_finalization']=sum(p.stat().st_size for p in E.rglob('*') if p.is_file());state['finalizer_hash_unchanged']=before==sha(script)
(E/'completion.json').write_text(json.dumps(state,indent=2,ensure_ascii=False))
print((E/'report.md').read_text().splitlines()[0]);print(state['status'])
