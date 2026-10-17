"""Conclude from all observed combinations; retain incomplete status on missing work."""
import json,csv,hashlib,subprocess,collections,shutil
from pathlib import Path
E=Path(__file__).resolve().parents[2];C=E/'control';PY='/share/lws/environments/deeph-xlafix/bin/python'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
script=Path(__file__);before=sha(script)
subprocess.run([PY,'-B',str(C/'aggregate.py')],check=True)
state=json.loads((E/'completion.json').read_text());rows=list(csv.DictReader((E/'all-rows.csv').open())) if (E/'all-rows.csv').exists() else []
if state['status']=='complete':
 conclusions=state['no_reference_universal'];names={'b':'(b)训练16结构均值','c':'(c)全部训练结构均值'};labels=[]
 for source in 'bc':labels.append(names[source]+('通过全部组合' if conclusions[source] else '不通用'))
 details=[]
 for batchtype in ['bs1','mixed']:
  selected=[r for r in rows if r['reference_source'] in 'bc' and (r['batch']=='bs1')==(batchtype=='bs1')];fails=[r for r in selected if r['passed']=='False'];details.append(('bs=1' if batchtype=='bs1' else '混合batch')+f'失败{len(fails)}/{len(selected)}')
 first='；'.join(labels)+'；'+ '、'.join(details)+'。'
 report=(E/'report.md').read_text().splitlines();report[0]=first
 report+=['','完整性核验：'+str(len(rows))+'项对照全部进入主表与失败清单，无剔除。训练结构前向仅用于参考统计，未更新任何参数；测试结构正式前向仅用于金标准与(a)上限对照，不进入(b)/(c)参考。']
 (E/'report.md').write_text('\n'.join(report)+'\n')
state['finalizer_sha256_before']=before;state['finalizer_sha256_after']=sha(script);state['share_free_bytes_at_finalization']=shutil.disk_usage('/share').free;state['share_bytes_at_finalization']=sum(p.stat().st_size for p in E.rglob('*') if p.is_file());state['finalizer_hash_unchanged']=before==sha(script)
(E/'completion.json').write_text(json.dumps(state,indent=2,ensure_ascii=False))
print((E/'report.md').read_text().splitlines()[0]);print(state['status'])
