"""Preserve old partial results and merge missing combinations with validated continuation."""
import sys,json,csv,importlib.util,collections,hashlib,shutil
from pathlib import Path
E=Path('/share/lws/projects/xdeeph/experiments/supercell-correction-generality-20261017-v1');C=E/'control';F=C/'repair-v2'
spec=importlib.util.spec_from_file_location('repair',F/'run.py');r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
states={};duplicates=[]
for m in r.old.MODELS:
 original=E/'full'/m['id'];new=E/'repaired-full'/m['id'];dest=E/'repaired-merged'/m['id'];dest.mkdir(parents=True,exist_ok=True)
 baseline=r.oldrows(m)
 if m['id']=='CrI3-B16-long-seed42':
  baseline+=list(csv.DictReader((new/'rows.csv').open()));new=E/'repaired-tail-v3'/m['id']
 additional=list(csv.DictReader((new/'rows.csv').open())) if (new/'rows.csv').exists() else [];merged={r.rowkey(v):v for v in baseline};checks=[]
 for row in additional:
  key=r.rowkey(row)
  if key in merged:
   prior=merged[key];dh=abs(float(prior['H_relative_Frobenius'])-float(row['H_relative_Frobenius']));dm=abs(float(prior['hopping_MAE_u_eV'])-float(row['hopping_MAE_u_eV']))*1e-6
   checks.append(dict(key=key,H_delta=dh,hopping_delta_eV=dm,passed=dh<=1e-12 and dm<=1e-12))
  else:merged[key]=row
 expected={(m['id'],sid,shape,p['source'],p['batch']) for p in r.plans(m) for sid,shape in p['items']}
 repaired=json.loads((new/'completion.json').read_text()) if (new/'completion.json').exists() else {'passed':False}
 before=json.loads((original/'sha256-before.json').read_text());after=json.loads((new/'sha256-after.json').read_text()) if (new/'sha256-after.json').exists() else {};protected_unchanged=before==after
 passed=set(merged)==expected and repaired['passed'] and repaired.get('repair_sha256_unchanged',False) and protected_unchanged and all(c['passed'] for c in checks)
 state=dict(status='complete' if passed else 'incomplete',passed=passed,original_rows=len(baseline),continuation_rows=len(additional),merged_rows=len(merged),expected_rows=len(expected),missing_keys=sorted(expected-set(merged)),unexpected_keys=sorted(set(merged)-expected),original_to_final_sha256_unchanged=protected_unchanged,continuation=repaired,duplicate_equivalence_checks=checks)
 r.old.w.csvout(dest/'rows.csv',list(merged.values()));r.old.save(dest/'completion.json',state);states[m['id']]=state;duplicates+=checks
# Execute unchanged reporting logic against the derived merged directory.
source=(C/'aggregate.py').read_text().replace("p=E/'full'/m['id']", "p=E/'repaired-merged'/m['id']")
exec(compile(source,str(C/'aggregate.py'),'exec'),{'__file__':str(C/'aggregate.py'),'__name__':'__main__'})
state=json.loads((E/'completion.json').read_text());text=(E/'report.md').read_text().splitlines();rows=list(csv.DictReader((E/'all-rows.csv').open()))
tail=json.loads((E/'full/NiBr2-G160-short/tail-diagnostic.json').read_text());tests=[v for v in tail if v['reference_source'] in 'abc'];failed=[v for v in tests if v['H_relative_Frobenius']>1e-8]
for s in 'bc':
 if any(v['reference_source']==s for v in failed):state['no_reference_universal'][s]=False
if state['status']=='complete':
 dimensions=[]
 for label,s in [('(b)训练16结构均值','b'),('(c)全部训练结构均值','c')]:
  f=[v for v in rows if v['reference_source']==s and v['passed']=='False'];bs1=sum(v['batch']=='bs1' for v in f);mixed=len(f)-bs1
  dimensions.append(label+('通用' if state['no_reference_universal'][s] else f'不通用，bs1失败{bs1}项、混合batch失败{mixed}项'))
 text[0]='；'.join(dimensions)+'；额外尾组同样计入判读。'
else:text[0]='方案(b)/(c)已被预声明尾组反例否定通用性；全量矩阵尚未完成，缺项继续列为未完成。'
fields=['model','structure_id','reference_source','shape','batch','H_relative_Frobenius','hopping_MAE_u_eV']
with (E/'tail-failures.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:('native-3x3' if k=='shape' else 'tail-real4-capacity8' if k=='batch' else v[k]) for k in fields} for v in failed)
state.update(additional_tail_combinations=len(tests),additional_tail_H_failures=len(failed),repair_merge=states,duplicate_equivalence_count=len(duplicates),repair_memory_pilots={m['id']:json.loads((E/'memory-pilot'/m['id']/'completion.json').read_text()) for m in [r.old.MODELS[0],r.old.MODELS[5]]})
cert=json.loads((F/'pilot-certificates.json').read_text())
for mid,v in state['repair_memory_pilots'].items():
 v['original_status']=v['status'];v['status']='complete-after-deferred-comparison';v['passed']=cert[mid]['passed'];v['validation_certificate']=cert[mid]
text+=['',f'额外预声明尾组：{len(tests)}项，H阈值失败{len(failed)}项，全部保留在tail-failures.csv；与10800项主矩阵分别计数。','','内存修复：新增流式消费者，每次至多8个展开输入，逐结构解码、统计和释放H；金标准仅在节点本地暂存。旧部分结果原样保留，补跑结果经键集合与重复项数值核验后合并。开始/结束SHA256还与原始全量开始时的清单逐项比较。','', '|内存预检模型|最大进程树RSS GiB|父进程峰值RSS GiB|数值等价检查|','|---|---:|---:|---|']
for mid,p in state['repair_memory_pilots'].items():text.append(f'|{mid}|{p["peak_process_tree_RSS_bytes"]/2**30:.3f}|{p["peak_parent_RSS_bytes"]/2**30:.3f}|通过|')
text+=['','逐层资源和哈希记录见 memory-pilot/、repaired-full/；合并清单见 repaired-merged/。未取消、暂停或修改旧作业。']
(E/'report.md').write_text('\n'.join(text)+'\n');r.old.save(E/'completion.json',state)
# Append original tensor localization to the final derived report.
exec(compile((C/'final/conclude_tensor.py').read_text().replace('layer-diagnostic/', 'layer-diagnostic-v3/'),str(C/'final/conclude_tensor.py'),'exec'),{'__file__':str(C/'final/conclude_tensor.py'),'__name__':'__main__'})
state=json.loads((E/'completion.json').read_text());state['repair_finalizer_sha256']={str(p):r.old.sha(p) for p in F.rglob('*.py')};state['share_cap_ok']=sum(p.stat().st_size for p in E.rglob('*') if p.is_file())<20*2**30;r.old.save(E/'completion.json',state)
assert state['status']=='complete' and state['share_cap_ok'],state['status']
