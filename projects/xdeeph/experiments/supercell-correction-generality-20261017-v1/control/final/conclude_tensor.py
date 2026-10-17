import json,csv,collections,hashlib,shutil
from pathlib import Path
E=Path(__file__).resolve().parents[2];D=E/'layer-diagnostic/NiBr2-G160-short';state=json.loads((E/'completion.json').read_text());diag=json.loads((D/'completion.json').read_text()) if (D/'completion.json').exists() else {'status':'missing','passed':False};state['tensor_diagnostic']=diag
report=(E/'report.md').read_text()
if diag['passed']:
 rows=list(csv.DictReader((D/'tail-tensor-diff.csv').open()));groups=collections.defaultdict(list)
 for r in rows:groups[r['reference_source'],r['structure_id'],r['side']].append(r)
 text=['','真实边特征张量定位（各E/O扇区，首次相对Frobenius差>1e-8；按层调用顺序）：','', '|结构|方案|首个输入偏离|首个输出偏离|','|---|---|---|---|']
 for name in ['legacy','a','b','c']:
  for sid in ['99','92','95','89']:
   values=[]
   for side in ['input','output']:
    fail=next((r for r in groups[name,sid,side] if float(r['relative_Frobenius'])>1e-8),None);values.append(fail['layer']+'/'+fail['sector']+f' ({float(fail["relative_Frobenius"]):.7g})' if fail else 'none')
   text.append('|'+sid+'|'+name+'|'+'|'.join(values)+'|')
 text+=['','来源(a)在混合batch中取各成员自身Qpad的平均，保留旧实现的全batch归一化。真实边平方和也在全batch平均；单个Qpad参考常数不能同时恢复不同结构各自的完整分母。bs=1的同结构平铺验证只覆盖单结构条件。','','完整逐层逐扇区输入/输出Frobenius差和最大绝对差见 layer-diagnostic/NiBr2-G160-short/tail-tensor-diff.csv。原始捕获张量统计后已删除。']
 report+='\n'.join(text)+'\n'
else:
 state['status']='incomplete';report+='\n真实边张量诊断未完成，见 layer-diagnostic/NiBr2-G160-short/；不能将其认定为全部交付完成。\n'
(E/'report.md').write_text(report);state['share_free_bytes_at_finalization']=shutil.disk_usage('/share').free;state['share_bytes_at_finalization']=sum(p.stat().st_size for p in E.rglob('*') if p.is_file());state['final_analysis_sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')};(E/'completion.json').write_text(json.dumps(state,indent=2,ensure_ascii=False));print(state['status'])
