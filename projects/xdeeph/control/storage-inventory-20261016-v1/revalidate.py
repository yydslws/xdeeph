from pathlib import Path
import json,csv,hashlib,os,time
R=Path('/share/lws/projects/xdeeph');B=Path(__file__).parent.resolve();O=R/'control/storage-inventory-20261012-v1'
load=lambda p:json.loads(p.read_text())
oldchecks=load(O/'analysis-checks.json');oldcsv=load(O/'evidence-csv.json');proof=load(R/'control/cleanup/raw-output-analysis-review-20261012.json');checks={};errs=[]
for root,v in oldchecks.items():
 tests=[];report=v.get('report','');tests.append({'path':report,'nonempty':bool(report and Path(report).is_file() and Path(report).stat().st_size)})
 for p,entry in oldcsv.items():
  if not p.startswith(root+'/'):continue
  try:
   rows=list(csv.DictReader(Path(p).open()));status={k:sorted(set(x.get(k,'') for x in rows)) for k in entry.get('statuses',{})};ok=len(rows)==entry['rows'] and status==entry.get('statuses',{})
   tests.append(dict(path=p,expected_rows=entry['rows'],actual_rows=len(rows),nonempty=Path(p).stat().st_size>0,statuses=status,ok=ok))
  except Exception as ex:tests.append(dict(path=p,ok=False,error=str(ex)))
 for x in proof.get(root,{}).get('analysis',[]):
  p=Path(x['path'])
  try:
   sh=hashlib.sha256(p.read_bytes()).hexdigest();tests.append(dict(path=str(p),sha256=sh,previous_sha256=x['sha256'],same=sh==x['sha256'],expected_rows=x.get('rows')))
  except Exception as ex:tests.append(dict(path=str(p),same=False,error=str(ex)))
 complete=v.get('complete',False) and all(t.get('ok',t.get('same',t.get('nonempty',True))) for t in tests) and len(tests)>1
 checks[root]=dict(complete=complete,prior_planned_checks=v.get('checks',{}),note=v.get('note',''),report=report,current_checks=tests,method='沿用已核实的计划定义，本轮重新打开结果、数行及校验既有证据SHA256；并非沿用占用数字')
 print('checked',root,len(tests),complete,flush=True)
(B/'analysis-checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2))
regen=load(O/'regeneration-checks.json');reserve=set()
for root,v in regen.items():
 paths=list(dict.fromkeys(v.get('sources',[])+v.get('graphs',[])+[v.get('script',''),v.get('graphscript','')]))
 current=[]
 for p in paths:
  if not p:continue
  a=Path(p);exists=a.exists();size=a.stat().st_size if exists and a.is_file() else None
  current.append(dict(path=p,resolved=str(a.resolve()),exists=exists,nonempty=size is None or size>0))
  if p in v.get('sources',[])+v.get('graphs',[]):reserve.update([p,str(a.resolve())])
 v['current_dependencies']=current;v['ok']=v.get('ok',False) and bool(current) and all(a['exists'] and a['nonempty'] for a in current)
 v['time_note']='历史回执耗时沿用；源文件存在性本轮重查，不执行生成/推理'
(B/'regeneration-checks.json').write_text(json.dumps(regen,ensure_ascii=False,indent=2));(B/'regeneration-reserved-paths.json').write_text(json.dumps(sorted(reserve),ensure_ascii=False,indent=2))
print('DONE',flush=True)
