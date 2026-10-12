import importlib.util,json,collections,datetime
from pathlib import Path
E=Path(__file__).resolve().parent.parent
s=importlib.util.spec_from_file_location('resume',E/'cpu-resume.py');r=importlib.util.module_from_spec(s);s.loader.exec_module(r)
records=r.load(E/'control/task-result-map.json');counts=collections.Counter();missing=[]
for e in records:
 try:r.validate(Path(e['path']),e);counts[r.group(e)]+=1
 except Exception as x:missing.append(dict(entry=e,error=repr(x)))
result=dict(time=datetime.datetime.now().astimezone().isoformat(),expected=dict(collections.Counter(r.group(e) for e in records)),complete=dict(counts),missing=missing)
r.save(E/'control/closeout-receipt-audit.json',result);print(json.dumps(result,ensure_ascii=False,indent=2))
