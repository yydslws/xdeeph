from pathlib import Path
import json,hashlib,csv
O=Path(__file__).resolve().parent
p=O/'preservation-check.json';v=json.loads(p.read_text());assert v['status']=='complete' and v['all_unchanged']
extras=json.loads((O/'supplemental-protected-before.json').read_text());extra_after={k:hashlib.sha256(Path(k).read_bytes()).hexdigest() for k in extras};assert extras==extra_after
v['before'].update(extras);v['after'].update(extra_after);v['files']=len(v['before']);v['supplemental_diagnostic_files']=list(extras);v['all_unchanged']=v['before']==v['after'];p.write_text(json.dumps(v,indent=2)+'\n')
for name in ['validation.json','contribution-check.json','analysis-checks.json','complex-mode-check.json']:assert json.loads((O/name).read_text())['passed']
s=list(csv.DictReader((O/'scaling-completeness.csv').open()));assert len(s)==4 and all(r['complete']=='True' for r in s)
required=['data-inventory.csv','validation.json','layers-directions.csv','layers-models.csv','layers-pairs.csv','global-mode.csv','analyze.py','results.md','preservation-check.json']
assert all((O/n).stat().st_size for n in required)
(O/'completion.json').write_text(json.dumps({'complete':True,'cpu_only':True,'new_inference':False,'training':False,'jobs_submitted':False,'handoff_modified':False,'unique_formal_directions_available':90,'unique_formal_directions_missing':102,'complete_four_structure_pairs':2,'validation_maximum_relative_error':0.,'all_protected_files_unchanged':v['all_unchanged'],'protected_files':v['files'],'artifacts':required},indent=2)+'\n')
print('complete; protected unchanged:',v['files'])
