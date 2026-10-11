import os,sys,json,hashlib,subprocess,ast,csv
from pathlib import Path
B=Path(__file__).resolve().parent;R=B.parents[1];sys.path.insert(0,str(B))
from storage_slim import sha,save,protect
p=B/'preservation-check.json';r=json.loads(p.read_text());before=r['before'];after=protect(before);assert before==after
r.update(status='final',after=after,all_unchanged=True,protected_files=len(before),handoff_start_sha256=(B/'handoff-start.sha256').read_text().split()[0]);assert after[str(R/'HANDOFF.md')]==r['handoff_start_sha256']
compact=json.loads((B/'compact-preservation.json').read_text());extra=compact['before'];extra_after=protect(extra);assert extra==extra_after;r['compact_inputs_before']=extra;r['compact_inputs_after']=extra_after
originals=json.loads((B/'original-scripts-hashes.json').read_text());original_after=protect(originals);assert originals==original_after;r['original_scripts_before']=originals;r['original_scripts_after']=original_after
save(p,r)
checks=[]
for d in [B/'pilot/CrI3',B/'pilot/NiBr2',B/'pilot/checkpoint-point22']:
 rr=json.loads((d/'receipt.json').read_text());assert rr['status']=='done' and rr['scratch_deleted'];check=dict(task=str(d),status=rr['status'],scratch_deleted=rr['scratch_deleted'],raw_files=len(rr['raw']),compact_files=len(rr['compact']),audit_files=len(rr.get('audit_files',[])),files=[])
 for f in d.rglob('*'):
  if f.is_file():check['files'].append(dict(path=str(f),bytes=f.stat().st_size))
 # Receipt hash of every compact is checked again at finalization.
 for f in rr['compact']:assert sha(f['path'])==f['sha256']
 checks.append(check)
save(B/'pilot-files-final.json',checks)
syntax=[]
for q in B.glob('*.py'):ast.parse(q.read_text());syntax.append(dict(file=str(q),syntax='pass'))
save(B/'syntax-check.json',syntax)
(B/'df-end.txt').write_text(subprocess.check_output(['df','-h','/share'],text=True)+subprocess.check_output(['df','-i','/share'],text=True))
(B/'squeue-end.txt').write_text(subprocess.check_output(['squeue','-u','lws','-o','%.18i %.12P %.40j %.10T %.20R'],text=True))
print('FINAL_HASHES_UNCHANGED',len(before),len(extra),len(originals))
