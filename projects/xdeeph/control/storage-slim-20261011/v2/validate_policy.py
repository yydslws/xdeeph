import sys,subprocess,json
from pathlib import Path
B=Path(__file__).resolve().parent;sys.path.insert(0,str(B))
from storage_slim import Task,storage_args,save,sha,POLICY
cases=[['--storage-mode','compact'],['--storage-mode','compact','--storage-models','all','--storage-structures','1'],['--storage-mode','audit','--storage-models','m1','m2','--storage-structures','1'],['--storage-mode','compact','--storage-models','m1','--storage-structures','*']]
for args in cases:
 r=subprocess.run([sys.executable,'-B','-c','from storage_slim import storage_args;storage_args()',*args],cwd=B,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True);assert r.returncode!=0
save(B/'policy-rejections.json',dict(done=True,rejected=cases))
# Synthetic raw audit: all perturbations for one structure, no other structure.
storage_args(['--storage-mode','audit','--storage-models','m1','--storage-structures','s1'])
t=Task.__new__(Task);t.policy=POLICY.copy();t.model_id='m1';t.receipt={};t.scratch=B/'audit-fixture-source';t.dest=B/'audit-fixture-result';t.dest.mkdir()
for state in ['s1__zero','s1__plus','s2__zero']:
 d=t.scratch/'outputs/run/dft'/state;d.mkdir(parents=True);(d/'hamiltonian_pred.h5').write_bytes(('fixture '+state).encode())
t.audit('s1');assert len(t.receipt['audit_files'])==2
for x in t.receipt['audit_files']:assert sha(x['path'])==x['sha256']
assert not t.selected('audit','s2');t.model_id='m2';assert not t.selected('audit','s1')
# Nonselected compact must return without reading nonexistent graph/raw.
t.policy=dict(mode='compact',models=['m1'],structures=['s1']);assert t.compact('/no/graph',[],'s1',{}) is None
save(B/'policy-validation.json',dict(done=True,audit_all_selected_perturbations=True,audit_other_structure_absent=True,nonselected_compact_noop=True,synthetic_audit=t.receipt))
