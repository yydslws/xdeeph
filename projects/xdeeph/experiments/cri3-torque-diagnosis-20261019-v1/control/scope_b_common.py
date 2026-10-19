import json, hashlib, os
from pathlib import Path
import numpy as np
E=Path(__file__).resolve().parents[1]; C=E/'control'
CAT=['M_onsite_spin0','M_onsite_spin1','L_onsite_spin0','L_onsite_spin1','M-L','L-L','M-M']
PRIMARY=[('NiBr2-G96-long','129'),('NiBr2-G96-long','470'),('CrI3-G160-long-seed42','16_9'),('CrI3-G160-long-seed42','57_3')]
EXTRA=[('NiBr2-G96-long','243'),('CrI3-B16-long-seed42','76_7'),('CrI3-B16-long-seed42','16_9'),('CrI3-B16-long-seed42','44_3'),('CrI3-B16-long-seed42','57_3')]
def load(p): return json.loads(Path(p).read_text())
def save(p,v):
 p=Path(p); t=p.with_name(p.name+'.b-new'); t.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n'); t.replace(p)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*2**20),b''): h.update(b)
 return h.hexdigest()
def validate(model,sid):
 r=E/'tasks'/model/sid
 names=['DFT','model']+[c+'-'+mode for c in CAT for mode in ['replace','only']]+['H-errors','clipping']
 data={n:load(r/(n+'.json')) for n in names}
 ref=np.asarray(data['DFT']['torque_meV'],float); assert ref.ndim==2 and ref.shape[1]==2 and len(ref)>0
 for n,v in data.items():
  if 'torque_meV' in v:
   a=np.asarray(v['torque_meV'],float); assert a.shape==ref.shape and np.isfinite(a).all(),n
   assert v['k']==12 and v['selected_h']==.005,n
   assert v['atoms']==data['DFT']['atoms'],n
 for n in ['DFT','model']: assert data[n]['original_max_difference_meV']<1e-10
 h=data['H-errors']; assert set(h['components'])==set(CAT)
 assert all(np.isfinite(h['components'][c]['H_component_MAE_meV']) for c in CAT)
 assert all(np.isfinite(v) for v in h['MAE_meV'].values())
 return dict(model=model,structure=sid,files={str(r/(n+'.json')):sha(r/(n+'.json')) for n in names},validated=True)
def audit(roots):
 expected={}
 for r in roots:
  for path,digest in load(r/'sha256-before.json').items():
   assert path not in expected or expected[path]==digest,('conflicting source',path)
   expected[path]=digest
 actual={p:sha(p) for p in expected}; changed=[p for p in expected if expected[p]!=actual[p]]
 save(C/'scope-b-source-audit.json',dict(expected=expected,actual=actual,changed=changed,all_unchanged=not changed))
 assert not changed,changed
 return len(expected)
