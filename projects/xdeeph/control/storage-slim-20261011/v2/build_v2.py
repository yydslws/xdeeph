from pathlib import Path
import json,hashlib,shutil
B=Path(__file__).resolve().parent;OLD=B.parent
names=['storage_slim.py','checkpoint_ni_aggregate.py']+[p.name for p in OLD.glob('*-slim.py')]+['checkpoint-point-slim.sh']
for name in names:shutil.copy2(OLD/name,B/name)
# Protect the same pilot dependencies and all previous pilot results before any execution.
paths=set(json.loads((OLD/'preservation-check.json').read_text())['before'])
paths.update(str(p) for p in (OLD/'pilot').rglob('*') if p.is_file())
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for x in iter(lambda:f.read(8*2**20),b''):h.update(x)
 return h.hexdigest()
before={p:sha(p) for p in sorted(paths)}
(B/'preservation-check.json').write_text(json.dumps(dict(status='start',before=before),indent=2)+'\n')
p=B/'storage_slim.py';s=p.read_text();s=s.replace('import os,json,','import sys,argparse,math,os,json,')
s=s.replace("CACHE=BASE/'shared-jax-cache'", "CACHE=Path(os.environ.get('STORAGE_SLIM_CACHE',str(BASE.parent/'shared-jax-cache')))")
s=s.replace('peak_bytes=12*2**30):','peak_bytes=12*2**30,model_id=None):')
s=s.replace('  self.id=task_id;', "  self.policy=POLICY.copy();self.model_id=model_id or task_id\n  self.id=task_id;")
s=s.replace("  parent=Path('/tmp') if local_ok else BASE/'scratch'", "  if not local_ok:raise RuntimeError('Node-local disk insufficient or unsupported; refusing /share raw fallback')\n  parent=Path('/tmp')")
s=s.replace("raw=[],compact=[])","raw=[],compact=[],storage_policy=self.policy,model_id=self.model_id)")
s=s.replace('  CACHE.mkdir(exist_ok=True)', "  # Reuse read-only existing cache; newly compiled cache stays on task scratch.\n  local_cache=self.scratch/'jax-cache';local_cache.mkdir(exist_ok=True)\n  self.receipt['effective_cache_dir']=str(local_cache)")
s=s.replace("'JAX_COMPILATION_CACHE_DIR':str(CACHE)","'JAX_COMPILATION_CACHE_DIR':str(local_cache)")
s=s.replace("(inputs/'.jax_jit_cache').symlink_to(CACHE,target_is_directory=True)","(inputs/'.jax_jit_cache').mkdir()")
s=s.replace('  from evaluation.smoothness.score import npy,partitions,masked,unpack', "  if not self.selected('compact',sid):return None\n  from evaluation.smoothness.score import npy,partitions,masked,unpack")
s=s.replace(' def audit(self,sid,reason):\n'," def selected(self,mode,sid):\n  return self.policy['mode']==mode and self.model_id in self.policy['models'] and str(sid) in self.policy['structures']\n def audit(self,sid,reason='explicit submitter selection'):\n  if not self.selected('audit',sid):return\n")
s=s.replace("  self.receipt['audit_files']=files", "  assert files,'Selected audit structure has no raw files'\n  self.receipt['audit_files']=[dict(path=p,bytes=Path(p).stat().st_size,sha256=sha(p)) for p in files]")
s=s.replace("  self.receipt['statistics']=[", "  for p in stats:validate_statistics(p)\n  self.receipt['statistics']=[")
s=s.replace("  assert self.receipt['compact'],'no compact archive: refuse cleanup'", "  for item in self.receipt['compact']+self.receipt.get('audit_files',[]):\n   p=Path(item['path']);assert p.stat().st_size==item['bytes']>0 and sha(p)==item['sha256']\n  assert self.receipt.get('model') and self.receipt.get('configuration') and self.receipt.get('manifest') and self.receipt.get('graph') and self.receipt.get('runtime') and self.receipt['raw'],'Incomplete receipt: refuse cleanup'\n  for item in self.receipt['raw']:assert item['bytes']>0 and len(item['sha256'])==64\n  # Require every requested structure present in this task to have its selected archive.\n  present={r.get('source_id',r.get('structure_id',r['state_id'])) for r in self.receipt['manifest']['records']}\n  for sid in present:\n   if self.selected('compact',sid):assert any(x['structure_id']==sid for x in self.receipt['compact'])\n   if self.selected('audit',sid):assert self.receipt.get('audit_structure')==sid and self.receipt.get('audit_files')")
s=s[:s.index('\ndef audit_sid(')]+'''

def audit_sid(material,available,model=None):
 # No automatic audit selection. Entry loops call audit only for an explicit structure.
 return next((s for s in POLICY['structures'] if s in available),None),'explicit submitter selection'

def validate_statistics(path):
 assert path.stat().st_size>0,('empty statistics',str(path))
 def finite(v):
  if isinstance(v,dict):
   for x in v.values():finite(x)
  elif isinstance(v,(list,tuple)):
   for x in v:finite(x)
  elif isinstance(v,(int,float)) and not isinstance(v,bool):assert math.isfinite(v),('nonfinite',str(path))
 if path.suffix=='.csv':
  rows=list(csv.DictReader(path.open()));assert rows,('empty CSV',str(path))
  for row in rows:
   for v in row.values():
    try:n=float(v)
    except (ValueError,TypeError):continue
    assert math.isfinite(n),('nonfinite CSV',str(path))
 elif path.suffix=='.json':finite(json.loads(path.read_text()))
 elif path.suffix in {'.npz','.npy'}:
  a=np.load(path,allow_pickle=False)
  arrays=[a[k] for k in a.files] if isinstance(a,np.lib.npyio.NpzFile) else [a]
  for x in arrays:
   if np.issubdtype(x.dtype,np.number):assert x.size and np.isfinite(x).all()
  if hasattr(a,'close'):a.close()

POLICY=dict(mode='stats-only',models=[],structures=[])
def storage_args(args=None):
 parser=argparse.ArgumentParser(add_help=False)
 parser.add_argument('--storage-mode',choices=['stats-only','compact','audit'],default='stats-only')
 parser.add_argument('--storage-models',nargs='+',default=[])
 parser.add_argument('--storage-structures',nargs='+',default=[])
 parser.add_argument('--confirm-over-20gib',action='store_true')
 ns,remaining=parser.parse_known_args(sys.argv[1:] if args is None else args)
 for v in ns.storage_models+ns.storage_structures:
  if v.lower() in {'all','全部'} or any(c in v for c in '*?[]'):parser.error('Explicit model and structure IDs required; wildcards forbidden')
 if ns.storage_mode!='stats-only' and (not ns.storage_models or not ns.storage_structures):parser.error('compact/audit require both explicit model and structure lists')
 if ns.storage_mode=='stats-only' and (ns.storage_models or ns.storage_structures):parser.error('stats-only does not accept archive selections')
 if ns.storage_mode=='audit' and (len(ns.storage_models)!=1 or len(ns.storage_structures)!=1):parser.error('audit requires exactly one model and one structure per experiment')
 POLICY.update(mode=ns.storage_mode,models=ns.storage_models,structures=ns.storage_structures)
 if args is None:sys.argv[1:]=remaining
 return ns,remaining
'''
p.write_text(s)
for p in B.glob('*-slim.py'):
 s=p.read_text()
 if 'from storage_slim import' in s:
  s=s.replace('from storage_slim import ', 'from storage_slim import storage_args,')
  # CLI options stripped before positional parsing; imported API retains policy set by runner.
  s += '\n'
  s=s.replace("if __name__=='__main__':", "if __name__=='__main__':\n storage_args();")
  s=s.replace("t.audit(audit,reason)","t.audit(audit,reason) if audit is not None else None")
  if p.name=='wide-slim.py':
   s=s.replace("dest) as t:","dest,model_id=entry['model']) as t:")
  elif p.name=='checkpoint-task-slim.py':s=s.replace("peak_bytes=16*2**30)","peak_bytes=16*2**30,model_id=p['label'])")
  elif p.name=='mechanism-slim.py':
   s=s.replace("peak_bytes=14*2**30)","peak_bytes=14*2**30,model_id=m['id'])")
   # Bind all generated mechanism artifacts to v2, while source plans remain read-only.
   s=s.replace("M=O/'mechanism'", "SOURCE_O=O;O=B/'mechanism-source';M=SOURCE_O/'mechanism'")
   # Only task is exposed; it reads existing inputs and plans.
   s=s.replace("t.audit(audit,reason) if audit is not None else None;t.finish()", "t.audit(audit,reason) if audit is not None else None;t.receipt['manifest']=dict(path=str(M/'first-order-inputs.json'),sha256=sha(M/'first-order-inputs.json'),records=records);t.finish()")
  elif p.name=='formal-infer-slim.py':s=s.replace("/model_id) as t:","/model_id,model_id=model_id) as t:")
  elif p.name=='bs1-remeasure-slim.py':
   s=s.replace('R=B.parents[1]','R=Path(\'/share/lws/projects/xdeeph\')')
   s=s.replace("peak_bytes=20*2**30)","peak_bytes=20*2**30,model_id=job['model_key'])")
 # Per-entry submission instructions, including forwarding wrappers.
 s='''# Submit through v2/submit.py (whole-experiment estimate and 20 GiB gate).
# Default: --storage-mode stats-only. Compact: --storage-mode compact
# --storage-models MODEL_ID [MODEL_ID ...] --storage-structures SID [SID ...].
# Audit: --storage-mode audit --storage-models ONE_MODEL --storage-structures ONE_SID.
# Options follow positional arguments. No automatic per-model audit is kept.
'''+s
 p.write_text(s)
p=B/'checkpoint-point-slim.sh';s=p.read_text().replace('storage-slim-20261011/checkpoint','storage-slim-20261011/v2/checkpoint');s=s.replace('"${SLURM_ARRAY_TASK_ID:?set point index}"','"${SLURM_ARRAY_TASK_ID:?set point index}" "$@"');s+='\n# Submit through v2/submit.py; storage flags are forwarded as explicit arguments.\n';p.write_text(s)
