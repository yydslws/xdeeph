import os,sys,importlib.util,json,zipfile,shutil,hashlib,re,subprocess
from pathlib import Path
import numpy as np
F=Path(__file__).resolve().parent;C=F.parents[1];E=C.parent;sys.path.insert(0,str(C))
spec=importlib.util.spec_from_file_location('generality',C/'workflow.py');w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)
m=w.MODELS[0];t=w.Task(m,'layer-diagnostic-v2');tails=['99','92','95','89'];results=[];captured={};command_run=subprocess.run
# Retain compact norm tensors temporarily until exact differences have been persisted.
def run(*args,**kw):
 if args and isinstance(args[0],list) and str(C/'infer_runner.py') in args[0]:
  cmd=list(args[0]);cmd[cmd.index(str(C/'infer_runner.py'))]=str(F/'diagnostic_runner_v2.py');return command_run(cmd,**kw)
 return command_run(*args,**kw)
subprocess.run=run
original_rmtree=shutil.rmtree
def keep_tensors(path,*args,**kw):
 path=Path(path)
 if path.parent==t.scratch and path.name[:3].isdigit():
  captured[path.name.split('-',1)[1]]=path
  # Output H has already been hashed, decoded and logged by Task.infer.
  for part in ['outputs','inputs']:
   if (path/part).exists():original_rmtree(path/part)
 else:original_rmtree(path,*args,**kw)
shutil.rmtree=keep_tensors
try:
 with zipfile.ZipFile(m['graph']) as z:
  ids=list(map(str,w.w.rd(z,'__info__:all_structure_id')));meta=w.w.metadata(z);records=[w.w.payload(z,ids.index(sid)) for sid in tails]
 own=json.loads((E/'full'/m['id']/'own-reference.json').read_text())['reference'];means=json.loads((E/'full'/m['id']/'training-reference.json').read_text())['means'];reference={'a':own,**{k:{sid:v for sid in tails} for k,v in means.items()}}
 _,baseline=t.infer('tensor-baseline',records,meta,[[i] for i in range(4)],'observe');bd=captured['tensor-baseline'];inventory=json.loads((bd/'inventory.json').read_text());groups={}
 for layer in inventory:
  chunks={s:[] for s in 'EO'};off=0
  for mul,l,s in re.findall(r'(\d+)x(\d+)[eo]([EO])',layer['irreps']):
   width=int(mul)*(2*int(l)+1);chunks[s].extend(range(off,off+width));off+=width
  groups[layer['path']]=chunks
 for name,mode in [('legacy','legacy'),('a','supercell'),('b','supercell'),('c','supercell')]:
  refs=w.refs_for(records,reference['a' if name=='legacy' else name]);_,calls=t.infer('tensor-'+name,records,meta,[list(range(4))],mode,refs,[w.nononsite(a) for a in records],capacity=8);d=captured['tensor-'+name]
  batch=np.load(d/'tensor-batch-0.npz');labels=batch['global_edges_batch'][batch['edge_sort_index']][:-len(batch['x'])];edgeattrs=batch['edge_attr'][batch['edge_sort_index']][:-len(batch['x'])]
  for j,sid in enumerate(tails):
   base=np.load(bd/f'tensor-batch-{j}.npz');blabels=base['global_edges_batch'][base['edge_sort_index']][:-len(base['x'])];battrs=base['edge_attr'][base['edge_sort_index']][:-len(base['x'])];assert np.max(abs(edgeattrs[labels==j]-battrs[blabels>=0]))<1e-10,'physical edge ordering mismatch'
   for slot,layer in enumerate(calls[0]['layers']):
    path=layer['path'];bslot=next(i for i,l in enumerate(baseline[j]['layers']) if l['path']==path)
    for side in ['input','output']:
     a=np.load(d/f'tensor-0-{slot}-{side}.npy')[labels==j];b=np.load(bd/f'tensor-{j}-{bslot}-{side}.npy')[blabels>=0]
     for sector,columns in groups[path].items():
      aa=a[:,columns];bb=b[:,columns];num=float(np.linalg.norm(aa-bb));den=float(np.linalg.norm(bb));relative=num/max(den,1e-280);results.append(dict(reference_source=name,structure_id=sid,layer=path,layer_order=slot,side=side,sector=sector,relative_Frobenius=relative,max_abs=float(abs(aa-bb).max()),real_edges=int(np.sum(labels==j)),padding_edges=int(np.sum(labels<0)),passed_1e8=relative<=1e-8))
  w.w.csvout(t.dest/'tail-tensor-diff.csv',results)
  original_rmtree(d)
 original_rmtree(bd);shutil.rmtree=original_rmtree;t.close(True)
except BaseException as ex:
 import traceback
 w.save(t.dest/'failure.json',dict(error=repr(ex),traceback=traceback.format_exc()));shutil.rmtree=original_rmtree;t.close(False,repr(ex));raise
finally:
 subprocess.run=command_run;shutil.rmtree=original_rmtree
