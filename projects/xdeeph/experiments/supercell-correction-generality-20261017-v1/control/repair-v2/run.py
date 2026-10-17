"""Bounded-memory continuation: one shape group or one mixed batch, one decoded H at a time."""
import os,sys,importlib.util,ast,inspect,gc,ctypes,threading,time,traceback,csv,json,zipfile,shutil
from pathlib import Path
F=Path(__file__).resolve().parent;C=F.parent;E=C.parent;sys.path.insert(0,str(C))
spec=importlib.util.spec_from_file_location('original_workflow',C/'workflow.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
import numpy as np,psutil

def release():
 gc.collect()
 try:ctypes.CDLL('libc.so.6').malloc_trim(0)
 except (OSError,AttributeError):pass
class Monitor:
 def __init__(self,dest):
  self.dest=dest;self.last_saved=0;self.peak=0;self.parent_peak=0;self.stop=threading.Event();self.thread=threading.Thread(target=self.loop,daemon=True);self.thread.start()
 def loop(self):
  while not self.stop.wait(.25):
   parent=psutil.Process();total=0
   try:self.parent_peak=max(self.parent_peak,parent.memory_info().rss)
   except psutil.Error:pass
   for p in [parent]+parent.children(recursive=True):
    try:total+=p.memory_info().rss
    except psutil.Error:pass
   self.peak=max(self.peak,total)
   if time.time()-self.last_saved>10:
    old.save(self.dest/'memory-live.json',dict(timestamp=time.time(),current_process_tree_RSS_bytes=total,peak_process_tree_RSS_bytes=self.peak,peak_parent_RSS_bytes=self.parent_peak));self.last_saved=time.time()
 def close(self):self.stop.set();self.thread.join()
# Preserve original inference, controlled-order sampler, postprocessing and raw receipts.
# Replace only the eager dictionary of 80 decoded Hamiltonians with a streaming consumer.
source=inspect.getsource(old.Task.infer);source=__import__('textwrap').dedent(source)
source=source.replace("if tag!='train-calibration':out[sid]=w.read_blocks(graph,i,p)[:4]", "self.consume(tag,graph,i,p,sid,calls)")
assert 'out[sid]=w.read_blocks' not in source
# Include new code in hashes without changing originals used by live jobs.
class Task(old.Task):
 def __init__(self,m,phase):
  super().__init__(m,phase);self.monitor=Monitor(self.dest);self.gold=self.scratch/'gold';self.gold.mkdir();self.current={};self.newrows=[];self.stage=None
  self.repair_before={str(p):old.sha(p) for p in F.glob('*.py')};old.save(self.dest/'repair-sha256-before.json',self.repair_before)
 def consume(self,tag,graph,index,p,sid,calls):
  value=old.w.read_blocks(graph,index,p)[:4];blocks,keys,label,valid=value;stats=old.w.hstats(*value)
  if self.stage=='formal':
   np.savez(self.gold/(sid+'.npz'),**{f'b{j}':b for j,b in enumerate(blocks)});old.save(self.gold/(sid+'.json'),stats)
  else:
   base,shape=sid.split('__');mapping=self.current[sid]['mapping'];origin=self.current[sid]['origin'];bi=self.current[sid]['index'];det=round(np.linalg.det(old.SHAPES[shape]))
   with np.load(self.gold/(base+'.npz')) as z:reference=[z[f'b{j}'] for j in range(len(z.files))]
   rel=old.w.relative(blocks,reference,mapping);baseline=json.loads((self.gold/(base+'.json')).read_text());change=abs(stats['hopping_MAE_u_eV']/baseline['hopping_MAE_u_eV']-1)
   call=next(c for c in calls if sid in c['structure_ids']);first=None
   for layer in call['layers']:
    bl=next(l for l in origin['layers'] if l['path']==layer['path'])
    for sec in 'EO':
     q=layer['sectors'][sec];expected=bl['sectors'][sec]['Qreal'];got=q['per_structure_Qreal'][bi]/det;dev=abs(got-expected)/max(abs(expected),1e-280)
     if first is None and dev>1e-8:first=dict(path=layer['path'],sector=sec,Qreal_relative_deviation=dev)
   row=dict(model=self.m['id'],material=self.m['material'],structure_id=base,shape=shape,reference_source=self.stage['source'],batch=self.stage['batch'],H_relative_Frobenius=rel,hopping_relative_MAE_change=change,passed=rel<=1e-8 and change<.01,actual_batch_ids=json.dumps(call['structure_ids']),first_Qreal_deviation=json.dumps(first),**stats)
   self.newrows.append(row);old.w.csvout(self.dest/'rows.csv',self.newrows)
   del reference
  del blocks,keys,label,valid,value;release()
 def close(self,ok,error=None):
  self.monitor.close();extra=dict(peak_process_tree_RSS_bytes=self.monitor.peak,peak_parent_RSS_bytes=self.monitor.parent_peak,completed_new_rows=len(self.newrows),repair_sha256_unchanged=self.repair_before=={str(p):old.sha(p) for p in F.glob('*.py')})
  # All statistical consumers have flushed before original cleanup.
  super().close(ok,error);p=self.dest/'completion.json';r=json.loads(p.read_text());r.update(extra);old.save(p,r)
ns=dict(old.__dict__);exec(compile(source,str(F/'streaming-infer'),'exec'),ns);Task.infer=ns['infer']

def rowkey(r):return tuple(str(r[k]) for k in ['model','structure_id','shape','reference_source','batch'])
def oldrows(m):
 p=E/'full'/m['id']/'rows.csv';return list(csv.DictReader(p.open())) if p.exists() else []
def plans(m):
 ids=m['validation_ids'];out=[]
 for source in 'abc':
  for batch in ['bs1','k2','k4','k8']:
   k=1 if batch=='bs1' else int(batch[1:])
   for shape in old.SHAPES:
    for j in range(0,len(ids),8):out.append(dict(source=source,batch=batch,items=[(sid,shape) for sid in ids[j:j+8]],k=k))
  for rotation in range(5):
   items=[(sid,list(old.SHAPES)[(j+rotation)%5]) for j,sid in enumerate(ids)]
   for j in range(0,len(items),8):out.append(dict(source=source,batch='mixed-size-k8',items=items[j:j+8],k=8))
 return out

def run(index,phase):
 m=old.MODELS[index];t=Task(m,phase)
 try:
  previous=oldrows(m);done={rowkey(r) for r in previous};old.save(t.dest/'reused-rows.json',previous)
  calibration=E/'full'/m['id'];own=json.loads((calibration/'own-reference.json').read_text());train=json.loads((calibration/'training-reference.json').read_text());refs={'a':own['reference'],**{k:{sid:r for sid in m['validation_ids']} for k,r in train['means'].items()}}
  # Verify persisted reference sources against their pre-run manifest, without recalibration.
  manifest=json.loads((calibration/'sha256-before.json').read_text());assert all(old.sha(path)==digest for path,digest in manifest.items()),'reference provenance SHA256 changed'
  assert set(train['train_ids'])==set(m['train_ids']) and not set(m['train_ids'])&set(m['validation_ids'])
  with zipfile.ZipFile(m['graph']) as z:
   ids=list(map(str,old.w.rd(z,'__info__:all_structure_id')));meta=old.w.metadata(z)
   # Compact native inputs only; expanded inputs are bounded by one shape group.
   bases={sid:old.w.payload(z,ids.index(sid)) for sid in m['validation_ids']}
  todo=plans(m)
  if phase=='memory-pilot':
   todo=[dict(source='a',batch='k8',items=[(sid,'d33') for sid in m['validation_ids'][:8]],k=8),dict(source='a',batch='k2',items=[(sid,'d21') for sid in m['validation_ids'][:2]],k=2)]
  else:
   todo=[p for p in todo if any((m['id'],sid,shape,p['source'],p['batch']) not in done for sid,shape in p['items'])]
  needed=set(sid for p in todo for sid,shape in p['items']);t.stage='formal'
  if needed:
   ordered=sorted(needed);t.infer('gold-native',[bases[sid] for sid in ordered],meta,[[i] for i in range(len(ordered))],'normal');release()
  for pi,plan in enumerate(todo):
   records=[];t.current={};t.stage=plan
   for sid,shape in plan['items']:
    a,mapping=old.tiled(bases[sid],old.SHAPES[shape]);key=sid+'__'+shape;a['structure_id']=np.array(key);t.current[key]=dict(mapping=mapping,index=len(records),origin=own['calls'][m['validation_ids'].index(sid)]);records.append(a)
   batches=[list(range(j,min(j+plan['k'],len(records)))) for j in range(0,len(records),plan['k'])];ref=old.refs_for(records,refs[plan['source']]);be=[old.nononsite(bases[sid]) for sid,shape in plan['items']]
   tag=f'{pi:03}-'+plan['source']+'-'+plan['batch'];t.infer(tag,records,meta,batches,'supercell',ref,be,m['validation_ids'][0],capacity=plan['k'])
   # No decoded result dictionary survives an invocation; release expanded graph before next one.
   del records,a,mapping,ref,be;t.current={};release()
  if phase=='memory-pilot':
   checks=[];bykey={rowkey(r):r for r in previous}
   for r in t.newrows:
    prior=bykey.get(rowkey(r))
    if prior:
     dr=abs(r['H_relative_Frobenius']-float(prior['H_relative_Frobenius']));dm=abs(r['hopping_MAE_u_eV']-float(prior['hopping_MAE_u_eV']))*1e-6;checks.append(dict(key=rowkey(r),H_relative_difference_delta=dr,hopping_delta_eV=dm,passed=dr<=1e-12 and dm<=1e-12))
   assert checks and all(r['passed'] for r in checks),checks;old.save(t.dest/'equivalence.json',checks)
   assert t.monitor.peak<100*2**30,('memory budget exceeded',t.monitor.peak)
  t.close(True)
 except BaseException as ex:
  old.save(t.dest/'failure.json',dict(error=repr(ex),traceback=traceback.format_exc()));t.close(False,repr(ex));raise
if __name__=='__main__':run(int(sys.argv[2]),sys.argv[1])
