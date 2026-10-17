import sys,importlib.util,zipfile,json,numpy as np
from pathlib import Path
F=Path(__file__).resolve().parent;C=F.parent;sys.path.insert(0,str(C));s=importlib.util.spec_from_file_location('generality',C/'workflow.py');w=importlib.util.module_from_spec(s);s.loader.exec_module(w);m=w.MODELS[0];t=w.Task(m,'batch-preflight')
try:
 selected=m['validation_ids'][:8]
 with zipfile.ZipFile(m['graph']) as z:
  ids=list(map(str,w.w.rd(z,'__info__:all_structure_id')));meta=w.w.metadata(z);bases={sid:w.w.payload(z,ids.index(sid)) for sid in selected}
 native,_=t.infer('formal-eight',list(bases.values()),meta,[[i] for i in range(8)],'normal');own=json.loads((w.E/'full'/m['id']/'own-reference.json').read_text())['reference'];records=[];mapping={};shape_names=list(w.SHAPES)
 for i,sid in enumerate(selected):
  shape=shape_names[i%5];a,refs=w.tiled(bases[sid],w.SHAPES[shape]);a['structure_id']=np.array(sid+'__'+shape);records.append(a);mapping[str(a['structure_id'])]=refs
 # Deliberately nonmonotonic indices verify heterogeneous batches are accepted in supplied order.
 pred,calls=t.infer('mixed-eight',records,meta,[[7,0,6,1,5,2,4,3]],'supercell',w.refs_for(records,own),[w.nononsite(bases[sid]) for sid in selected],capacity=8);rows=[]
 for a in records:
  key=str(a['structure_id']);sid,shape=key.split('__');r=w.w.relative(pred[key][0],native[sid][0],mapping[key]);rows.append(dict(structure_id=sid,shape=shape,H_relative_Frobenius=r,**w.w.hstats(*pred[key])))
 w.save(t.dest/'result.json',dict(engine_passed=True,rows=rows,calls=calls));t.close(True)
except BaseException as ex:
 import traceback
 w.save(t.dest/'failure.json',dict(error=repr(ex),traceback=traceback.format_exc()));t.close(False,repr(ex));raise
