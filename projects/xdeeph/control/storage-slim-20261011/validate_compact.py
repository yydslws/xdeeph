"""Read retained audit HDF5; validate canonical data and original locality layers."""
import os,sys,json,csv,zipfile,importlib.util,ast
from pathlib import Path
from collections import deque
os.environ.update(PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',JAX_PLATFORMS='cpu',CUDA_VISIBLE_DEVICES='')
B=Path(__file__).resolve().parent;R=B.parents[1];sys.path[:0]=[str(B),str(R/'code')]
import numpy as np
from storage_slim import Task,save,sha,protect,write
from evaluation.smoothness import score
from evaluation.smoothness.metrics import taylor_residual
from evaluation.a3_fp64 import output_index
spec=importlib.util.spec_from_file_location('old_locality_fit',R/'experiments/fp64-mechanism-20261009/analyze.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
old.output_index=lambda directory,expected=None:{p.parent.name:p for p in (Path(directory)/'outputs').rglob('hamiltonian_pred.h5')}
# Extract the original geometry function alone; do not execute its experiment's top-level writes.
src=(R/'experiments/dtr-locality-20261010-v1/analyze.py').read_text();tree=ast.parse(src);node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='geometry');env=dict(np=np,old=old,zipfile=zipfile,npy=old.npy,deque=deque);exec(compile(ast.Module(body=[node],type_ignores=[]),'<original geometry>','exec'),env);geometry=env['geometry']
plan=json.loads((R/'control/a3-fp64-20261009/a3-plan.json').read_text())['models'];layers=json.loads((R/'experiments/dtr-locality-20261010-v1/layer-definitions.json').read_text());ref=list(csv.DictReader((R/'experiments/dtr-locality-20261010-v1/layers-directions.csv').open()))
files=[R/'HANDOFF.md',R/'control/a3-fp64-20261009/a3-plan.json',R/'experiments/dtr-locality-20261010-v1/analyze.py',R/'experiments/dtr-locality-20261010-v1/layer-definitions.json',R/'experiments/dtr-locality-20261010-v1/layers-directions.csv'];items=[]
for mat in ['CrI3','NiBr2']:
 item=next(x for x in plan if x['material']==mat);mp=Path(item['out'])/'manifest.json';m=json.loads(mp.read_text());m['material']=mat;graph=Path(m['combined_graph']);job=Path(item['out'])/'jobs'/item['run_id']/'combined';m['job_dir']=str(job);pred={p.parent.name:p for p in (job/'outputs').rglob('hamiltonian_pred.h5')}
 sid=next(s['structure_id'] for s in m['structures'] if all(r['state_id'] in pred for r in m['combined_records'] if r['source_id']==s['structure_id']))
 rec=[r for r in m['combined_records'] if r['source_id']==sid];files.extend([mp,graph,*[pred[r['state_id']] for r in rec]]);items.append((item,m,sid,pred,graph,mp))
before=protect(files);save(B/'compact-preservation.json',dict(before=before));comparisons=[];sizes=[]
for item,m,sid,pred,graph,mp in items:
 mat=item['material']
 with Task('validate-'+mat,B/'compact-validation'/(mat+'-v3')) as t:
  t.hashes.update(before);p=t.compact(graph,m['combined_records'],sid,pred)
  a=np.load(p,allow_pickle=False);records=json.loads(str(a['records_json']));ix={r['state_id']:i for i,r in enumerate(records)};data=a['data'];shape=a['shape_mask'];valid=shape&a['mask'];can=a['canonical']
  # Packed/padded extraction ordering is tested per state before any fitted quantity.
  for r in records:assert np.array_equal(data[ix[r['state_id']]],score.masked(score.unpack(pred[r['state_id']],shape,a['edge_key']),valid,can))
  zero=[r for r in records if r['profile']=='zero'];center=data[ix[zero[0]['state_id']]]
  parts,hops,real,edgeid,packedvalid=geometry(m,sid);cuts=layers[mat]['real_boundaries_A'];element_edges=a['element_edge_index'];raws=old.load(m,sid)
  for direction,v,steps,_,_,where in raws:
   selected=sorted([r for r in records if r.get('direction')==direction],key=lambda r:(float(r['absolute_step']),int(r['sign'])))
   y=np.stack([data[ix[r['state_id']]] for r in selected]);compact_delta=y-center;raw_delta=v[:,where['full_canonical']];assert np.array_equal(raw_delta,compact_delta)
   res_full,_,_=old.fit(v,steps);res_small,_,_=old.fit(compact_delta,steps)
   raw_samples=np.stack([score.masked(score.unpack(pred[r['state_id']],shape,a['edge_key']),valid,can) for r in selected]);old_metrics=taylor_residual(center,raw_samples,steps);new_metrics=taylor_residual(center,y,steps);assert old_metrics==new_metrics
   for k,x,yv in zip(['DTR','residual_norm','response_norm'],old_metrics,new_metrics):comparisons.append(dict(material=mat,structure=sid,direction=direction,scheme='full',layer='canonical',field=k,raw=float(x),compact=float(yv),difference=abs(float(x)-float(yv)),bitwise=x==yv))
   masks={('hop',str(h) if h<4 else '>=4'):parts['hopping']&(np.minimum(hops,4)==h) for h in layers[mat]['hop_nonempty_bins']}
   rb=np.searchsorted(cuts,real,side='right');masks.update({('real',str(h)):parts['hopping']&(rb==h) for h in range(len(cuts)+1)});masks.update({(s,'onsite'):parts['onsite'] for s in ['hop','real']})
   for (scheme,layer),mask in masks.items():
    raw_ix=np.flatnonzero(packedvalid&mask[edgeid]);small_ix=np.flatnonzero(mask[element_edges]);x=float(np.linalg.norm(res_full[:,raw_ix]))**2;yv=float(np.linalg.norm(res_small[:,small_ix]))**2;err=abs(x-yv);assert err<=1e-15,(mat,scheme,layer,err)
    old_csv=next((r for r in ref if r['dataset']=='audit' and r['material']==mat and r['run_id']==item['run_id'] and r['structure_id']==sid and r['direction']==direction and r['distance']==scheme and r['layer']==layer),None)
    if old_csv:assert abs(float(old_csv['R_squared'])-yv)<=1e-15
    comparisons.append(dict(material=mat,structure=sid,direction=direction,scheme=scheme,layer=layer,field='R_squared',raw=x,compact=yv,difference=err,bitwise=x==yv))
  row=t.receipt['compact'][0];sizes.append(dict(material=mat,model=item['run_id'],structure=sid,states=row['states'],raw_hdf5_bytes=row['raw_prediction_bytes'],compact_bytes=row['bytes'],ratio=row['bytes']/row['raw_prediction_bytes']))
  write(t.dest/'validation.csv',[r for r in comparisons if r['material']==mat]);t.receipt['existing_read_only_raw']=[dict(path=str(pred[r['state_id']]),sha256=sha(pred[r['state_id']])) for r in records];t.finish();a.close()
write(B/'compact-validation.csv',comparisons);write(B/'compact-size-ratios.csv',sizes);after=protect(before);assert before==after;save(B/'compact-preservation.json',dict(before=before,after=after,all_unchanged=True));save(B/'compact-validation.json',dict(done=True,states_bitwise=True,DTR_bitwise=True,layer_R_squared_max_difference=max(r['difference'] for r in comparisons),comparisons=len(comparisons),sizes=sizes))
print(json.dumps(dict(comparisons=len(comparisons),sizes=sizes),indent=2),flush=True)
