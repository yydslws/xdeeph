# Submit through v2/submit.py (whole-experiment estimate and 20 GiB gate).
# Default: --storage-mode stats-only. Compact: --storage-mode compact
# --storage-models MODEL_ID [MODEL_ID ...] --storage-structures SID [SID ...].
# Audit: --storage-mode audit --storage-models ONE_MODEL --storage-structures ONE_SID.
# Options follow positional arguments. No automatic per-model audit is kept.
"""New version for se-taylor-wide, basis followup and seed-variance wide tasks."""
import os,sys,json,tomllib,itertools,zipfile,importlib.util
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
R=Path('/share/lws/projects/xdeeph');B=Path(__file__).resolve().parent
sys.path[:0]=[str(B),str(R/'code')]
import numpy as np
from storage_slim import storage_args,Task,sha,save,write,protect,audit_sid
s=importlib.util.spec_from_file_location('wide_metrics',R/'control/dtr-seed-variance-20261010-v1/wide.py');w=importlib.util.module_from_spec(s);s.loader.exec_module(w)
read=w.read

def resolve(protocol,material,index):
 if protocol=='se':
  out=R/'results/summaries/se-taylor-wide-v1';entry=read(out/'tasks.json')[index];m=next(m for m in read(out/'models-plan.json') if m['id']==entry['model']);source=Path(m['model']);epoch=m['epoch'];mode='best'
 elif protocol=='basis':
  out=R/'results/summaries/basis-seeds-followup-20261010-v1';entry=read(out/material/'tasks.json')[index];plan=Path(os.environ.get('BASIS_MODELS_PLAN',out/'models-plan.json'));m=next(m for m in read(plan) if m['id']==entry['model'])
  if 'source_model' in m:source=Path(m['source_model'])
  else:
   completed=read(Path(m['training_directory'])/'completion.json');assert completed['done'];source=Path(completed['output'])/'model'
  mode=m['kind'];epoch=m['epoch'];epoch=epoch if epoch is not None else int(next((source/f'params/{mode}.pytree').glob('epoch_*')).name[6:])
 elif protocol=='seed':
  out=R/'results/CrI3/dtr-seed-variance-20261010-v1/wide-pilot';entry=read(out/'job-plan.json')[index];cfg=tomllib.loads(Path(entry['config']).read_text());source=Path(cfg['model']['model_dir']);epoch=cfg['model']['load_model_epoch'];mode=cfg['model']['load_model_type'];entry['model']=f'CrI3-G160-short-seed{entry["seed"]}'
 else:raise ValueError(protocol)
 return entry,source,epoch,mode,out

def run(protocol,material,index,dest=None):
 entry,source,epoch,mode,out=resolve(protocol,material,index);info=read(entry['manifest']);sid=entry['structure_id']
 dest=Path(dest or B/'new-results'/f'{protocol}-{entry["model"]}-{sid}')
 with Task(f'{protocol}-{entry["model"]}-{sid}',dest,model_id=entry['model']) as t:
  t.hashes.update(protect([R/'HANDOFF.md',entry['manifest']]))
  graph=Path(info['graph'])
  if not graph.exists():
   p=R/'control/basis-seeds-followup-20261010-v1/nibr2_full_inputs.py';spec=importlib.util.spec_from_file_location('ni_generator',p);gen=importlib.util.module_from_spec(spec);spec.loader.exec_module(gen);gen.OUT=t.scratch/'generated'
   graphsource=Path(info['source_graph']);t.hashes.update(protect([graphsource,p]));built=gen.build_graph((sid,info['source_graph_index'],1.,graphsource,[]));assert built['records']==info['records'] and built['source_array_hashes']==info['source_array_hashes'];graph=Path(built['graph']);save(t.scratch/'generated-input-manifest.json',built);t.receipt['generated_input_manifest']=built
  model=t.model(source,epoch,mode,target_mode='best',ensure_vr_focus=protocol=='basis')
  template=Path(entry['directory'])/'config.toml'
  if not template.exists():
   template=R/'results/CrI3/se-taylor-v1-fp64-x64in/capacity-scan-gaussian-n160/job/config.toml' if material=='CrI3' else R/'results/NiBr2/energy-population-20261009-v1/models/capacity-scan-gaussian-n96/config.toml'
  t.hashes.update(protect([template]));cfg=tomllib.loads(template.read_text());cfg['model'].update(model_dir=str(model),load_model_epoch=epoch,load_model_type='best');cfg['system']['random_seed']=entry['seed']
  pred=t.infer(cfg,graph);assert set(pred)=={r['state_id'] for r in info['records']}
  with zipfile.ZipFile(graph) as z:
   ei,ea,ek,shape,mask=[w.npy(z,f'0:{f}.npy') for f in ['edge_index','edge_attr','edge_key','shape_mask','mask']]
  can=w.partitions(ei,ea,ek)['full_canonical'];valid=shape&mask
  def load(r):return w.masked(w.unpack(pred[r['state_id']],shape,ek),valid,can)
  zero=[load(r) for r in info['records'] if r['kind']=='zero'];center=zero[0];noise=max(w.frobenius(v-center) for v in zero[1:]);rows=[]
  for atom,az in itertools.product(info['magnetic_atoms'],w.AZIMUTHS):
   rr=[r for r in info['records'] if r['kind']=='tangent' and r['atom']==atom and r['azimuth_deg']==az];assert len(rr)==6
   se,res,response=w.taylor_residual(center,np.stack([load(r) for r in rr]),np.array([r['sign']*r['absolute_step'] for r in rr]));snr=w.signal_to_noise(response,noise,6);assert se>0 and np.isfinite(se)
   rows.append(dict(model=entry['model'],seed=entry['seed'],structure_id=sid,atom=atom,azimuth_deg=az,residual=se,residual_norm=res,response_norm=response,zero_noise_norm=noise,SNR=snr,reliable=bool(snr>=10)))
  write(t.dest/'direction-residuals.csv',rows)
  t.compact(graph,info['records'],sid,pred)
  if protocol=='basis':available=[e['structure_id'] for e in read(out/material/'tasks.json') if e['model']==entry['model']]
  elif protocol=='se':available=[e['structure_id'] for e in read(out/'tasks.json') if e['model']==entry['model']]
  else:available=read(out/'protocol.json')['structures']
  audit,reason=audit_sid(material,available);t.receipt['designated_audit_structure']=audit
  if sid==audit:t.audit(audit,reason) if audit is not None else None
  else:t.receipt['audit_selection']=reason
  t.receipt['manifest']=dict(path=entry['manifest'],sha256=sha(entry['manifest']),records=info['records']);save(t.dest/'completion.json',dict(done=True,directions=len(rows),structure=sid,model=entry['model']))
  t.finish()
 return t.dest
if __name__=='__main__':
 storage_args();run(sys.argv[1],sys.argv[2],int(sys.argv[3]))

