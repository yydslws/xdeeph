"""One endpoint/source full energy cache, shared across all sampled pairs."""
from response_core import *
from pair_sampling import PAIR_MODELS

def cache_key(m,source,sid):
 manifest=json.loads((C/'sha256-before.json').read_text());data=dict(material=m['material'],source=source if source=='DFT' else m['id'],id=sid,graph_sha256=manifest[str(GRAPHS[m['material']])],model_hashes={q:h for q,h in manifest.items() if source!='DFT' and q.startswith(m['source_model']+'/')},k=8,nelec=288 if m['material']=='NiBr2' else 280,method_sha256=manifest[str(C/'response_core.py')])
 return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
def cache_path(m,source,sid):return E/'pair-energy-cache'/(m['material']+'-DFT' if source=='DFT' else m['id'])/(sid+'.json')
def run(mi,stage,idx):
 assert mi in PAIR_MODELS and os.environ.get('SLURM_JOB_ID');m=MS[mi];mat=m['material'];spec=json.loads((C/f'pair-tasks-{mat}-{stage}.json').read_text())[idx];sid=spec['id'];partners=spec['partners'];sources=['model','DFT'] if mi in [0,8] else ['model'];root=E/f'pairs-{stage}'/m['id']/sid;root.mkdir(parents=True,exist_ok=True)
 with zipfile.ZipFile(GRAPHS[mat]) as z:
  allids=list(map(str,rd(z,'__info__:all_structure_id')));rec=p.record(z,spec['index']);lookup={s:i for i,s in enumerate(allids)};targets=[unit(dict(rec,magmom=rd(z,f'{lookup[s]}:magmom'))) for s in partners]
 prot=p.Protection(root/'protection');prot.add(Path(m['split']),C/'sampled_pairs.py',C/'response_core.py',C/'predeclared.md',C/f'pair-tasks-{mat}-{stage}.json',C/f'pairs-sampled-{mat}-{stage}.csv',C/'pair-sampling.json');save(root/'shared-source-protection.json',dict(manifest=str(C/'sha256-before.json'),amendment=str(C/'predeclared-amendment.json'),graph_sha256=json.loads((C/'sha256-before.json').read_text())[str(GRAPHS[mat])],policy='graph and model sources checked globally before/after; actual selected checkpoint files checked in Task.model/finish'));t=p.LocalTask('response-sampled-'+m['id']+'-'+sid,root/'run',peak_bytes=1536*2**20,model_id=m['id']);mon=p.Monitor(t.scratch);passed=False
 try:
  with t:
   predictions=infer_task(t,m,[(spec['index'],sid,None)]);counts,S=p.sb_for(rec,mat,prot)
   with p.h5py.File(predictions[sid]) as hf:assert hf['entries'].dtype==np.complex128
   H=p.pc.read_hdf5_blocks(predictions[sid],rec['edge_key'],counts);hs={'model':H}
   if 'DFT' in sources:hs['DFT']=p.pc.decode_graph_labels(rec['label'],rec['shape_mask'],rec['edge_key'],counts,19)
   results={}
   with threadpool_limits(limits=int(os.environ['SLURM_CPUS_PER_TASK'])):
    band=Bands(rec,counts,S,288 if mat=='NiBr2' else 280,8)
    for source in sources:
     path=cache_path(m,source,sid);key=cache_key(m,source,sid)
     if path.exists():
      cached=json.loads(path.read_text());assert cached['key']==key
     else:
      energy,gap,_=band.evaluate(hs[source]);cached=dict(key=key,full_energy_eV=energy,full_gap_eV=gap,origin_job=os.environ['SLURM_JOB_ID'],computed_once=True);save(path,cached)
     frozen=[];gaps=[]
     for k,v in enumerate(targets):
      ee,gg,_=band.evaluate(freeze(hs[source],rec['edge_key'],counts,unit(rec),v));frozen.append(ee);gaps.append(gg)
      save(root/'progress.json',dict(source=source,partners_done=k+1,partners_total=len(partners)))
     results[source]=dict(**cached,frozen_energy_eV=frozen,frozen_gap_eV=gaps)
   save(root/'statistics.json',dict(model=m['id'],material=mat,id1=sid,partners=partners,sources=results,k=8,stage=stage));t.receipt['manifest']=dict(records=[dict(state_id=sid,source_id=sid,kind='sampled_response_endpoint')]);t.hashes.update(prot.hashes);p.shutil.copy2(root/'statistics.json',t.dest/'statistics.json');t.finish();prot.finish();passed=True;save(root/'completion.json',dict(done=True,raw_deleted=True,pairs=len(partners),stage=stage))
 finally:mon.close(root/'resources.json',passed)
if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]),int(os.environ['SLURM_ARRAY_TASK_ID']))
