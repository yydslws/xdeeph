"""All registered same-geometry pairs, partitioned by the first endpoint.
No sampling: array tasks retain only energy scalars and owned-raw receipts.
"""
from response_core import *
import local_runtime

def run(mi,idx):
 assert os.environ.get('SLURM_JOB_ID');m=MS[mi];mat=m['material'];inventory=json.loads((E/'geometry-inventory.json').read_text());src=GRAPHS[mat]
 with zipfile.ZipFile(src) as z:
  allids=list(map(str,rd(z,'__info__:all_structure_id')));sid=allids[idx];rec=p.record(z,idx);group=next(g for g in inventory['groups'][mat] if sid in g);partners=sorted(s for s in group if s>sid);lookup={s:i for i,s in enumerate(allids)};targets=[]
  for target in partners:
   mm=rd(z,f'{lookup[target]}:magmom');r=dict(rec,magmom=mm);targets.append(unit(r))
 root=E/'pairs'/m['id']/sid;root.mkdir(parents=True,exist_ok=True);records=[(idx,sid,None)];prot=p.Protection(root/'protection');prot.add(Path(m['split']),C/'pairs.py',C/'response_core.py',C/'predeclared.md');save(root/'shared-source-protection.json',dict(manifest=str(C/'sha256-before.json'),graph=str(src),graph_sha256=json.loads((C/'sha256-before.json').read_text())[str(src)],policy='Shared graph/checkpoints additionally verified globally at experiment begin/end; selected copied model files verified by Task.model and Task.finish'));t=p.LocalTask('response-pairs-'+m['id']+'-'+sid,root/'run',peak_bytes=8*2**30,model_id=m['id']);mon=p.Monitor(t.scratch);passed=False
 try:
  with t:
   predictions=infer_task(t,m,records)
   with p.h5py.File(predictions[sid]) as hf:assert hf['entries'].dtype==np.complex128,('native output dtype',hf['entries'].dtype)
   counts,S=p.sb_for(rec,mat,prot);H=p.pc.read_hdf5_blocks(predictions[sid],rec['edge_key'],counts);u=unit(rec);include_dft=mi in [0,6];sources={'model':H}
   if include_dft:sources['DFT']=p.pc.decode_graph_labels(rec['label'],rec['shape_mask'],rec['edge_key'],counts,19)
   result={};nelec=288 if mat=='NiBr2' else 280
   with threadpool_limits(limits=int(os.environ.get('SLURM_CPUS_PER_TASK','1'))):
    band=Bands(rec,counts,S,nelec,8)
    for source,H1 in sources.items():
     full,gap,_=band.evaluate(H1);frozen=[];gaps=[]
     for k,(target,v) in enumerate(zip(partners,targets)):
      F=freeze(H1,rec['edge_key'],counts,u,v);ee,gg,_=band.evaluate(F);frozen.append(ee);gaps.append(gg)
      if k%10==0:save(root/'progress.json',dict(source=source,partners_done=k+1,partners_total=len(partners),full_energy_eV=full));print('PAIR',m['id'],sid,source,k+1,len(partners),flush=True)
     result[source]=dict(full_energy_eV=full,full_gap_eV=gap,frozen_energy_eV=frozen,frozen_gap_eV=gaps)
   save(root/'statistics.json',dict(model=m['id'],material=mat,id1=sid,partners=partners,sources=result,k=8))
   t.receipt['manifest']=dict(records=[dict(state_id=sid,source_id=sid,kind='DFT-response-first-endpoint')]);t.hashes.update(prot.hashes);p.shutil.copy2(root/'statistics.json',t.dest/'statistics.json');t.finish();prot.finish();passed=True;save(root/'completion.json',dict(done=True,raw_deleted=True,source_count=len(sources),pairs=len(partners)))
 finally:mon.close(root/'resources.json',passed)
if __name__=='__main__':run(int(sys.argv[1]),int(os.environ.get('SLURM_ARRAY_TASK_ID',sys.argv[2] if len(sys.argv)>2 else '-1')))
