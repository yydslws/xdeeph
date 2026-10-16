from pathlib import Path
import json,csv,os,re,datetime
R=Path('/share/lws/projects/xdeeph');B=Path(__file__).resolve().parent
roots=[R/p for p in ['results','experiments','control','tmp']];texts={};jsons={};csvs={};errors=[]
prune={'outputs','params','states','graph','graphs','inputs','runtime-model','runtime-models','runtime-models-legacy','model','models','points','jobs','site-packages','__pycache__','pycache','.git','jax-cache','shared-training-cache','training','seed-resumption-20261010','seed-fresh-20261011','extra-training','shared-new-jax-cache','shared-jax-cache','new-jax-cache','.jax_jit_cache','deps-cuda12-install-vr38bry7'}
for root in roots:
 for base,ds,fs in os.walk(root,followlinks=False):
  ds[:]=[d for d in ds if d not in prune and Path(base)/d!=B and len(Path(base).relative_to(root).parts)<5]
  for name in fs:
   p=Path(base)/name
   if p.suffix not in ['.md','.py','.sh','.sbatch','.json','.csv','.toml']:continue
   try:
    if p.stat().st_size>25*2**20:continue
    t=p.read_text(errors='replace')
    if p.suffix in ['.md','.py','.sh','.sbatch','.toml']:texts[str(p)]=t
    elif p.suffix=='.json':jsons[str(p)]=json.loads(t)
    elif p.suffix=='.csv':
     rd=csv.DictReader(t.splitlines());rows=list(rd);csvs[str(p)]={'rows':len(rows),'columns':rd.fieldnames,'sample':rows[:2], 'statuses':{k:sorted(set(x.get(k,'') for x in rows)) for k in ['status','done','model','model_id','label'] if rd.fieldnames and k in rd.fieldnames}}
   except (OSError,ValueError) as e:errors.append([str(p),str(e)])
(B/'evidence-texts.json').write_text(json.dumps(texts,ensure_ascii=False));(B/'evidence-json.json').write_text(json.dumps(jsons,ensure_ascii=False));(B/'evidence-csv.json').write_text(json.dumps(csvs,ensure_ascii=False));(B/'evidence-errors.json').write_text(json.dumps(errors,ensure_ascii=False))
print('texts',len(texts),'json',len(jsons),'csv',len(csvs),'errors',len(errors),flush=True)
