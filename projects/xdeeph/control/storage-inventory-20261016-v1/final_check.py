from pathlib import Path
import json,csv,gzip,os,subprocess,datetime,hashlib
R=Path('/share/lws/projects/xdeeph');B=Path(__file__).parent.resolve();J=lambda n:json.loads((B/n).read_text());deps=J('dependency-paths.json')
formal=[]
for p in (R/'experiments').glob('*/control/models.json'):
 try:
  ob=json.loads(p.read_text());items=ob if isinstance(ob,list) else ob.values()
  for x in items:
   if not isinstance(x,dict):continue
   for k in ['source','model_path','split','mae_source']:
    a=x.get(k)
    if isinstance(a,str) and a.startswith('/') and Path(a).exists():
     for q in [a,str(Path(a).resolve())]:deps.setdefault(q,[]).append('正式模型来源复核 '+str(p))
     formal.append(dict(registry=str(p),key=k,path=a,exists=True))
 except Exception:pass
(B/'formal-model-source-review.json').write_text(json.dumps(formal,ensure_ascii=False,indent=2));(B/'dependency-paths.json').write_text(json.dumps(deps,ensure_ascii=False,indent=2))
ignore={str(R),'/share/lws','/data','/share'}|{str(R/x) for x in ['experiments','results','runs','tmp','control','datasets','checkpoints']}|{'/share/lws/slurm'}
ddirs={p for p in deps if p not in ignore and Path(p).is_dir()};dfiles=set(deps)-ddirs-ignore
collisions=[];paths=set();size=count=0
with gzip.open(B/'candidate-files.tsv.gz','rt') as f:
 for r in csv.DictReader(f,delimiter='\t'):
  p=r['path'];assert p not in paths;paths.add(p);q=os.path.dirname(p);hit=p if p in dfiles else ''
  while not hit and q!='/' and q:
   if q in ddirs:hit=q;break
   q=os.path.dirname(q)
  if hit:collisions.append(dict(file=p,dependency=hit,source=deps[hit]))
  size+=int(r['allocated_bytes']);count+=1
v=J('validation.json');s=J('summary.json');expected=sum(s[tag]['bytes'] for tag in ['可删','保留一个审计样本后可删']);expectedn=sum(s[tag]['files'] for tag in ['可删','保留一个审计样本后可删'])
v.update(final_dependency_conflicts=collisions,final_file_plan_unique=len(paths)==count,final_file_plan_bytes=size,final_file_plan_files=count,final_totals_match=(size,count)==(expected,expectedn))
assert (size,count)==(expected,expectedn)
for p,h in J('baseline-protected.json').items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
v['HANDOFF_and_AGENTS_unchanged']=True
(B/'validation.json').write_text(json.dumps(v,ensure_ascii=False,indent=2));assert not collisions,collisions[:3]
for name,args in [('lsof-deleted-end.txt',['lsof','-nP','+L1']),('trash-summary-end.txt',['juicefs','summary','--depth','1','/share/.trash'])]:
 try:
  r=subprocess.run(args,capture_output=True,text=True,timeout=45);(B/name).write_text(r.stdout+'\nSTDERR:\n'+r.stderr+'\nEXIT '+str(r.returncode))
 except subprocess.TimeoutExpired:(B/name).write_text('超时；仅报告已完成的开始快照，不得据此声称不存在')
print('FINAL VERIFIED',size,count,'no active/official dependency conflicts',flush=True)
