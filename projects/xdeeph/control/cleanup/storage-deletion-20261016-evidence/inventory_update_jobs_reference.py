from pathlib import Path
import csv,json,subprocess,datetime,re,os
R=Path('/share/lws/projects/xdeeph');B=Path(__file__).parent.resolve()
rows=list(csv.DictReader((B/'dependencies.csv').open()));added=[]
def add(p,kind,source,job):
 p=Path(p)
 if not p.exists() or str(p) in [str(R),'/share/lws','/share','/data','/tmp']:return
 d=dict(path=str(p),resolved=str(p.resolve()),kind=kind,job=job,source=str(source),exists=True)
 if d not in rows:rows.append(d)
def strings(x):
 if isinstance(x,dict):
  for k,v in x.items():
   if k.startswith('/'):yield k
   yield from strings(v)
 elif isinstance(x,list):
  for v in x:yield from strings(v)
 elif isinstance(x,str) and x.startswith('/'):yield x
sq=subprocess.run(['squeue','-h','-o','%i|%u|%T|%j|%Z|%o'],text=True,capture_output=True);(B/'squeue-end.txt').write_text(sq.stdout+'\nSTDERR:\n'+sq.stderr)
for l in sq.stdout.splitlines():
 a=l.split('|');job=a[0];command=Path(a[-1]);sc=subprocess.run(['scontrol','show','job',job],capture_output=True,text=True);(B/('scontrol-'+job+'.txt')).write_text(sc.stdout+sc.stderr)
 if not command.is_file():continue
 text=command.read_text();(B/('job-'+job+'.sh')).write_text(text)
 m=re.search(r'/experiments/([^/]+)/',str(command))
 if not m:continue
 E=R/'experiments'/m[1];add(E,'作业工作目录及后续结果',command,job)
 C=E/'control';sources={}
 for p in C.iterdir():
  if p.suffix not in ['.json','.toml','.py','.sh','.sbatch'] or not p.is_file() or p.stat().st_size>10*2**20:continue
  t=p.read_text(errors='replace');sources[str(p)]=t
  if p.suffix=='.json':
   try:
    for v in strings(json.loads(t)):add(v,'作业配置/保护清单传递依赖',p,job)
   except Exception:pass
  for v in re.findall(r"['\"](/(?:share/lws|data)/[^'\"\s{}$]+)['\"]",t):add(v,'作业脚本静态路径',p,job)
 (B/('job-'+job+'-source-snapshot.json')).write_text(json.dumps(sources,ensure_ascii=False))
broad={str(R/x) for x in ['experiments','results','runs','tmp','control','datasets','checkpoints']}|{'/share/lws/slurm'}
for row in rows:
 if row['path'] in broad or row['resolved'] in broad:row['kind']='布局/根目录元数据引用；不代表读取全部子树'
with (B/'dependencies.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=['path','resolved','kind','job','source','exists']);w.writeheader();w.writerows(rows)
d={}
for a in rows:
 if a['kind'].startswith('布局/'):continue
 for k in ['path','resolved']:d.setdefault(a[k],[]).append(a['job']+' '+a['kind']+' '+a['source'])
(B/'dependency-paths.json').write_text(json.dumps(d,ensure_ascii=False,indent=2))
(B/'job-check-time.json').write_text(json.dumps({'time':datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),'paths':len(d),'nice':os.getpriority(os.PRIO_PROCESS,0),'ionice':subprocess.check_output(['ionice','-p',str(os.getpid())],text=True)},ensure_ascii=False,indent=2))
print(sq.stdout,'dependency paths',len(d),flush=True)
