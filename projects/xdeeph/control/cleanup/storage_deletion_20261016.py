"""One-shot user-authorized exact-file cleanup; no recursive directory removal."""
from pathlib import Path
from collections import defaultdict,Counter
import os,sys,stat,csv,json,gzip,hashlib,subprocess,time,datetime,re,errno
R=Path('/share/lws/projects/xdeeph');I=R/'control/storage-inventory-20261016-v1';C=R/'control/cleanup';E=C/'storage-deletion-20261016-evidence';MAN=C/'storage-deletion-20261016.csv';LOG=C/'storage-deletion-20261016-log.csv'
OLD_E=E;E=C/'storage-deletion-20261016-v2-evidence'
J=lambda p:json.loads(Path(p).read_text())
def save(name,obj):
 p=E/name
 with p.open('w') as f:json.dump(obj,f,ensure_ascii=False,indent=2);f.flush();os.fsync(f.fileno())
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def command(args,name,timeout=60):
 for attempt in range(4):
  try:
   a=subprocess.run(args,capture_output=True,text=True,timeout=timeout*(attempt+1))
   (E/name).write_text(a.stdout+'\nSTDERR:\n'+a.stderr+'\nEXIT '+str(a.returncode))
   if a.returncode==0 or attempt==3:return a
  except subprocess.TimeoutExpired:
   (E/'tool-retries.log').open('a').write(now()+' timeout '+repr(args)+'\n')
   if attempt==3:raise
  (E/'tool-retries.log').open('a').write(now()+' retry '+repr(args)+'\n')
hashcache={};hashbytes=0
def sha(p):
 global hashbytes
 p=Path(p);st=p.stat();key=(st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns)
 if key in hashcache:return hashcache[key]
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*2**20),b''):h.update(b);hashbytes+=len(b)
 after=p.stat()
 if (after.st_ino,after.st_size,after.st_mtime_ns)!=(st.st_ino,st.st_size,st.st_mtime_ns):raise RuntimeError('文件在hash期间变化: '+str(p))
 hashcache[key]=h.hexdigest();return hashcache[key]
def under(p,q):return p==q or p.startswith(q.rstrip('/')+'/')
def ancestors(p):
 while p and p!='/':yield p;p=os.path.dirname(p)
def adddep(d,p,reason):
 if not isinstance(p,str) or not p.startswith('/') or not Path(p).exists():return
 broad={str(R),'/share/lws','/share','/data','/tmp','/share/lws/slurm'}|{str(R/x) for x in ['experiments','results','tmp','runs','control','checkpoints','datasets']}
 if p in broad:return
 for q in [p,str(Path(p).resolve())]:d.setdefault(q,[]).append(reason)
def strings(ob):
 if isinstance(ob,dict):
  for k,v in ob.items():
   if k.startswith('/'):yield k
   yield from strings(v)
 elif isinstance(ob,list):
  for x in ob:yield from strings(x)
 elif isinstance(ob,str) and ob.startswith('/'):yield ob
def dependencies(tag):
 d={};sources={};a=command(['squeue','-h','-o','%i|%u|%T|%j|%Z|%o'],'squeue-'+tag+'.txt');assert a.returncode==0,'squeue failed'
 jobs=[];reviewed=set()
 # Keep all previously established formal, environment and transitive job sources conservatively.
 for p,why in J(I/'dependency-paths.json').items():adddep(d,p,'盘点已知依赖: '+'; '.join(why[:2]))
 for l in a.stdout.splitlines():
  cells=l.split('|');assert len(cells)==6,l
  job,user,state,name,work,cmd=cells;jobs.append(job)
  # squeue %o already supplies the actual batch script; no scontrol on compressed arrays.
  if cmd in reviewed:continue
  reviewed.add(cmd)
  p=Path(cmd);assert p.is_file(),'无法读取作业脚本 '+cmd
  script=p.read_text(errors='replace');sources[str(p)]=script;adddep(d,str(p),'job '+job+' batch script')
  match=re.search(r'/experiments/([^/]+)/',cmd)
  if match:
   exp=R/'experiments'/match[1];adddep(d,str(exp),'job '+job+' 工作/后续实验目录')
   scan=[exp/'control']
  else:
   # A new unknown workflow cannot be declared unrelated without manual review.
   raise RuntimeError('出现未审阅的新作业入口，停止删除以便检查: '+job+' '+cmd)
  # Read all local scripts/configs, including imported workflow, controller, model, graph and protection manifests.
  pending=list(scan);visited=set()
  while pending:
   base=pending.pop()
   if str(base) in visited:continue
   visited.add(str(base))
   if base.is_dir():
    files=[x for x in base.iterdir() if x.is_file() and x.suffix in ['.py','.sh','.sbatch','.json','.toml','.yaml','.yml','.ini'] and x.stat().st_size<25*2**20]
   else:files=[base] if base.is_file() else []
   for f in files:
    text=f.read_text(errors='replace');sources[str(f)]=text;adddep(d,str(f),'job '+job+' script/config')
    vals=[]
    if f.suffix=='.json':
     try:vals+=list(strings(json.loads(text)))
     except ValueError:pass
    vals+=re.findall(r"['\"](/(?:share/lws|data)/[^'\"\s{}$]+)['\"]",text)
    for val in vals:
     adddep(d,val,'job '+job+' from '+str(f))
     if Path(val).is_file() and Path(val).suffix in ['.py','.sh','.sbatch','.toml'] and str(Path(val)).startswith(str(R)) and Path(val).stat().st_size<5*2**20:pending.append(Path(val))
  # Known imports computed using R/E/C and graphs used in queued downstream stages.
  if match[1]=='cri3-exchange-j-20261016-v1':
   for q in [R/'code',R/'experiments/cri3-nanotube-bands-paper-20261016-v1/control',R/'experiments/cri3-nanotube-bands-paper-20261016-v1/fonts',R/'experiments/bs4-model-fix-check-20261016-v1/control/reservation.py',R/'results/CrI3/se-taylor-v1-fp64-x64in/capacity-scan-gaussian-n160/job/config.toml',Path('/data/home/deeph/work/xDeepH/CrI3/graph/CrI3-mag.train-HwithM.memory.npz')]:adddep(d,str(q),'job '+job+' reviewed transitive source')
  if match[1]=='accuracy-vs-paper-20261016-v1':
   for q in [R/'code',R/'results/CrI3/se-taylor-v1-fp64-x64in/capacity-scan-gaussian-n160/job/config.toml']:adddep(d,str(q),'job '+job+' reviewed workflow source')
 # Formal sources and installed environments, even when not queued.
 for p in (R/'experiments').glob('*/control/models.json'):
  try:
   ob=J(p);items=ob if isinstance(ob,list) else ob.values()
   for m in items:
    if isinstance(m,dict):
     for k in ['source','model_path','split','graph','mae_source']:adddep(d,m.get(k),'正式来源 '+str(p)+' '+k)
  except (ValueError,AttributeError):continue
 for p in Path('/share/lws/environments').iterdir():
  if p.is_dir():adddep(d,str(p),'已安装环境/包来源，强制保留')
 save('dependencies-'+tag+'.json',d);save('job-sources-'+tag+'.json',sources)
 with (E/('dependencies-'+tag+'.csv')).open('w') as f:
  w=csv.writer(f);w.writerow(['path','source']);w.writerows((p,'; '.join(v)) for p,v in d.items())
 dd={p for p in d if Path(p).is_dir()};df=set(d)-dd
 return d,dd,df,jobs
def hit(p,dep):
 d,dd,df,jobs=dep
 if p in df:return p
 for q in ancestors(os.path.dirname(p)):
  if q in dd:return q
 rp=str(Path(p).resolve())
 if rp in df:return rp
 for q in ancestors(os.path.dirname(rp)):
  if q in dd:return q
 return ''
def allfiles(root):
 p=Path(root)
 if p.is_file():yield str(p);return
 if p.is_dir():
  for base,ds,fs in os.walk(p,followlinks=False):
   ds[:]=[x for x in ds if not Path(base,x).is_symlink()]
   for n in fs:
    a=Path(base,n)
    if a.is_file() and not a.is_symlink():yield str(a)
def auditpaths():
 out=set()
 for p in C.glob('*.csv'):
  if 'audit' not in p.name:continue
  with p.open() as f:
   for row in csv.DictReader(f):
    if row.get('path','').startswith('/'):out.add(row['path'])
 for n in ['audit-existing.csv','audit-additional-pilot.csv']:
  p=I/n
  if p.exists():
   for row in csv.DictReader(p.open()):out.add(row['path'])
 return out

def preflight():
 assert not MAN.exists() and not LOG.exists(),'当日执行记录已存在，禁止覆盖/重复执行'
 command(['df','-B1','/share'],'df-before.txt');start=dict(time=now(),nice=os.getpriority(os.PRIO_PROCESS,0),ionice=subprocess.check_output(['ionice','-p',str(os.getpid())],text=True));assert start['nice']==19 and 'idle' in start['ionice'];save('start.json',start)
 rows=list(csv.DictReader((I/'candidates.csv').open()));allowed={(r['路径'],r['类别']):r for r in rows if r['建议']=='可删'}
 assert len(allowed)==149
 selected={}
 with gzip.open(I/'candidate-files.tsv.gz','rt') as f:
  for r in csv.DictReader(f,delimiter='\t'):
   assert r['suggestion']=='可删' and (r['group'],r['category']) in allowed
   assert r['path'] not in selected;selected[r['path']]=r
 assert len(selected)==339565 and sum(int(r['allocated_bytes']) for r in selected.values())==133515200000
 metadata={};analysis=defaultdict(set);owners={r['所属实验'] for r in allowed.values()}
 with gzip.open(I/'files.tsv.gz','rt') as f:
  for r in csv.DictReader(f,delimiter='\t'):
   p=r['path']
   if p in selected:metadata[p]=r
   # Preserve all recorded analysis outputs in each affected experiment, not just its top report.
   if r['category']=='g 分析结果' and any(under(p,o) for o in owners) and Path(p).is_file():
    for o in owners:
     if under(p,o):analysis[o].add(p)
 assert len(metadata)==len(selected)
 deps=dependencies('preflight');audits=auditpaths();regen=J(I/'regeneration-checks.json');checks=J(I/'analysis-checks.json');verified={m['copy']:m for m in J(I/'model-copy-verification.json')};models=J(I/'model-files.json')
 protected={str(R/'HANDOFF.md'),str(R/'AGENTS.md')};reasons=defaultdict(list);skip=[];ok=[];modelcheck={};inputcheck={};origins={}
 for o,ps in analysis.items():protected.update(ps)
 for r in allowed.values():
  o=r['所属实验']
  for p in r['引用它的报告'].split('; '):
   if p.startswith('/') and Path(p).is_file():protected.add(p);analysis[o].add(p)
 for p in audits:
  if Path(p).is_file():protected.add(p)
 # Hash entire originals of proposed model-copy deletions; originals never candidates.
 for (g,cat),r in allowed.items():
  o=r['所属实验']
  if cat.startswith('c'):
   m=verified.get(g,{});source=m.get('original','');fine=bool(source and Path(source).is_dir());details=[]
   if fine:
    protected.update(allfiles(source))
    for p,size,ino,nlink,mt in models[g]:
     q=str(Path(source)/Path(p).relative_to(g))
     try:
      a=sha(p);b=sha(q);equal=a==b;details.append(dict(copy=p,original=q,sha256_copy=a,sha256_original=b,equal=equal));fine &= equal;origins[p]=q
     except (OSError,RuntimeError) as ex:fine=False;details.append(dict(copy=p,original=q,error=str(ex)))
   modelcheck[g]=dict(original=source,passed=fine,files=details)
   print('MODEL',g,'pass',fine,'hashGiB',round(hashbytes/2**30,2),flush=True)
  if cat.startswith('b'):
   rr=regen.get(g,regen.get(o,{}));paths=list(dict.fromkeys(rr.get('sources',[])+rr.get('graphs',[])+[rr.get('script',''),rr.get('graphscript','')]));ck=checks.get(g,checks.get(o,{}));evidence=[]
   for p in paths:
    a=Path(p);exists=bool(p and a.exists());nonempty=exists and (not a.is_file() or a.stat().st_size>0);evidence.append(dict(path=p,exists=exists,nonempty=nonempty))
    if exists:protected.update(allfiles(p)) if p in rr.get('sources',[]) else None
   report=ck.get('report','');fine=bool(rr.get('ok') and ck.get('complete') and paths and all(x['nonempty'] for x in evidence) and report and Path(report).is_file() and Path(report).stat().st_size)
   if report and Path(report).is_file():protected.add(report);analysis[o].add(report)
   inputcheck[g]=dict(passed=fine,dependencies=evidence,report=report)
 # Formal model source trees and every file actually covered by active protection manifests.
 for p,whys in deps[0].items():
  if any('正式来源' in x for x in whys) and Path(p).is_dir():protected.update(allfiles(p))
  elif any('正式来源' in x for x in whys) and Path(p).is_file():protected.add(p)
 for exp in ['cri3-exchange-j-20261016-v1','accuracy-vs-paper-20261016-v1']:
  cp=R/'experiments'/exp/'control'
  for n in ['models.json','sha256-before.json']:
   p=cp/n
   if not p.exists():continue
   ob=J(p)
   if n=='models.json':
    for m in ob:
     for k in ['source','split','graph']:
      if isinstance(m.get(k),str) and Path(m[k]).exists() and k=='source':protected.update(allfiles(m[k]))
   else:
    for a in ob:
     if Path(a).is_file():protected.add(a)
 save('model-recheck.json',modelcheck);save('input-regeneration-recheck.json',inputcheck)
 for p,sel in selected.items():
  r=allowed[(sel['group'],sel['category'])];cat=r['类别'];g=r['路径'];o=r['所属实验'];old=metadata[p];why=''
  try:
   st=os.lstat(p)
   if not stat.S_ISREG(st.st_mode):why='不是普通文件/符号链接'
   elif st.st_size!=int(old['bytes']) or st.st_mtime_ns!=int(old['mtime_ns']):why='大小或修改时间与盘点不同'
   elif st.st_ino!=int(old['inode']):why='inode与盘点不同'
   elif st.st_nlink>1:why='硬链接数大于1'
   elif st.st_blocks*512!=int(old['allocated_bytes']):why='实际分配大小与盘点不同'
   elif p in audits:why='永久审计样本'
   elif p in protected:why='受保护的分析/原件/正式来源文件'
   elif hit(p,deps):why='当前作业/正式来源/环境依赖: '+hit(p,deps)
   elif not under(p,str(R)) or under(p,str(R/'checkpoints')) or under(p,str(R/'runs')) or under(p,str(R/'datasets')):why='原件/数据目录强制保护'
   elif cat.startswith('c') and not modelcheck[g]['passed']:why='模型副本SHA256不一致或原件缺失'
   elif cat.startswith('b') and not inputcheck[g]['passed']:why='输入图生成依赖或分析不完整'
   elif cat.startswith('c') and not re.search(r'/(params|states)/',p):why='模型副本范围外'
   elif not cat.startswith('c') and (Path(p).suffix.lower() in ['.csv','.json','.md','.log','.out','.err','.toml','.yaml','.yml','.ini','.h5','.hdf5'] or 'split' in Path(p).name.lower()):why='配置/日志/结果/原始输出保护'
   if not why:
    item=dict(path=p,size_bytes=st.st_size,allocated_bytes=st.st_blocks*512,category=cat,experiment=o,group=g,analysis_results='; '.join(sorted(analysis[o])),original=origins.get(p,''),inode=st.st_ino,device=st.st_dev,mtime_ns=st.st_mtime_ns)
    ok.append(item)
  except OSError as ex:why='文件不存在或不可读: '+str(ex)
  if why:skip.append(dict(path=p,category=cat,group=g,experiment=o,reason=why,allocated_bytes=int(old['allocated_bytes'])))
 print('PREFLIGHT candidates',len(ok),'skipped',len(skip),'protected to hash',len(protected),flush=True)
 # Full protected SHA256 baseline, including audit output content and formal/original model payloads.
 hashes={};missing=[]
 for i,p in enumerate(sorted(protected)):
  try:hashes[p]=dict(sha256=sha(p),size=Path(p).stat().st_size)
  except (OSError,RuntimeError) as ex:missing.append(dict(path=p,error=str(ex)))
  if i%1000==0:print('PROTECTED HASH',i,'readGiB',round(hashbytes/2**30,2),flush=True);save('protected-hash-progress.json',dict(files=i,read_bytes=hashbytes,time=now()))
 save('protected-before.json',hashes);save('protected-missing-before.json',missing)
 assert not missing,'保护文件hash失败，停止，尚未删除'
 # No protected or original model payload may be in the manifest.
 assert not (set(x['path'] for x in ok)&set(hashes))
 save('analysis-paths.json',{o:sorted(ps) for o,ps in analysis.items()});save('skipped-preflight.json',skip)
 save('authorized-input-hashes.json',{n:sha(I/n) for n in ['candidates.csv','candidate-files.tsv.gz','files.tsv.gz','model-copy-verification.json']})
 fields=['path','size_bytes','allocated_bytes','category','experiment','group','analysis_results','original','inode','device','mtime_ns']
 with MAN.open('x') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(ok);f.flush();os.fsync(f.fileno())
 save('manifest-complete.json',dict(time=now(),files=len(ok),allocated_bytes=sum(x['allocated_bytes'] for x in ok),manifest_sha256=sha(MAN),skipped_files=len(skip),protected_files=len(hashes)))
 print('PREFLIGHT COMPLETE',len(ok),sum(x['allocated_bytes'] for x in ok),'skips',len(skip),flush=True)

class MissingAnalysis(Exception):pass

def verify_analysis(exp,baseline,analysis):
 ps=analysis.get(exp,[])
 for p in ps:
  if not Path(p).is_file() or Path(p).stat().st_size==0:raise MissingAnalysis('分析文件缺失或为空 '+p)
  assert p in baseline,'分析文件无baseline '+p
  assert sha(p)==baseline[p]['sha256'],'分析结果变化 '+p
 return True

def execute():
 assert (OLD_E/'manifest-complete.json').exists() and not (E/'deleted-files.jsonl').exists(),'禁止未完成预检/重复执行'
 assert (OLD_E/'deleted-files.jsonl').stat().st_size==0,'上一轮有删除记录，需重新核实'
 assert not list(csv.DictReader(LOG.open())), '原日志已有删除组，需重新核实'
 assert os.getpriority(os.PRIO_PROCESS,0)==19
 command(['df','-B1','/share'],'df-before.txt')
 manifest=J(OLD_E/'manifest-complete.json');assert sha(MAN)==manifest['manifest_sha256']
 baseline=J(OLD_E/'protected-before.json');analysis=J(OLD_E/'analysis-paths.json');rows=list(csv.DictReader(MAN.open()));assert len(rows)==manifest['files']
 for r in rows:
  for k in ['size_bytes','allocated_bytes','inode','device','mtime_ns']:r[k]=int(r[k])
 groups=defaultdict(list)
 for r in rows:groups[(r['experiment'],r['category'])].append(r)
 fields=['time','experiment','category','deleted_files','freed_allocated_bytes','freed_GiB','df_available_before','df_available_after','df_delta_bytes','analysis_exists_sha256_unchanged','rmdir_count']
 skipped=[];deleted=[];tally=defaultdict(lambda:[0,0]);completed=[]
 with LOG.open('a') as log,(E/'deleted-files.jsonl').open('x') as journal:
  w=csv.DictWriter(log,fieldnames=fields);log.flush();os.fsync(log.fileno())
  # Stable, explicit experiment order. Recheck queue at each category group (stricter than once per experiment).
  for index,((exp,cat),items) in enumerate(sorted(groups.items())):
   deps=dependencies('group-'+str(index)+'-before');before=int(subprocess.check_output(['df','-B1','--output=avail','/share'],text=True).splitlines()[-1])
   try:verify_analysis(exp,baseline,analysis)
   except MissingAnalysis as ex:
    skipped.extend(dict(path=x['path'],experiment=exp,category=cat,reason=str(ex),allocated_bytes=x['allocated_bytes']) for x in items);save('skipped-progress.json',skipped);continue
   n=sz=0;parents=set()
   badregen=[]
   if cat.startswith('b'):
    regen=J(I/'regeneration-checks.json')
    for item in items:
     rr=regen.get(item['group'],regen.get(exp,{}))
     for src in rr.get('sources',[])+rr.get('graphs',[])+[rr.get('script',''),rr.get('graphscript','')]:
      if not src or not Path(src).exists() or (Path(src).is_file() and Path(src).stat().st_size==0):badregen.append(src)
   for item in items:
    p=item['path'];why=''
    if badregen:
     skipped.append(dict(path=p,experiment=exp,category=cat,reason='输入图生成来源缺失: '+repr(badregen),allocated_bytes=item['allocated_bytes']));continue
    try:
     st=os.lstat(p)
     if str(Path(p).resolve())!=p:why='执行前路径包含符号链接，跳过'
     elif not stat.S_ISREG(st.st_mode) or st.st_size!=item['size_bytes'] or st.st_mtime_ns!=item['mtime_ns'] or st.st_ino!=item['inode'] or st.st_dev!=item['device']:why='执行前文件类型/大小/mtime/inode/device变化'
     elif st.st_nlink>1:why='执行前硬链接数大于1'
     elif st.st_blocks*512!=item['allocated_bytes']:why='执行前分配大小变化'
     elif p in baseline:raise RuntimeError('manifest包含保护文件 '+p)
     elif hit(p,deps):why='新作业/正式来源依赖: '+hit(p,deps)
     elif cat.startswith('c'):
      source=item['original']
      if not source or not Path(source).is_file():why='模型原件缺失'
      elif sha(source)!=baseline[source]['sha256']:raise RuntimeError('受保护模型原件SHA256变化: '+source)
      elif sha(p)!=sha(source):why='模型副本SHA256与原件不一致'
     if why:skipped.append(dict(path=p,experiment=exp,category=cat,reason=why,allocated_bytes=item['allocated_bytes']));continue
     # Only an exact manifest regular file is unlinked; no recursive remover exists in this program.
     os.unlink(p);n+=1;sz+=item['allocated_bytes'];tally[cat][0]+=1;tally[cat][1]+=item['allocated_bytes'];parents.add(str(Path(p).parent))
     journal.write(json.dumps(dict(path=p,allocated_bytes=item['allocated_bytes'],category=cat,experiment=exp),ensure_ascii=False)+'\n')
     if n%1000==0:journal.flush();print('DELETE',index,cat,n,'GiB',round(sz/2**30,3),flush=True)
    except FileNotFoundError as ex:
     # Concurrent disappearance is a skip; other failures abort the entire operation.
     skipped.append(dict(path=p,experiment=exp,category=cat,reason='执行前文件已不存在: '+str(ex),allocated_bytes=item['allocated_bytes']))
   journal.flush();os.fsync(journal.fileno());hashcache.clear();verify_analysis(exp,baseline,analysis)
   # Remove only empty cache directories whose direct/indirect contents were authorized and actually removed.
   removeddirs=0
   if cat.startswith('d'):
    candidates=set()
    for q in parents:
     while q!=exp and under(q,exp):
      if not any(t in q.lower() for t in ['jax-cache','jax_cache','jax_jit_cache','shared-training-cache','/__pycache__','/pycache']):break
      candidates.add(q);q=os.path.dirname(q)
    for q in sorted(candidates,key=lambda p:-len(Path(p).parts)):
     if hit(q+'/.check-directory-dependency',deps):continue
     try:os.rmdir(q);removeddirs+=1
     except OSError as ex:
      if ex.errno not in [errno.ENOTEMPTY,errno.EEXIST,errno.ENOENT]:raise
   after=int(subprocess.check_output(['df','-B1','--output=avail','/share'],text=True).splitlines()[-1]);rec=dict(time=now(),experiment=exp,category=cat,deleted_files=n,freed_allocated_bytes=sz,freed_GiB=round(sz/2**30,9),df_available_before=before,df_available_after=after,df_delta_bytes=after-before,analysis_exists_sha256_unchanged=True,rmdir_count=removeddirs);w.writerow(rec);log.flush();os.fsync(log.fileno());completed.append(rec);save('execution-progress.json',dict(completed=completed,tally=tally,skipped=skipped,time=now()));print('GROUP COMPLETE',exp,cat,n,round(sz/2**30,4),flush=True)
   dependencies('group-'+str(index)+'-after')
 save('skipped-execution.json',skipped);save('execution-complete.json',dict(time=now(),tally=tally,completed=completed,files=sum(v[0] for v in tally.values()),allocated_bytes=sum(v[1] for v in tally.values()),skipped=skipped))
 print('DELETION COMPLETE',sum(v[0] for v in tally.values()),sum(v[1] for v in tally.values()),flush=True)

def postcheck():
 before=J(OLD_E/'protected-before.json');hashcache.clear();changes=[];after={}
 from concurrent.futures import ThreadPoolExecutor
 def check(pair):
  p,expected=pair
  try:
   actual=sha(p)
   return p,actual, None if actual==expected['sha256'] else dict(path=p,before=expected['sha256'],after=actual)
  except (OSError,RuntimeError) as ex:return p,None,dict(path=p,error=str(ex))
 with ThreadPoolExecutor(max_workers=2) as pool:
  for i,(p,actual,change) in enumerate(pool.map(check,before.items())):
   if actual:after[p]=actual
   if change:changes.append(change)
   if i%1000==0:print('POSTHASH',i,'readGiB',round(hashbytes/2**30,2),flush=True)
 save('protected-after.json',after);save('protected-verification.json',dict(files=len(before),unchanged=len(before)-len(changes),changes=changes,passed=not changes,time=now()));assert not changes,'保护文件有变化，停止并报告'
 command(['df','-B1','/share'],'df-after.txt');command(['df','-h','/share'],'df-after-human.txt');command(['juicefs','summary','--depth','1','/share/.trash'],'trash-after.txt');command(['lsof','-nP','+L1'],'lsof-deleted-after.txt',60)
 dependencies('final');print('POSTCHECK COMPLETE',len(before),'protected hashes unchanged',flush=True)

if __name__=='__main__':
 try:
  {'preflight':preflight,'execute':execute,'postcheck':postcheck}[sys.argv[1]]()
 except BaseException as ex:
  save('STOP-'+sys.argv[1]+'.json',dict(time=now(),error=repr(ex)));raise
