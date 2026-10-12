"""One-time, manifest-only cleanup. Run under nice 19 / ionice idle on login node."""
import csv, gzip, hashlib, json, os, re, stat, subprocess, sys, time
from pathlib import Path
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor
R=Path('/share/lws/projects/xdeeph'); B=R/'control/storage-inventory-20261012-v1'; C=R/'control/cleanup'
P='raw-output-'; D='20261012'
def dump(name,obj):
    p=C/(P+name+'-'+D+'.json')
    with p.open('w') as f: json.dump(obj,f,ensure_ascii=False,indent=2); f.flush(); os.fsync(f.fileno())
def read(n): return json.loads((B/n).read_text())
def under(p,r): return p==r or p.startswith(r+'/')
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()
def csvwrite(name,fields,rows):
    with (C/name).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows);f.flush();os.fsync(f.fileno())
def cmd(args):
    p=subprocess.run(args,text=True,capture_output=True)
    return dict(args=args,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr)
def jobs(tag):
    q=cmd(['squeue','-h','-u','lws','-o','%i|%T|%j|%Z']); assert q['returncode']==0,q
    ids=sorted({line.split('|')[0].split('_')[0] for line in q['stdout'].splitlines()})
    known={'19000','19002','19004','19006','19008','19010','19012','19014','19449','19595','19601','19602','19612','19613'}
    records={i:cmd(['scontrol','show','job','-o',i]) for i in sorted(set(ids)|known)}
    scripts={i:cmd(['scontrol','write','batch_script',i,'-']) for i in ids}
    for i in ids:
        assert records[i]['returncode']==0 and scripts[i]['returncode']==0,(i,records[i],scripts[i])
    dump('jobs-'+tag,dict(queue=q,jobs=records,scripts=scripts,active_ids=ids))
    return ids,records,scripts
def df():
    v=cmd(['df','-B1','/share']);assert v['returncode']==0;return dict(raw=v['stdout'],available=int(v['stdout'].splitlines()[1].split()[3]))
def preflight():
    rows=list(csv.DictReader((B/'candidates.csv').open()))
    allowed=[r for r in rows if r['类别']=='a 原始推理输出' and r['建议'] in ['可删','保留一个审计样本后可删']]
    roots=sorted({r['路径'] for r in allowed},key=len,reverse=True)
    ids,records,scripts=jobs('preflight')
    deps=read('dependency-paths.json');texts=read('evidence-texts.json');jsons=read('evidence-json.json');csvs=read('evidence-csv.json')
    sources={s for v in deps.values() for s in v}
    changed=[];fresh={}
    for p in sources:
        if p in texts and p.endswith(('.py','.sh','.sbatch','.toml')):
            fresh[p]=Path(p).read_text(errors='replace')
            if fresh[p]!=texts[p]:changed.append(p)
    # Fresh batch scripts must be the same job entrypoints as inventoried; new jobs fail closed.
    jobroots=[str(R/x) for x in ['experiments/nibr2-double-long-20261011-v1','experiments/j-error-decomposition-20261012-v2','experiments/cri3-wide-degrees-20261012-v1']]
    assert all(any(x in records[i]['stdout'] or x in scripts[i]['stdout'] for x in jobroots) for i in ids), 'unknown active job; review needed'
    assert not changed,('dependency scripts changed',changed)
    depfiles=set();depdirs=set(jobroots)
    for p in deps:
        if p in [str(R),'/share/lws','/data','/share','/tmp']:continue
        if Path(p).is_file():depfiles.update([p,str(Path(p).resolve())])
        elif Path(p).is_dir() and any(t in p for t in ['/runtime','/model','/params','/states','/graph','cache','/training','/code']):depdirs.add(p)
    # Re-read current active configurations and manifests, including final preservation hashes.
    for jr in jobroots:
        for directory,ds,fs in os.walk(jr,followlinks=False):
            ds[:]=[x for x in ds if x not in ['outputs','params','states','jax-cache','training-jax-cache','speedup-telemetry','training-tmp','runtime','site-packages','__pycache__']]
            for n in fs:
                pp=Path(directory)/n
                if pp.suffix in ['.py','.sh','.sbatch','.toml','.json'] and pp.stat().st_size<30*2**20:
                    tt=pp.read_text(errors='replace');fresh[str(pp)]=tt
                    for v in re.findall(r'/share/lws/[^\s\"\'<>;,\)\]\}]+',tt):
                        v=v.rstrip(':')
                        if Path(v).is_file():depfiles.add(str(Path(v).resolve()))
                        elif Path(v).is_dir() and v not in [str(R),'/share/lws']:depdirs.add(v)
    dump('dependency-review',dict(active_ids=ids,unchanged_dependency_sources=sorted(fresh),protected_files=sorted(depfiles),protected_directories=sorted(depdirs)))
    # Recover inventory-time hashes, including SYNC_MANIFEST hashes captured in evidence-json.
    hashes=defaultdict(list)
    def walk(v,src):
        if isinstance(v,dict):
            for k,x in v.items():
                p=k if k.startswith(str(R)+'/') else '/share/lws/'+k if k.startswith('projects/xdeeph/') else ''
                h=x if isinstance(x,str) else x.get('sha256','') if isinstance(x,dict) else ''
                if p and isinstance(h,str) and re.fullmatch('[a-f0-9]{64}',h):hashes[p].append((h,src))
                walk(x,src)
        elif isinstance(v,list):
            for x in v:walk(x,src)
    for p,v in jsons.items():walk(v,p)
    checks=read('analysis-checks.json');regen=read('regeneration-checks.json');review={};protected={};skip=[]
    for root in roots:
        ch=checks[root]; rp=ch['report']; primary=[]
        for p,v in csvs.items():
            if not under(p,root):continue
            rel=Path(p).relative_to(root).parts
            if 'reference-bootstrap' in root or 'robust-implied' in root:
                if rel[0]!='completed-results':continue
            elif 'bs1-test' in root:
                if len(rel)!=1:continue
            primary.append(p)
        problems=[]; detail=[]
        for p in [rp]+primary:
            if not Path(p).is_file() or Path(p).stat().st_size==0:problems.append('missing/empty '+p);continue
            h=sha(p);baselines=hashes.get(p,[])
            if p==rp and p in texts:baselines=baselines+[(hashlib.sha256(texts[p].encode()).hexdigest(),'evidence-texts.json full text')]
            if not baselines or not all(h==a for a,s in baselines):problems.append('missing/mismatched inventory SHA256 '+p)
            n=None
            if p.endswith('.csv'):
                with open(p,newline='') as f:n=sum(1 for _ in csv.DictReader(f))
                if n!=csvs[p]['rows']:problems.append('row count mismatch '+p)
            detail.append(dict(path=p,sha256=h,rows=n,inventory_rows=csvs.get(p,{}).get('rows'),inventory_hashes=baselines))
            protected[p]=dict(sha256=h,kind='analysis')
        if not ch['complete'] or not primary:problems.append('analysis completeness not established')
        review[root]=dict(inventory_check=ch,analysis=detail,problems=problems)
        if problems:skip.append(dict(experiment=root,reason='; '.join(problems)))
        print('ANALYSIS',root,'OK' if not problems else problems,flush=True)
    # Use complete inventory raw-file enumeration for audit coverage; candidates are intersected later.
    bs=str(R/'experiments/bs1-test-remeasure-20261010');ref=str(R/'results/NiBr2/reference-bootstrap-multicurve-20261009-v1');rob=str(R/'results/NiBr2/robust-implied-exchange-20261010-v1');fp=str(R/'experiments/fp64-mechanism-20261009')
    def owner(p):return next((r for r in roots if under(p,r)),None)
    def group(p,root):
        a=p[len(root)+1:].split('/')
        if root in [ref,rob]:return root+'/'+a[0]+'/'+a[1]
        if root==fp:return root+'/'+('/'.join(a[:3]) if a[0]=='scaling' else 'crossing')
        if root.startswith(bs) and a[0]=='jobs':return root+'/jobs/'+re.sub(r'--bs\d+.*$','',a[1])
        return p.split('/outputs/')[0]
    def sid(p):
        a=Path(p).parts;s=a[a.index('dft')+1] if 'dft' in a else Path(p).parent.name
        return next((x for x in s.split('__') if re.fullmatch(r'\d+(?:_\d+)?',x)),s.split('__')[0])
    raw={};inputfiles=set()
    with gzip.open(B/'files.tsv.gz','rt') as f:
        next(f)
        for line in f:
            size,blocks,mt,ino,nlink,cat,orig,p=line.rstrip('\n').split('\t',7);root=owner(p)
            if not root:continue
            if cat.startswith(('b','c')):inputfiles.add(p)
            if cat.startswith('a') or (cat.startswith('f') and Path(p).suffix in ['.npy','.npz'] and any(x in Path(p).name for x in ['raw-batch','raw-predict','prewrite','output-'])):
                raw[p]=dict(root=root,model=group(p,root),structure=sid(p),inventory_bytes=int(size),inode=int(ino),mtime=float(mt))
    selected=defaultdict(set)
    for a in read('audit-samples.json'):
        if a['experiment'] in roots:selected[(a['experiment'],a['model_or_job'])].add(a['structure'])
    with (C/'a-class-audit-samples-20261010.csv').open() as f:
        for a in csv.DictReader(f):
            p=a['path']
            if p in raw:
                v=raw[p];selected[(v['root'],v['model'])].add(v['structure'])
    # Conservatively keep both old and inventoried structure where choices differ.
    audits={p:v for p,v in raw.items() if v['structure'] in selected[(v['root'],v['model'])]}
    plan={}
    with gzip.open(B/'candidate-files.tsv.gz','rt') as f:
        for v in csv.DictReader(f,delimiter='\t'):
            p=v['path'];root=owner(p)
            if v['category']=='a' and root and p not in audits:plan[p]=raw[p]
    skippedroots={x['experiment'] for x in skip};inodepaths=defaultdict(list);dedup=defaultdict(int);auditrows=[]
    for p,v in plan.items():
        st=os.lstat(p);assert stat.S_ISREG(st.st_mode) and not Path(p).is_symlink()
        assert st.st_size==v['inventory_bytes'] and st.st_ino==v['inode'],('raw file changed',p)
        assert st.st_size>0
        v.update(size_bytes=st.st_size,allocated_bytes=st.st_blocks*512,device=st.st_dev,nlink=st.st_nlink,mtime_ns=st.st_mtime_ns)
        inodepaths[(st.st_dev,st.st_ino)].append(p)
        if p in depfiles or str(Path(p).resolve()) in depfiles or any(under(p,d) for d in depdirs):
            skip.append(dict(experiment=v['root'],path=p,reason='current job dependency'));skippedroots.add(v['root'])
    for key,paths in inodepaths.items():
        v=plan[paths[0]]
        if len(paths)==v['nlink']:dedup[v['root']]+=v['allocated_bytes']
        else:
            for p in paths:skip.append(dict(experiment=plan[p]['root'],path=p,reason='retained hard link; no confirmed release'));skippedroots.add(plan[p]['root'])
    for root in roots:
        for p in regen[root]['graphs']+regen[root]['sources']:
            pp=Path(p);assert pp.exists(),('missing graph/model',p)
            if pp.is_dir():
                for dr,ds,fs in os.walk(pp,followlinks=False):
                    for n in fs:inputfiles.add(str(Path(dr)/n))
            else:inputfiles.add(p)
    allprotect={**{p:dict(kind='input_or_checkpoint') for p in inputfiles},**{p:dict(kind='audit') for p in audits},**protected}
    allprotect[str(R/'HANDOFF.md')]=dict(kind='handoff')
    last=time.monotonic()
    for i,(p,v) in enumerate(allprotect.items(),1):
        st=Path(p).stat();assert st.st_size>0 or v['kind']=='input_or_checkpoint',(p,'empty protected file')
        v.update(sha256=sha(p),size_bytes=st.st_size)
        if time.monotonic()-last>20:print('PROTECTED HASH',i,'/',len(allprotect),p,flush=True);last=time.monotonic()
    for p,v in audits.items():
        auditrows.append(dict(path=p,size_bytes=allprotect[p]['size_bytes'],experiment=v['root'],model=v['model'],structure=v['structure'],sha256=allprotect[p]['sha256'],analysis_results=';'.join(x['path'] for x in review[v['root']]['analysis'])))
    out=[]
    for p,v in plan.items():
        if v['root'] not in skippedroots:out.append(dict(path=p,size_bytes=v['size_bytes'],allocated_bytes=v['allocated_bytes'],experiment=v['root'],model=v['model'],analysis_results=';'.join(x['path'] for x in review[v['root']]['analysis']),device=v['device'],inode=v['inode'],mtime_ns=v['mtime_ns']))
    csvwrite(P+'deletion-'+D+'.csv',['path','size_bytes','allocated_bytes','experiment','model','analysis_results','device','inode','mtime_ns'],out)
    csvwrite(P+'audit-samples-'+D+'.csv',['path','size_bytes','experiment','model','structure','sha256','analysis_results'],auditrows)
    dump('protected-before',allprotect);dump('analysis-review',review);dump('skipped',skip)
    summary=dict(candidate_rows=len(allowed),row_sum_bytes=sum(int(x['可腾空间_字节']) for x in allowed),deduplicated_potential_bytes=sum(dedup.values()),by_experiment=dict(dedup),approved_deletion_bytes=sum(x['allocated_bytes'] for x in out),approved_deletion_files=len(out),audit_files=len(auditrows),audit_groups=len(selected),df_before=df(),protected_files=len(allprotect))
    dump('preflight',summary);print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
def execute():
    pre=json.loads((C/(P+'preflight-'+D+'.json')).read_text());prot=json.loads((C/(P+'protected-before-'+D+'.json')).read_text());rev=json.loads((C/(P+'analysis-review-'+D+'.json')).read_text())
    plan=list(csv.DictReader((C/(P+'deletion-'+D+'.csv')).open()));groups=defaultdict(list)
    allowed=[r['路径'] for r in csv.DictReader((B/'candidates.csv').open()) if r['类别']=='a 原始推理输出' and r['建议'] in ['可删','保留一个审计样本后可删']]
    for v in plan:groups[v['experiment']].append(v)
    def verify(paths):
        last=time.monotonic()
        def one(p):
            assert Path(p).is_file() and sha(p)==prot[p]['sha256'],('protected file changed',p)
            return p
        with ThreadPoolExecutor(max_workers=2) as pool:
            for i,p in enumerate(pool.map(one,paths),1):
                if time.monotonic()-last>20:print('VERIFY',i,'/',len(paths),p,flush=True);last=time.monotonic()
    expected=json.loads((C/(P+'jobs-preflight-'+D+'.json')).read_text())['active_ids']
    jobbaseline=json.loads((C/(P+'jobs-preflight-'+D+'.json')).read_text())
    sourcebaseline=read('evidence-texts.json')
    dependency_sources={s for v in read('dependency-paths.json').values() for s in v}
    logpath=C/(P+'deletion-'+D+'-log.csv')
    with logpath.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['experiment','deleted_files','released_allocated_bytes','df_available_delta_bytes','analysis_exists_unchanged']);w.writeheader();f.flush();os.fsync(f.fileno())
        for root,items in groups.items():
            ids,rec,scr=jobs('before-'+Path(root).name)
            assert set(ids)<=set(expected),('new active jobs',ids)
            for i in ids:assert scr[i]['stdout']==jobbaseline['scripts'][i]['stdout'],('batch script changed',i)
            for p in dependency_sources:
                if p in sourcebaseline and p.endswith(('.py','.sh','.sbatch','.toml')):
                    assert Path(p).read_text(errors='replace')==sourcebaseline[p],('dependency source changed',p)
            analyses=[x['path'] for x in rev[root]['analysis']];verify(analyses)
            before=df();released=0;count=0
            for v in items:
                p=v['path'];st=os.lstat(p)
                assert stat.S_ISREG(st.st_mode) and st.st_dev==int(v['device']) and st.st_ino==int(v['inode']) and st.st_size==int(v['size_bytes']) and st.st_mtime_ns==int(v['mtime_ns']),(p,'changed')
                assert p not in prot and any(under(p,r) for r in allowed)
                os.unlink(p);assert not os.path.lexists(p);released+=int(v['allocated_bytes']);count+=1
            verify(analyses);after=df()
            w.writerow(dict(experiment=root,deleted_files=count,released_allocated_bytes=released,df_available_delta_bytes=after['available']-before['available'],analysis_exists_unchanged=True));f.flush();os.fsync(f.fileno())
            print('DELETED',root,count,released,flush=True)
    verify(prot);assert all(not os.path.lexists(v['path']) for v in plan)
    final=dict(df_after=df(),deleted_files=len(plan),deleted_allocated_bytes=sum(int(x['allocated_bytes']) for x in plan),all_protected_hashes_unchanged=True)
    dump('final',final);print(json.dumps(final,indent=2),flush=True)
if __name__=='__main__':
    try:preflight() if sys.argv[1]=='preflight' else execute() if sys.argv[1]=='execute' else sys.exit('unknown mode')
    except Exception as e:dump('error',dict(mode=sys.argv[1],error=repr(e)));raise
