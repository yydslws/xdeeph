"""One-time, explicit-manifest cleanup authorized on 2026-10-10."""
import csv, hashlib, json, os, re, stat, subprocess, sys, time
from collections import defaultdict, Counter
from pathlib import Path

ROOT = Path('/share/lws/projects/xdeeph')
OUT = ROOT / 'control/cleanup'
MANIFEST = OUT / 'a-class-deletion-20261010.csv'
REVIEW = OUT / 'a-class-group-review-20261010.json'
JOURNAL = OUT / 'a-class-execution-20261010.jsonl'
FIELDS = ['path','size_bytes','allocated_bytes','device','inode','nlink','mtime_ns','category','experiment','model','structure','analysis_results','action']

def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2))

def queue():
    result = subprocess.run(['squeue','-u','lws','-h','-o','%i|%T|%Z|%o'], check=True, text=True, capture_output=True)
    return result.stdout

def check_queue():
    q = queue()
    for line in q.splitlines():
        fields = line.split('|')
        if len(fields) != 4 or 'control/basis-seeds-followup-20261010-v1/' not in fields[3]:
            raise RuntimeError('Job set changed or contains an unreviewed job: '+line)
    return q

def digest(p):
    h = hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def rows(p):
    assert Path(p).stat().st_size > 0, p
    with open(p,newline='') as f: result = list(csv.DictReader(f))
    assert result, 'Empty result table: '+str(p)
    return result

def jread(p): return json.loads(Path(p).read_text())

def record(p, category, experiment, model='', structure='', evidence=(), action='delete'):
    p = Path(p)
    assert p.resolve() == p.absolute(), 'Symlink path: '+str(p)
    s = p.lstat()
    assert stat.S_ISREG(s.st_mode)
    return dict(path=str(p),size_bytes=s.st_size,allocated_bytes=s.st_blocks*512,
                device=s.st_dev,inode=s.st_ino,nlink=s.st_nlink,mtime_ns=s.st_mtime_ns,
                category=category,experiment=experiment,model=model,structure=structure,
                analysis_results=';'.join(map(str,evidence)),action=action)

def sid(p): return Path(p).parent.name.split('__',1)[0]

def plan():
    assert not MANIFEST.exists(), 'Never overwrite an existing deletion manifest'
    save('a-class-job-snapshot-before-20261010.json',dict(queue=check_queue(),free_bytes=os.statvfs('/share').f_bavail*os.statvfs('/share').f_frsize))
    groups = jread(REVIEW)
    planned=[]; retained=[]; skipped=[]; proofs={}; reviewed=[]
    # These trees are read by active followup jobs or contain their preserved source analyses.
    protected = ['basis-size-comparison','basis-seeds-followup','dtr-seed-variance','reference-bootstrap','robust-implied','energy-population','energy-validation','heisenberg-reference','dft-label-audit']
    energy_table = ROOT/'results/summaries/checkpoint-learning-20261010-v1/structure-energies-and-MAE.csv'
    energy_rows = rows(energy_table)
    def proof(paths):
        for p in paths:
            assert Path(p).stat().st_size > 0
            proofs[str(p)] = digest(p)
    for key, group in sorted(groups.items()):
        exp=ROOT/key; kind=exp.name
        if any(x in key for x in protected):
            skipped.append(dict(directory=str(exp),reason='保留活动/排队作业所用实验及历史依赖（保守按整个实验保留）',raw_files=len(group['raw'])))
            continue
        models=defaultdict(list)
        if kind=='checkpoint-learning-20261010-v1':
            verification=jread(exp/'verification.json')
            assert verification.get('complete') and verification.get('all_required_work_complete')
            for p in group['raw']:models[Path(p).relative_to(exp).parts[1]].append(p)
        elif kind in ('se-taylor-v1','se-taylor-v1-fp64','se-taylor-v1-fp64-x64in','spec-rough-v1-s1-reanalysis','directional-response-v1'):
            for p in group['raw']:
                parts=Path(p).relative_to(exp).parts
                model=parts[2] if kind=='spec-rough-v1-s1-reanalysis' else parts[0]
                models[model].append(p)
        else:
            skipped.append(dict(directory=str(exp),reason='未建立逐模型的完整分析覆盖核验；保留全部原始输出',raw_files=len(group['raw'])))
            continue
        exp_count=0
        for model, paths in sorted(models.items()):
            try:
                evidence=[]; covered=set()
                if kind=='checkpoint-learning-20261010-v1':
                    md=exp/'points'/model; summary=jread(md/'summary.json')
                    evidence=[exp/'verification.json',md/'summary.json',exp/'checkpoint-summary.csv']
                    if summary['material']=='NiBr2':
                        er=[x for x in energy_rows if x['label']==summary['label'] and int(x['epoch'])==summary['epoch'] and x['mode']==summary['mode']]
                        assert len(er)==400 and len({x['structure_id'] for x in er})==400
                        for x in er:
                            for field in ['MAE','DFT_valence','prediction_valence','Ni_onsite_valence','Br_onsite_valence']:
                                assert x[field] and __import__('math').isfinite(float(x[field]))
                        covered={x['structure_id'] for x in er};evidence += [energy_table,exp/'band-exchange-Huber.csv',exp/'onsite-contributions.csv']
                    else:
                        vr=rows(md/'validation-MAE.csv');dr=rows(md/'DTR-details.csv')
                        assert len(vr)==196 and len(dr)==8
                        covered={x['structure_id'] for x in vr+dr};evidence += [md/'validation-MAE.csv',md/'DTR-details.csv']
                elif kind=='spec-rough-v1-s1-reanalysis':
                    md=exp/'models'/model
                    assert jread(exp/'status.json')['status']=='done'
                    analysis=jread(md/'analysis.json');assert analysis['status']=='done'
                    rr=rows(md/'power_spectra.csv');covered={x['structure_id'] for x in rr}
                    assert set(paths).issubset(set(analysis['prediction_files']))
                    evidence=[exp/'status.json',md/'analysis.json',md/'power_spectra.csv',md/'closure_comparison.csv']
                else:
                    md=exp/model
                    if kind=='directional-response-v1':md=md/'gated-20261001'
                    rr=rows(md/'metrics-detail.csv');covered={x['structure_id'] for x in rr}
                    evidence=[md/'metrics-detail.csv']
                    if kind in ('se-taylor-v1','se-taylor-v1-fp64'):
                        result=rows(md/'results.csv');assert all(x['status']=='done' for x in result)
                        evidence.append(md/'results.csv')
                    elif kind=='se-taylor-v1-fp64-x64in':
                        summary=jread(md/'summary.json');assert 'full_canonical' in summary
                        evidence.append(md/'summary.json')
                        assert len({(x['structure_id'],x['direction']) for x in rr})==12
                    else:
                        # Each structure must have all twelve azimuth/step path combinations.
                        for s in covered:
                            assert len({x['path_id'] for x in rr if x['structure_id']==s})>=12
                assert {sid(p) for p in paths}.issubset(covered), 'Raw structure absent from analysis'
                for p in evidence:
                    if str(p).endswith('.csv'):rows(p)
                proof(evidence)
                existing=[]
                for p in paths:
                    if Path(p).exists():existing.append(p)
                assert existing, 'No remaining raw outputs'
                audit=min(sid(p) for p in existing)
                local=[]; keep=[]
                for p in sorted(existing):
                    assert Path(p).name=='hamiltonian_pred.h5'
                    action='retain_audit' if sid(p)==audit else 'delete'
                    item=record(p,'raw_hamiltonian',key,model,sid(p),evidence,action)
                    (keep if action=='retain_audit' else local).append(item)
                assert keep
                planned+=local;retained+=keep;exp_count+=len(local)
                reviewed.append(dict(experiment=key,model=model,audit_structure=audit,audit_files=len(keep),delete_files=len(local),analysis_results=list(map(str,evidence))))
            except (AssertionError,KeyError,ValueError,FileNotFoundError) as e:
                skipped.append(dict(directory=str(exp/model),reason='完整性核验未通过: '+str(e),raw_files=len(paths)))
        print('REVIEW',key,exp_count,'files eligible',flush=True)
    # Only explicit uv storage and recognizable JAX compilation cache blobs.
    cache_paths=[]
    with open(OUT/'a-class-inventory-paths-20261010.txt') as f:
        for line in f:
            p=line.rstrip('\n'); bn=p.rsplit('/',1)[-1]
            if p.startswith('/share/lws/cache/uv/'):
                cache_paths.append((p,'uv_cache'))
            elif (p.startswith('/share/lws/cache/jax-deeph-xlafix/') or
                  any(p.startswith(str(ROOT/'tmp'/x)+'/') for x in ['jax','jax-cache','jax-ab-20261003'])) and bn.startswith('jit_') and bn.endswith(('-cache','-atime')):
                cache_paths.append((p,'jax_cache'))
    for p,category in cache_paths:
        try:planned.append(record(p,category,'cache',evidence=()))
        except (FileNotFoundError,AssertionError):pass
    save('a-class-analysis-proofs-20261010.json',proofs)
    save('a-class-reviewed-models-20261010.json',reviewed)
    save('a-class-skipped-20261010.json',skipped + [dict(directory=str(ROOT/'tmp'),reason='活动训练使用 TMPDIR、pycache、cache、matplotlib 和 smoke runtime；除核实的 JAX 编译 blob 外不清理'),dict(directory=str(ROOT/'experiments'),reason='实验目录原始输出未建立完整性/审计分组核验，文档全部保留')])
    with open(OUT/'a-class-audit-samples-20261010.csv','x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(retained);f.flush();os.fsync(f.fileno())
    planned.sort(key=lambda x:(0 if x['category']!='raw_hamiltonian' else 1,x['experiment'],x['path']))
    with open(MANIFEST,'x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(planned);f.flush();os.fsync(f.fileno())
    summary={}
    for category in sorted({x['category'] for x in planned}):
        rr=[x for x in planned if x['category']==category]
        summary[category]=dict(files=len(rr),logical_bytes=sum(x['size_bytes'] for x in rr))
    save('a-class-plan-summary-20261010.json',summary)
    print(json.dumps(summary,indent=2),flush=True)

def supplement():
    """Append additional model reviews; preserve the original manifest rows."""
    assert MANIFEST.exists() and not JOURNAL.exists()
    check_queue()
    groups=jread(REVIEW);reviewed=jread(OUT/'a-class-reviewed-models-20261010.json')
    proofs=jread(OUT/'a-class-analysis-proofs-20261010.json')
    skipped=jread(OUT/'a-class-skipped-20261010.json')
    done={(x['experiment'],x['model']) for x in reviewed};new=[];keep=[];recovered=set()
    for key,group in sorted(groups.items()):
        kind=Path(key).name
        if kind not in ('checkpoint-learning-20261010-v1','directional-response-v1'):continue
        exp=ROOT/key;models=defaultdict(list)
        for p in group['raw']:
            parts=Path(p).relative_to(exp).parts
            models[parts[1] if kind=='checkpoint-learning-20261010-v1' else parts[0]].append(p)
        for model,paths in sorted(models.items()):
            if (key,model) in done:continue
            try:
                if kind=='checkpoint-learning-20261010-v1':
                    md=exp/'points'/model;summary=jread(md/'summary.json');assert summary['material']=='CrI3'
                    verification=jread(exp/'verification.json');assert verification['complete'] and verification['all_required_work_complete']
                    vr=rows(md/'validation-MAE.csv');dr=rows(md/'DTR-details.csv');assert len(vr)==196
                    tangents=[x for x in dr if x['partition']=='full_canonical' and x['direction'] in ('tangent_1','tangent_2')]
                    assert len(tangents)==8 and len({(x['structure_id'],x['direction']) for x in tangents})==8
                    assert len({(x['structure_id'],x['direction'],x['partition']) for x in dr})==48
                    covered={x['structure_id'] for x in vr+dr}
                    evidence=[exp/'verification.json',md/'summary.json',md/'validation-MAE.csv',md/'DTR-details.csv',exp/'checkpoint-summary.csv']
                else:
                    md=exp/model/'gated-20261001';quality=jread(md/'quality.json')
                    assert quality['status']=='complete' and quality['coverage']=='complete'
                    rr=rows(md/'metrics-detail.csv');report=rows(md/'report.csv');assert len(rr)==len(report)
                    covered={x['structure_id'] for x in rr}
                    for s in covered:
                        sub=[x for x in rr if x['structure_id']==s and x['partition']=='full_canonical']
                        assert len({(x['path_id'],float(x['scale_deg'])) for x in sub})==8
                    evidence=[md/'metrics-detail.csv',md/'report.csv',md/'report.json',md/'quality.json']
                assert {sid(p) for p in paths}.issubset(covered)
                for p in evidence:
                    assert p.stat().st_size>0
                    proofs[str(p)]=digest(p)
                existing=[p for p in paths if Path(p).exists()];assert existing
                audit=min(sid(p) for p in existing);local=[];auditrows=[]
                for p in sorted(existing):
                    action='retain_audit' if sid(p)==audit else 'delete'
                    item=record(p,'raw_hamiltonian',key,model,sid(p),evidence,action)
                    (auditrows if action=='retain_audit' else local).append(item)
                assert auditrows;new+=local;keep+=auditrows
                reviewed.append(dict(experiment=key,model=model,audit_structure=audit,audit_files=len(auditrows),delete_files=len(local),analysis_results=list(map(str,evidence))))
                recovered.add(str(exp/model))
            except (AssertionError,KeyError,ValueError,FileNotFoundError) as e:
                print('SUPPLEMENT SKIP',key,model,str(e),flush=True)
        print('SUPPLEMENT REVIEW',key,'cumulative additional files',len(new),flush=True)
    with MANIFEST.open('a',newline='') as f:
        csv.DictWriter(f,fieldnames=FIELDS).writerows(new);f.flush();os.fsync(f.fileno())
    with (OUT/'a-class-audit-samples-20261010.csv').open('a',newline='') as f:
        csv.DictWriter(f,fieldnames=FIELDS).writerows(keep);f.flush();os.fsync(f.fileno())
    save('a-class-analysis-proofs-20261010.json',proofs)
    save('a-class-reviewed-models-20261010.json',reviewed)
    save('a-class-skipped-20261010.json',[x for x in skipped if x['directory'] not in recovered])
    print('APPENDED',len(new),'deletions;',len(keep),'audit files',flush=True)

def execute():
    assert not JOURNAL.exists(), 'Use reviewed recovery rather than rerunning deletion'
    check_queue()
    proofs=jread(OUT/'a-class-analysis-proofs-20261010.json')
    for p,h in proofs.items():assert digest(p)==h,'Analysis changed: '+p
    data=list(csv.DictReader(MANIFEST.open()))
    retained=list(csv.DictReader((OUT/'a-class-audit-samples-20261010.csv').open()))
    for row in retained:
        s=Path(row['path']).lstat();assert s.st_size==int(row['size_bytes']) and s.st_mtime_ns==int(row['mtime_ns'])
    batches=defaultdict(list)
    for row in data:batches[(row['category'],row['experiment'])].append(row)
    with JOURNAL.open('x') as journal:
        def log(obj):
            journal.write(json.dumps(obj,ensure_ascii=False)+'\n');journal.flush()
            if obj['event'] in ('batch_complete','finished'):os.fsync(journal.fileno())
        for (category,experiment),batch in batches.items():
            check_queue();before=os.statvfs('/share');before=before.f_bavail*before.f_frsize
            deleted=0;logical=0;allocated_released=0
            for row in batch:
                p=Path(row['path']);assert p.resolve()==p.absolute()
                if category=='raw_hamiltonian':assert p.name=='hamiltonian_pred.h5' and '/results/' in str(p)
                else:assert str(p).startswith('/share/lws/cache/uv/') or (p.name.startswith('jit_') and p.name.endswith(('-cache','-atime')))
                s=p.lstat()
                assert stat.S_ISREG(s.st_mode) and s.st_size==int(row['size_bytes']) and s.st_ino==int(row['inode']) and s.st_mtime_ns==int(row['mtime_ns']), 'File changed: '+str(p)
                # Log each intent before unlink; never traverse or recursively remove directories.
                log(dict(event='unlink_intent',path=str(p),size_bytes=s.st_size,nlink=s.st_nlink))
                p.unlink();deleted+=1;logical+=s.st_size
                if s.st_nlink==1:allocated_released+=s.st_blocks*512
                log(dict(event='unlinked',path=str(p)))
            after=os.statvfs('/share');after=after.f_bavail*after.f_frsize
            obj=dict(event='batch_complete',category=category,experiment=experiment,deleted_files=deleted,logical_bytes=logical,allocated_bytes_released=allocated_released,free_before=before,free_after=after,time=time.time())
            log(obj);print(json.dumps(obj,ensure_ascii=False),flush=True)
        for row in retained:assert Path(row['path']).is_file()
        for p,h in proofs.items():assert digest(p)==h
        final=os.statvfs('/share')
        log(dict(event='finished',free_bytes=final.f_bavail*final.f_frsize,queue=check_queue(),audit_structures=len(jread(OUT/'a-class-reviewed-models-20261010.json')),audit_files=len(retained)))

if __name__=='__main__':
    {'plan':plan,'supplement':supplement,'execute':execute}[sys.argv[1]]()
