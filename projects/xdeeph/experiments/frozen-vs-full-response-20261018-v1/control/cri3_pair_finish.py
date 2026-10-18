"""Explicit append-only recovery; saved scalars only, no inference imports.

Failed receipts and node-local scratch are retained. Recovery acceptance is a
separate audited record, never a claim that failed scratch was cleaned.
"""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu', JAX_ENABLE_X64='1',
                  OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
import csv
import hashlib
import json
import math
import shutil
import sys
import traceback
from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np
from supplementary_analysis import regression, ci

E = Path(__file__).resolve().parents[1]
C = E/'control'
O = E/'cri3-pair-finish'
CR = ['CrI3-G160-long-seed42', 'CrI3-B16-long-seed42']
NI = ['NiBr2-G96-long', 'NiBr2-B20-long']
HASHES = {}
ACTUAL = {}

def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()

def digest(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(8*2**20), b''):
            h.update(b)
    return h.hexdigest()

def track(p):
    p = Path(p).resolve()
    h = digest(p)
    assert str(p) not in HASHES or HASHES[str(p)] == h, ('changed during recovery', str(p))
    HASHES[str(p)] = h
    return h

def read(p):
    track(p)
    return json.loads(Path(p).read_text())

def save(p, value):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix+'.new')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    tmp.replace(p)

def csvread(p):
    track(p)
    return list(csv.DictReader(Path(p).open()))

def csvwrite(p, rows):
    with Path(p).open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

def checked_source(path, expected):
    if path not in ACTUAL:
        ACTUAL[path] = track(path)
    assert ACTUAL[path] == expected, ('protected source mismatch', path, expected, ACTUAL[path])

def cache_key(m, source, sid, manifest):
    graph = '/data/home/deeph/work/xDeepH/CrI3/graph/CrI3-mag.train-HwithM.memory.npz'
    data = dict(material='CrI3', source=source if source=='DFT' else m['id'], id=sid,
                graph_sha256=manifest[graph], model_hashes={q:h for q,h in manifest.items()
                if source!='DFT' and q.startswith(m['source_model']+'/')}, k=8, nelec=280,
                method_sha256=manifest[str(C/'response_core.py')])
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()

def recover(stage=500):
    assert read(C/'predeclared-append-only-check.json')['passed']
    pre = (C/'predeclared.md').read_bytes(); new = track(C/'predeclared.md')
    # Historical jobs captured several versions during successive append-only amendments.
    prefixes = {hashlib.sha256(pre[:i]).hexdigest():i for i in range(len(pre)+1)
                if i==len(pre) or (i and pre[i-1:i]==b'\n')}
    models = {m['id']:m for m in read(C/'models.json')}
    manifest = read(C/'sha256-before.json')
    for path,h in manifest.items():
        if ('/checkpoints/CrI3/' in path or '/overlap/' in path or
            path.endswith('/CrI3-mag.train-HwithM.memory.npz') or
            path==str(C/'response_core.py')):
            checked_source(path,h)
    accepted, plan, transitions = [], [], {}
    for model in CR:
        m = models[model]
        tasks = read(C/f'pair-tasks-CrI3-{stage}.json')
        for task in tasks:
            root = E/f'pairs-{stage}'/model/task['id']
            sp, rp = root/'statistics.json', root/'run/receipt.json'
            try:
                d, r = read(sp), read(rp)
                assert d == read(root/'run/statistics.json'), 'statistics copy differs'
                assert d['model']==model and d['material']=='CrI3' and d['id1']==task['id']
                assert d['partners']==task['partners'] and d['stage']==stage and d['k']==8
                cfg=r['configuration']
                assert cfg['system']['device']=='cpu' and cfg['system']['float_type']=='fp64'
                assert cfg['data']['dataloader']['batch_size']==1
                assert r['runtime']['jax_enable_x64'] and all('cpu' in x for x in r['runtime']['devices'])
                assert r['status']=='done' or ('source modified' in r.get('reason','') and 'predeclared.md' in r['reason'])
                hashes = dict(read(root/'protection/sha256-before.json'))
                hashes.update(r['source_hashes'])
                for path,h in hashes.items():
                    if path==str(C/'predeclared.md'):
                        assert h in prefixes, ('historical predeclared is not a byte prefix',h)
                        transitions[h]=dict(old_sha256=h, old_prefix_bytes=prefixes[h], new_sha256=new,
                                            reason='仅追加事后 amendment，原预设未变')
                    elif path==r['graph']['path'] and Path(path).is_relative_to(Path(r['scratch'])):
                        # This is a generated node-local subset, not a persistent input.
                        # Successful original jobs deleted it. Verify its recorded
                        # hash and provenance against the persistent source graph,
                        # selected task, source model, and unchanged writer code.
                        assert h==r['graph']['sha256'] and r['graph']['size']>0
                        assert r['manifest']['records']==[dict(state_id=task['id'],source_id=task['id'],kind='sampled_response_endpoint')]
                        assert r['model']['source']==m['source_model'] and r['runtime'].get('finished')
                    else:
                        checked_source(path,h)
                assert set(d['sources']) == ({'model','DFT'} if model==CR[0] else {'model'})
                for source, data in d['sources'].items():
                    owner = 'CrI3-DFT' if source=='DFT' else model
                    cp = E/'pair-energy-cache'/owner/(task['id']+'.json')
                    cached=read(cp)
                    assert cached['key']==data['key']==cache_key(m,source,task['id'],manifest)
                    for k,v in cached.items():
                        assert data[k]==v, ('source endpoint cache differs',k)
                    assert len(data['frozen_energy_eV'])==len(task['partners'])==len(data['frozen_gap_eV'])
                    assert all(math.isfinite(x) for x in [data['full_energy_eV'],data['full_gap_eV'],
                               *data['frozen_energy_eV'],*data['frozen_gap_eV']])
                    for sid in task['partners']:
                        endpoint=read(E/'pair-energy-cache'/owner/(sid+'.json'))
                        assert endpoint['key']==cache_key(m,source,sid,manifest)
                        assert math.isfinite(endpoint['full_energy_eV']) and math.isfinite(endpoint['full_gap_eV'])
                accepted.append(dict(root=str(root), model=model, id1=task['id'], partners=task['partners'],
                    pairs=len(task['partners']), previously_done=r['status']=='done',
                    statistics_sha256=HASHES[str(sp)], receipt_sha256=HASHES[str(rp)],
                    new_predeclared_sha256=new, input_hashes_verified=True, endpoint_cache_verified=True,
                    numerical_recomputation=False, scratch_deleted=r.get('scratch_deleted',False),
                    node_local_scratch_preserved=r.get('node_local_scratch_preserved',r.get('scratch')),
                    accepted_at=now()))
            except (AssertionError, OSError, ValueError, KeyError) as ex:
                plan.append(dict(model=model, stage=stage, task=task, root=str(root), reason=str(ex)))
    save(C/'cri3-pair-rebaseline.json',dict(checked_at=now(),new_sha256=new,
         reason='仅追加事后 amendment，原预设未变', transitions=list(transitions.values()), hash_protection=True))
    save(O/f'recompute-plan-{stage}.json',plan)
    save(O/f'verified-tasks-{stage}.json',accepted)
    assert not plan, ('missing/corrupt results require recomputation; no unchecked acceptance',len(plan))
    # No old receipt, statistics, completion, or scratch is rewritten.
    for row in accepted:
        if not row['previously_done']:
            save(Path(row['root'])/'recovery-acceptance.json',row)
    save(O/f'recovery-summary-{stage}.json',dict(checked_at=now(),models={m:dict(
        saved_pairs=sum(r['pairs'] for r in accepted if r['model']==m),
        previously_accepted_pairs=sum(r['pairs'] for r in accepted if r['model']==m and r['previously_done']),
        recovered_pairs=sum(r['pairs'] for r in accepted if r['model']==m and not r['previously_done']),
        recovered_tasks=sum(r['model']==m and not r['previously_done'] for r in accepted)) for m in CR},
        numerical_recomputation=False, original_receipts_preserved=True, scratch_cleanup=False))
    return accepted

def pairs(mat,model,stage,verified):
    selected=csvread(C/f'pairs-sampled-{mat}-{stage}.csv')
    frozen={}
    for source,owner in [('model',model),('DFT',CR[0] if mat=='CrI3' else NI[0])]:
        lookup={}
        for phase in ([500] if stage==500 else [500,2000]):
            for t in read(C/f'pair-tasks-{mat}-{phase}.json'):
                root=E/f'pairs-{phase}'/owner/t['id']
                if mat=='CrI3':
                    assert str(root) in verified
                else:
                    assert read(root/'completion.json')['done'] and read(root/'run/receipt.json')['scratch_deleted']
                d=read(root/'statistics.json')
                for sid,v in zip(d['partners'],d['sources'][source]['frozen_energy_eV'],strict=True):
                    assert (t['id'],sid) not in lookup
                    lookup[t['id'],sid]=v
        frozen[source]=lookup
    rows=[]
    for r in selected:
        a,b=r['id1'],r['id2']; row=dict(id1=a,id2=b,geometry=int(r['geometry']))
        for source,owner in [('model',model),('DFT',mat+'-DFT')]:
            e1,e2=[read(E/'pair-energy-cache'/owner/(sid+'.json'))['full_energy_eV'] for sid in [a,b]]
            ef=frozen[source][a,b]
            row.update({source+'_relax_meV':(e2-ef)*1000,source+'_frozen_meV':(ef-e1)*1000,
                        source+'_net_meV':(e2-e1)*1000})
        rows.append(row)
    return rows

def analyze(model,stage,rows):
    names=sorted({r[k] for r in rows for k in ['id1','id2']});lookup={s:i for i,s in enumerate(names)}
    a,b=[np.array([lookup[r[k]] for r in rows]) for k in ['id1','id2']]
    out=dict(model=model,stage=stage,pairs=len(rows),configurations=len(names),geometry_groups=len({r['geometry'] for r in rows}))
    rng=np.random.default_rng(20261018)
    weights=[]
    for _ in range(2000):
        n=np.bincount(rng.integers(0,len(names),len(names)),minlength=len(names));weights.append(n[a]*n[b])
    for target in ['relax','net']:
        x,y=[np.array([r[s+'_'+target+'_meV'] for r in rows],np.float64) for s in ['DFT','model']]
        samples=[regression(x,y,w) for w in weights]
        out[target]=dict(regression=regression(x,y),configuration_CI95=ci(samples),
            inclusion_only_CI95=ci([regression(x,y,w>0) for w in weights]),valid_bootstrap=sum(v is not None for v in samples))
    out['signed_relax_over_frozen']={}
    for source in ['DFT','model']:
        n,d=[np.array([r[source+'_'+target+'_meV'] for r in rows]) for target in ['relax','frozen']]
        v=n[d!=0]/d[d!=0]
        out['signed_relax_over_frozen'][source]=dict(zip(['Q1','median','Q3'],np.quantile(v,[.25,.5,.75]).tolist()),
            negative=int(sum(v<0)),positive=int(sum(v>0)),zero=int(sum(v==0)),zero_denominator=int(sum(d==0)))
    csvwrite(O/f'{model}-{stage}-pairs.csv',rows)
    save(O/f'{model}-{stage}.json',out)
    return out

def main():
    assert os.environ.get('SLURM_JOB_ID'), 'Numerical analysis must run in a CPU Slurm allocation'
    O.mkdir(exist_ok=True)
    track(Path(__file__));track(C/'supplementary_analysis.py')
    initial_bytes=sum(p.stat().st_size for p in E.rglob('*') if p.is_file())
    assert initial_bytes<10*2**30
    accepted=recover(500); verified={r['root'] for r in accepted}
    results=[analyze(m,500,pairs('CrI3' if m in CR else 'NiBr2',m,500,verified)) for m in NI+CR]
    decisions=[]
    for r in results:
        lo,hi=r['relax']['configuration_CI95']['slope']
        decisions.append(dict(model=r['model'],CI95=[lo,hi],slope_CI_width=hi-lo,expand=hi-lo>.1))
    save(C/'cri3-configuration-stage-decision.json',dict(checked_at=now(),stage=500,
        rule='relax slope 95% configuration bootstrap interval width > 0.1 only; user authorized amendment to decision basis',
        bootstrap='2000, seed=20261018; endpoint multiplicity product n_i*n_j',
        decisions=decisions,CrI3_expand=any(r['expand'] for r in decisions if r['model'] in CR),
        NiBr2_results_read_only=True))
    save(O/'results-500.json',results)
    save(O/'sha256-start.json',HASHES)
    after={p:digest(p) for p in HASHES}
    assert after==HASHES,'Input changed during recovery'
    save(O/'sha256-end.json',dict(checked_at=now(),all_unchanged=True,files=after))
    save(O/'execution.json',dict(checked_at=now(),done=True,stage=500,job_id=os.environ['SLURM_JOB_ID'],
        added_bytes=sum(p.stat().st_size for p in E.rglob('*') if p.is_file())-initial_bytes,
        share_limit_bytes=10*2**30,share_free_bytes=shutil.disk_usage('/share').free,
        CPU=True,float_type='fp64',batch_size=1,training=False,new_DFT=False,inference=False))
    print(json.dumps(dict(results=results,decisions=decisions),ensure_ascii=False),flush=True)

if __name__=='__main__':
    try:
        main()
    except BaseException:
        save(O/'failure.json',dict(checked_at=now(),traceback=traceback.format_exc(),automatic_retries=0))
        raise
