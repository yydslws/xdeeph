"""Isolated 2026-10-09 input precision and physical-scale follow-up."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import copy, json, zipfile, shlex, subprocess, os
import numpy as np
from evaluation import a3_fp64 as a
from evaluation.smoothness import inputs as inp, score
from evaluation.directional_benchmark_inputs import to_cartesian, from_cartesian, npy_bytes, read_npy
from evaluation.spectral_s2 import write_graph, output_index, RUNTIME_PYTHON, PYTHON
from common.paths import file_sha256

ROOT=a.ROOT
CONTROL=ROOT/'control/fp64-x64in-followup-20261009'
PROTOCOL='se-taylor-v1-fp64-x64in'

def save(p,v): a.save_json(p,v)

def prepare(run, pilot=False):
    old=a.read(ROOT/'results/CrI3/se-taylor-v1-fp64'/run/'manifest.json')
    out=ROOT/'results/CrI3'/PROTOCOL/(run+'-cpu-pilot' if pilot else run)
    if (out/'manifest.json').exists(): return out
    m=copy.deepcopy(old)
    m['metric_version']=PROTOCOL; m['metric']['version']=PROTOCOL
    m['inference']['magmom_dtype']='float64'
    structures=m['structures'][:1] if pilot else m['structures']
    m['structures']=structures
    original=Path(old['combined_graph'])
    with zipfile.ZipFile(original) as z:
        groups=[]
        for profile in ('zero','perturbations'):
            records=[]; moments=[]; indices=[]
            for s in structures:
                sid=s['structure_id']; target=s['target_magnetic_atom']
                zi=next(i for i,r in enumerate(old['combined_records']) if r['source_id']==sid and r['profile']=='zero')
                template=read_npy(z,f'{zi}:magmom.npy').astype(np.float64)
                vec=to_cartesian(template); directions=inp.directions(vec[target])
                for i,r in enumerate(old['combined_records']):
                    if r['source_id']!=sid or r['profile']!=profile: continue
                    r=copy.deepcopy(r); changed=vec.copy()
                    if profile=='zero': moment=template.copy()
                    else:
                        if r['direction']=='radial': changed[target]+=r['sign']*r['absolute_step']*directions['radial']
                        else: changed[target], angle=inp.rotate(vec[target],directions[r['direction']],r['absolute_step'],r['sign'])
                        moment=template.copy(); moment[target,1:]=from_cartesian(template,changed)[target,1:]
                    r['actual_delta']=float(np.linalg.norm(to_cartesian(moment)[target]-vec[target]))
                    r['magmom_sha256']=inp.digest(moment)
                    records.append(r); moments.append(moment); indices.append(i)
            graph=out/'inputs'/profile/'graph'/f'CrI3-x64in-{profile}.infer-HwithM.memory.npz'
            # Copy per-structure geometry via merge_graph, then replace only magmom.
            a.merge_graph(graph,[(original,[(i,r) for i,r in zip(indices,records)])])
            replacement=graph.with_suffix('.rewrite.npz')
            with zipfile.ZipFile(graph) as src, zipfile.ZipFile(replacement,'w',compression=zipfile.ZIP_STORED) as dst:
                for name in src.namelist():
                    payload=npy_bytes(moments[int(name.split(':')[0])]) if name.endswith(':magmom.npy') else src.read(name)
                    dst.writestr(name,payload)
            replacement.replace(graph)
            m['profiles'][profile].update(graph_path=str(graph),input_dir=str(graph.parent.parent),dataset_name=f'CrI3-x64in-{profile}',records=records,state_count=len(records))
            groups.append((graph,[(i,r) for i,r in enumerate(records)]))
    graph=out/'inputs/combined/graph/CrI3-x64in.infer-HwithM.memory.npz'
    records=a.merge_graph(graph,groups)
    m.update(combined_graph=str(graph),combined_graph_sha256=file_sha256(graph),combined_records=records,
             input_regeneration='float64 spherical template; same structures, tangent construction and exact signed chord steps',source_fp64_manifest=str(ROOT/'results/CrI3/se-taylor-v1-fp64'/run/'manifest.json'))
    save(out/'manifest.json',m)
    directory=out/'job'; directory.mkdir()
    config=a.infer_config(directory,'CrI3',run,m['runtime_model'],graph,'CrI3-x64in')
    if pilot: config.write_text(config.read_text().replace('device = "gpu*1"','device = "cpu"'))
    command=shlex.join([RUNTIME_PYTHON,str(a.ns.SCRIPT),'infer','--config',str(config),'--receipt',str(directory/'runtime.json')])
    command+='\n'+shlex.join([PYTHON,str(Path(__file__).resolve()),'score',str(out)])
    a.job_script(directory,'x64in-'+run,command,out/'jax-cache',not pilot)
    return out

def scoring(out):
    m=a.read(out/'manifest.json'); run=m['formal_row']['run_id']
    runtime=a.read(out/'job/runtime.json'); assert runtime['jax_enable_x64']
    index=output_index(out/'job',[r['state_id'] for r in m['combined_records']])
    for path in index.values():
        with a.h5py.File(path) as h: assert str(h['entries'].dtype)=='complex128'
    zero={r['state_id']:index[r['state_id']] for r in m['profiles']['zero']['records']}
    perturb={r['state_id']:index[r['state_id']] for r in m['profiles']['perturbations']['records']}
    details=[]
    for s in m['structures']: details+=score.score_structure(out,m,run,s['structure_id'],zero,perturb)['details']
    a.write_csv(out/'metrics-detail.csv',details)
    tangent=[r for r in details if r['direction'].startswith('tangent')]
    summary={p:float(np.mean([float(r['se']) for r in tangent if r['partition']==p])) for p in score.PARTITIONS}
    save(out/'summary.json',summary); print(json.dumps(summary),flush=True)

if __name__=='__main__':
    if sys.argv[1]=='pilot': print(prepare('capacity-scan-gaussian-n96',True))
    elif sys.argv[1]=='score': scoring(Path(sys.argv[2]))
    elif sys.argv[1]=='all':
        plan=[]
        for row in a.rows(ROOT/'results/summaries/basis-size-comparison/CrI3.csv'):
            out=prepare(row['run_id']); script=out/'job/submit.sh'
            job=subprocess.run(['sbatch','--parsable',str(script)],check=True,capture_output=True,text=True).stdout.strip()
            plan.append({'run':row['run_id'],'out':str(out),'job':job}); save(CONTROL/'inference-submission.json',plan)
            print(row['run_id'],job,flush=True)
