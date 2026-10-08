#!/share/lws/environments/deeph/bin/python
"""A1 isolated noise-source experiment; retained checkpoints/inputs are read-only."""
from __future__ import annotations
import sys
from pathlib import Path
if not __package__:
    sys.path.insert(0,str(next(p for p in Path(__file__).resolve().parents if (p/'common').is_dir())))
import argparse
import csv
import hashlib
import io
import itertools
import json
import math
import os
import runpy
import shlex
import shutil
import socket
import subprocess
import time
import tomllib
import zipfile
from datetime import datetime,timezone
import numpy as np
from common.paths import checkpoint_binding,input_path,project_root
from evaluation.smoothness.infer import config_text,slice_graph_cache,required_graph_fields
from evaluation.smoothness.inputs import digest,to_cartesian,from_cartesian,directions,rotate
from evaluation.smoothness.score import npy,partitions,masked,unpack
from evaluation.smoothness.metrics import frobenius
from evaluation.smoothness.noise_baseline import projection
from evaluation.directional_benchmark_inputs import (
    to_cartesian as spectral_cartesian,from_cartesian as spectral_serialize,
    tangent_basis,rotate_in_plane,npy_bytes,
)

ROOT=project_root()
EXPERIMENT=ROOT/'experiments/a1-noise-source'
SUMMARY=ROOT/'results/summaries/a1-noise-source'
PROTOCOL='a1-noise-source-v1'
PYTHON='/share/lws/environments/deeph/bin/python'
RUNTIME='/share/lws/environments/deeph-xlafix/bin/python'
DEEPh='/share/lws/environments/deeph-xlafix/bin/deeph'
GUARD=ROOT/'tmp/smoke-g128-xlafix-20261005/runtime'
SCRIPT=Path(__file__).resolve()
FLAGS='--xla_gpu_enable_command_buffer= --xla_gpu_enable_cublaslt=false'
NODE='qdd10nb24a10g1'
MODELS=(('CrI3','capacity-scan-gaussian-n160-long'),('CrI3','capacity-scan-bessel-n12-long'),
        ('NiBr2','capacity-scan-gaussian-n96-long'),('NiBr2','retrain-20261002-basis-gaussian-default128-long'),
        ('NiBr2','capacity-scan-gaussian-n160-long'))
ENV_KEYS=('XLA_FLAGS','JAX_ENABLE_X64','JAX_PLATFORMS','JAX_PLATFORM_NAME','CUDA_VISIBLE_DEVICES',
          'JAX_COMPILATION_CACHE_DIR','JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES','OMP_NUM_THREADS',
          'OPENBLAS_NUM_THREADS','SLURM_JOB_ID','SLURM_JOB_NODELIST','PYTHONPATH')

def stamp():return datetime.now(timezone.utc).isoformat()
def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.writing');tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(path)
def read(path):return json.loads(Path(path).read_text())
def csv_read(path):
    with Path(path).open(newline='') as f:return list(csv.DictReader(f))
def csv_write(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def model_root(material,run):return ROOT/'results'/material/PROTOCOL/run
def focal(material):return '20_7' if material=='CrI3' else '256'

def settings():
    cases=[dict(name='N0',graph='zero40'),dict(name='N1',graph='zero1',processes=10),
           dict(name='N2',graph='zero10',deterministic=True),dict(name='N3',graph='zero10',float_type='fp64'),
           dict(name='N4',graph='zero10',cpu=True)]
    cases += [dict(name=f'N5-d{d}-sym{int(s)}',graph='zero10',diffusion=d,symmetrize=s)
              for d in (1,2,4) for s in (False,True)]
    cases += [dict(name=f'N6-edge{e}',graph='zero10',edge_budget=e) for e in (4096,16384)]
    cases += [dict(name=f'N6-batch{b}',graph='zero10',batch_size=b) for b in (2,4)]
    cases.append(dict(name='N0-closure',graph='closure30',materials=['NiBr2']))
    return cases

def array_comparison(a,b):
    return {'dtype_equal':str(a.dtype)==str(b.dtype),'shape_equal':a.shape==b.shape,
            'byte_equal':a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes(),
            'max_abs_difference':float(np.max(np.abs(a.astype(np.complex128)-b.astype(np.complex128)))) if a.dtype.kind not in 'US' and a.shape==b.shape else None,
            'left_sha256':digest(a),'right_sha256':digest(b)}

def angle_between(a,b):
    # atan2 stays accurate for tiny input serialization errors.
    return float(np.rad2deg(np.arctan2(np.linalg.norm(np.cross(a,b)),np.dot(a,b))))

def input_audit(material,manifest,source):
    audit={'material':material,'source_graph':str(source),'source_sha256':file_hash(source),'structures':[]}
    with zipfile.ZipFile(source) as z:
        fields=required_graph_fields(manifest)
        for structure in manifest['structures']:
            sid=str(structure['structure_id']);indices=[i for i,r in enumerate(manifest['profiles']['zero']['records']) if str(r['source_id'])==sid]
            base={f:npy(z,f'{indices[0]}:{f}.npy') for f in fields}
            comparisons=[]
            for a,b in itertools.combinations(indices,2):
                comparisons.append({'left_index':a,'right_index':b,'fields':{
                    f:array_comparison(npy(z,f'{a}:{f}.npy'),npy(z,f'{b}:{f}.npy')) for f in fields}})
            target=int(structure['target_magnetic_atom']);m=base['magmom'];v=to_cartesian(m)
            target0=v[target];t=directions(target0)['tangent_1'];roundtrip=[]
            records=[r for r in manifest['profiles']['perturbations']['records'] if str(r['source_id'])==sid and r['direction'] in ('tangent_1','tangent_2')]
            for r in records:
                vector,theta=rotate(target0,directions(target0)[r['direction']],float(r['absolute_step']),int(r['sign']))
                changed=v.copy();changed[target]=vector
                serialized=from_cartesian(m,changed)
                output=m.copy();output[target,1:]=serialized[target,1:]
                actual=to_cartesian(output)[target]
                roundtrip.append({'state_id':r['state_id'],'requested_signed_angle_deg':float(np.rad2deg(theta)),
                                  'magnitude_error':float(np.linalg.norm(actual)-np.linalg.norm(target0)),
                                  'angle_error_deg':angle_between(vector,actual),
                                  'requested_vs_actual_angle_error_deg':angle_between(target0,actual)-abs(float(np.rad2deg(theta)))})
            entry={'structure_id':sid,'zero_comparisons':comparisons,'perturbation_roundtrip':roundtrip}
            if material=='NiBr2':
                cart=spectral_cartesian(m);_,tangent,_=tangent_basis(cart[target]);endpoints=[]
                for angle in (0.,360.):
                    rotated=cart.copy();rotated[target]=rotate_in_plane(cart[target],tangent,angle)
                    endpoints.append(spectral_serialize(m,rotated))
                entry['closure']={'magmom_0_vs_360':array_comparison(*endpoints),
                                  'zero_vs_rotation_0':array_comparison(m,endpoints[0]),
                                  'zero_vs_rotation_0_cartesian_max_abs':float(np.max(abs(spectral_cartesian(m)-spectral_cartesian(endpoints[0])))),
                                  'metadata_note':'structure_id differs by design; all physical fields compared independently; zero/rotation-0 can differ by spherical angle representation.'}
            audit['structures'].append(entry)
    return audit

def prepare_inputs(material,manifest):
    folder=EXPERIMENT/'inputs'/material
    source=input_path(manifest['profiles']['zero']['graph_path'])
    audit=input_audit(material,manifest,source)
    save(folder/'input-audit.json',audit)
    sid=focal(material);records=manifest['profiles']['zero']['records']
    original={str(s['structure_id']):next(i for i,r in enumerate(records) if str(r['source_id'])==str(s['structure_id']) and r['name']=='zero-a') for s in manifest['structures']}
    profiles={}
    for name,structures,count in [('zero10',[sid],10),('zero1',[sid],1),('zero40',list(original),10)]:
        ids=[f'{s}__a1-zero-{j:02d}' for s in structures for j in range(count)]
        indices=[original[s] for s in structures for _ in range(count)]
        dataset=f'A1-{material}-{name}';graph=folder/name/'graph'/f'{dataset}.infer-{manifest["graph_type"]}.memory.npz'
        if not graph.exists():slice_graph_cache(source,graph,indices,ids)
        with zipfile.ZipFile(source) as a,zipfile.ZipFile(graph) as b:
            for j,index in enumerate(indices):
                for field in required_graph_fields(manifest):
                    if field!='structure_id' and a.read(f'{index}:{field}.npy')!=b.read(f'{j}:{field}.npy'):
                        raise RuntimeError('Replicated graph physical payload changed')
        profiles[name]={'graph_path':str(graph),'sha256':file_hash(graph),'dataset':dataset,
                        'records':[{'state_id':s,'structure_id':s.split('__')[0],'kind':'zero','replicate':j%count} for j,s in enumerate(ids)]}
    if material=='NiBr2':
        dataset=f'A1-{material}-closure30';graph=folder/'closure30/graph'/f'{dataset}.infer-HSwithM.memory.npz'
        index=original[sid]
        with zipfile.ZipFile(source) as z:
            m=npy(z,f'{index}:magmom.npy');v=spectral_cartesian(m);target=next(int(s['target_magnetic_atom']) for s in manifest['structures'] if str(s['structure_id'])==sid)
            _,t,_=tangent_basis(v[target]);moments={}
            for angle in (0,360):
                changed=v.copy();changed[target]=rotate_in_plane(v[target],t,angle)
                moments[str(angle)]=spectral_serialize(m,changed)
            moments['pseudo360']=moments['0'].copy()
        ids=[f'{sid}__a1-closure-{kind}-{j:02d}' for kind in moments for j in range(10)]
        if not graph.exists():
            slice_graph_cache(source,graph,[index]*30,ids)
            # Build a new archive, replacing only this task's generated magmom records.
            revised=graph.with_suffix('.prepared.npz')
            with zipfile.ZipFile(graph) as a,zipfile.ZipFile(revised,'w',compression=zipfile.ZIP_STORED) as b:
                for info in a.infolist():
                    name=info.filename
                    if name.endswith(':magmom.npy') and name.split(':')[0].isdigit():
                        j=int(name.split(':')[0]);kind=list(moments)[j//10];b.writestr(name,npy_bytes(moments[kind]))
                    else:b.writestr(name,a.read(name))
            revised.replace(graph)
        profiles['closure30']={'graph_path':str(graph),'sha256':file_hash(graph),'dataset':dataset,
                               'records':[{'state_id':s,'structure_id':sid,'kind':kind,'replicate':j} for kind in moments for j,s in enumerate([f'{sid}__a1-closure-{kind}-{k:02d}' for k in range(10)])]}
    return {'material':material,'graph_type':manifest['graph_type'],'profiles':profiles,'input_audit':str(folder/'input-audit.json')}

def runtime_copy(material,run,binding):
    source=Path(binding['model_path']);text=(source/'train.toml').read_text();value=tomllib.loads(text)
    if material!='NiBr2' or 'vr_focus_size' in value.get('model',{}).get('advanced',{}):return str(source),[]
    dest=EXPERIMENT/'runtime-models'/material/run/'model'
    if not dest.exists():
        shutil.copytree(source,dest,copy_function=shutil.copy2)
        marker='[model.advanced]\n'
        if marker not in text:raise RuntimeError('Missing model advanced config')
        (dest/'train.toml').write_text(text.replace(marker,marker+'vr_focus_size = 256\n',1))
    expected=tomllib.loads(text);expected['model']['advanced']['vr_focus_size']=256
    if tomllib.loads((dest/'train.toml').read_text())!=expected:raise RuntimeError('Private adapter configuration mismatch')
    checked=[]
    for p in source.rglob('*'):
        if p.is_file() and p.name!='train.toml':
            other=dest/p.relative_to(source)
            if file_hash(p)!=file_hash(other):raise RuntimeError('Private checkpoint copy mismatch')
            checked.append({'path':str(p),'sha256':file_hash(p)})
    return str(dest),checked

def prepare():
    path=EXPERIMENT/'manifest.json'
    if path.exists():return read(path)
    EXPERIMENT.mkdir(parents=True,exist_ok=True);SUMMARY.mkdir(parents=True,exist_ok=True)
    plan={'protocol_id':PROTOCOL,'created':stamp(),'node':NODE,'repeats':10,'models':[],'inputs':{},'settings':settings(),
          'runtime':{'python':RUNTIME,'cli':DEEPh,'guard':str(GUARD),'default_XLA_FLAGS':FLAGS},'source_sha256':{}}
    for material,run in MODELS:
        source=ROOT/'results'/material/'se-taylor-v1'/run
        manifest=read(source/'manifest.json');binding=checkpoint_binding(material,run)
        for name in ('manifest.json','metrics-detail.csv','results.csv'):
            plan['source_sha256'][str(source/name)]=file_hash(source/name)
        if material not in plan['inputs']:plan['inputs'][material]=prepare_inputs(material,manifest)
        runtime,checks=runtime_copy(material,run,binding)
        plan['models'].append({'material':material,'run_id':run,'checkpoint':binding,'runtime_model':runtime,'runtime_copy_file_checks':checks})
    support=Path('/share/lws/environments/deeph-xlafix/lib/python3.12/site-packages/deepx/X3u5Suteil1K8OdGm/CONFIG_INFER_VALID.toml')
    if 'fp64' not in tomllib.loads(support.read_text())['system']['float_type']:raise RuntimeError('fp64 is not supported')
    plan['fp64_support']={'source':str(support),'sha256':file_hash(support),'configuration_support':True,'actual_dtype_verified_after_inference':True}
    for p in [ROOT/'HANDOFF.md',ROOT/'AGENTS.md',ROOT/'control/mappings/models.json',SCRIPT,GUARD/'sitecustomize.py']:
        plan['source_sha256'][str(p)]=file_hash(p)
    save(path,plan)
    (EXPERIMENT/'README.md').write_text('''# A1 零重复噪声来源

只执行 A1（N0–N6）与 N0 实测 σ 对 A0 的校准；不训练、不修改旧结果，不启动 A2 或完整 S2。
五模型、指定结构、checkpoint、输入 hash 和全部设置见 manifest.json。
N0 每模型覆盖全部四个正式结构，各十份字节相同的物理输入；其他设置在 CrI3 20_7 / NiBr2 256 重复十份。
结构 ID 是输出路由元数据，复制时变化；逐字段字节校验将其与物理张量分开。
N1 使用同一个单记录图（包含完全相同的 structure_id）启动十个独立进程。
N2 在当前修补版默认 XLA_FLAGS 上追加 deterministic_ops；N3 采用已确认受支持的 fp64 并启用 JAX_ENABLE_X64；N4 使用 CPU。
N5 为 diffusion_iterations 1/2/4 × symmetrize 关/开；N6 为 edge_budget 4096/16384 与 batch_size 2/4。
NiBr2 额外保存 0°、360°、复制 0° 的伪 360° 各十份默认推理，供闭合诊断共用。
噪声报告使用全部 45 个重复对的相对差均值/最大值及最大绝对差；σ 使用十重复复数逐元素样本方差（ddof=1）。
原始 HDF5、逐元素标准差、运行环境、JAX 配置、节点和 job id 全部保留。
N0 实测 σ 与历史 R 的组合属于跨运行校准，不自动代表历史运行的真实噪声；与原近似并列展示。
找不到或无法运行的设置保留失败日志与原因，不伪造十次成功或低噪声结论。
''')
    print(json.dumps({'status':'prepared','models':len(plan['models'])}),flush=True)
    return plan

def config_for(model,case,profile,output):
    text=config_text(model['material'],model['run_id'],case['name'],output,Path(model['runtime_model']),
                     inputs_dir=Path(profile['graph_path']).parent.parent,dataset=profile['dataset'])
    changes={'float_type = "fp32"':f'float_type = "{case.get("float_type","fp32")}"',
             'device = "gpu*1"':'device = "cpu*1"' if case.get('cpu') else 'device = "gpu*1"',
             'diffusion_iterations = 2':f'diffusion_iterations = {case.get("diffusion",2)}',
             'target_symmetrize = true':f'target_symmetrize = {str(case.get("symmetrize",True)).lower()}',
             'edge_budget = 8192':f'edge_budget = {case.get("edge_budget",8192)}',
             'batch_size = 1':f'batch_size = {case.get("batch_size",1)}'}
    for old,new in changes.items():
        if text.count(old)!=1:raise RuntimeError(f'Unexpected config template: {old}')
        text=text.replace(old,new)
    return text

def infer(config,receipt):
    """Run the existing native CLI while recording the actual runtime."""
    info={'started':stamp(),'config':str(config),'config_sha256':file_hash(config),'node':socket.gethostname(),
          'job_id':os.getenv('SLURM_JOB_ID','unknown'),'environment':{k:os.getenv(k,'unset') for k in ENV_KEYS},
          'python':sys.executable,'inference_source':str(SCRIPT),'inference_source_sha256':file_hash(SCRIPT)}
    save(receipt,info)
    sys.argv=[DEEPh,'infer',str(config)]
    try:runpy.run_path(DEEPh,run_name='__main__')
    finally:
        import jax
        info.update(finished=stamp(),jax_version=jax.__version__,jax_enable_x64=bool(jax.config.jax_enable_x64),
                    jax_cache_dir=str(jax.config.jax_compilation_cache_dir),devices=[str(d) for d in jax.devices()])
        save(receipt,info)

def noise_statistics(values):
    values=np.asarray(values)
    if len(values)<10 or not np.all(np.isfinite(values)):raise ValueError('At least ten finite repeats required')
    values=values.astype(np.complex128 if np.iscomplexobj(values) else np.float64)
    # Center before the variance calculation: identical fp64 predictions must
    # not acquire variance from summing their large common signal ten times.
    offsets=values-values[0]
    std=np.sqrt(np.var(offsets,axis=0,ddof=1))
    relative=[];max_abs=0.
    for a,b in itertools.combinations(values,2):
        diff=a-b;relative.append(frobenius(diff)/(0.5*(frobenius(a)+frobenius(b))+1e-12))
        max_abs=max(max_abs,float(np.max(abs(diff))))
    return {'repeats':len(values),'pairs':len(relative),'sigma':frobenius(std),
            'relative_noise_mean':float(np.mean(relative)),'relative_noise_max':float(np.max(relative)),
            'max_absolute_difference':max_abs},std

def summarize_case(model,case,profile,case_root,outputs):
    files={}
    for number,folder in enumerate(outputs):
        found=list(folder.rglob('hamiltonian_pred.h5'))
        for p in found:
            key=(number,p.parent.name)
            if key in files:raise RuntimeError('Ambiguous raw prediction')
            files[key]=p
    if len(files)!=len(profile['records'])*len(outputs):raise RuntimeError(f'Expected {len(profile["records"])*len(outputs)} raw predictions, got {len(files)}')
    graph=Path(profile['graph_path']);rows=[];means={};raw=[]
    with zipfile.ZipFile(graph) as z:
        for sid,kind in sorted({(r['structure_id'],r['kind']) for r in profile['records']}):
            selected=[(i,r) for i,r in enumerate(profile['records']) if r['structure_id']==sid and r['kind']==kind]
            i=selected[0][0]
            ei,ea,ek,sm,mask=[npy(z,f'{i}:{f}.npy') for f in ('edge_index','edge_attr','edge_key','shape_mask','mask')]
            partitions_masks=partitions(ei,ea,ek)
            partitions_masks['full_edges']=np.ones(len(ek),dtype=bool)
            values=[]
            for n in range(len(outputs)):
                for _,r in selected:
                    p=files[n,r['state_id']];values.append(unpack(p,sm,ek,check_hermitian=case.get('symmetrize',True)))
                    raw.append({'path':str(p),'sha256':file_hash(p),'structure_id':sid,'kind':kind,'process_index':n,'dtype':str(values[-1].dtype)})
            for partition,edges in partitions_masks.items():
                if partition=='nearest_neighbor':continue
                selected_values=np.stack([masked(v,sm&mask,edges) for v in values])
                stats,std=noise_statistics(selected_values)
                artifact=case_root/'elementwise_sigma'/f'{sid}-{kind}-{partition}.npz';artifact.parent.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(artifact,std=std,mean=np.mean(selected_values.astype(np.complex128),axis=0),
                                    valid_mask=(sm&mask)[edges],edge_key=ek[edges])
                rows.append({'material':model['material'],'run_id':model['run_id'],'setting':case['name'],
                             'structure_id':sid,'kind':kind,'partition':partition,**stats,'elementwise_std_path':str(artifact)})
                means[sid,kind,partition]=np.mean(selected_values.astype(np.complex128),axis=0)
    closure=[]
    if case['name']=='N0-closure':
        sid=focal(model['material'])
        for partition in ('full_canonical','onsite','hopping','full_edges'):
            for a,b in (('0','360'),('0','pseudo360')):
                x,y=means[sid,a,partition],means[sid,b,partition]
                closure.append({'material':model['material'],'run_id':model['run_id'],'partition':partition,
                                'left_kind':a,'right_kind':b,'mean_prediction_difference':frobenius(x-y),
                                'relative_mean_prediction_difference':frobenius(x-y)/(frobenius(x)+1e-12),
                                'max_abs_mean_prediction_difference':float(np.max(abs(x-y)))})
    csv_write(case_root/'noise.csv',rows);save(case_root/'raw-predictions.json',raw)
    if closure:csv_write(case_root/'closure.csv',closure)
    return rows

def run_case(material,run,name):
    plan=read(EXPERIMENT/'manifest.json');model=next(m for m in plan['models'] if m['material']==material and m['run_id']==run)
    case=next(c for c in plan['settings'] if c['name']==name)
    if case.get('materials') and material not in case['materials']:return
    folder=model_root(material,run)/'settings'/name
    if (folder/'status.json').exists() and read(folder/'status.json')['status'] in ('done','failed'):return
    folder.mkdir(parents=True,exist_ok=True)
    profile=plan['inputs'][material]['profiles'][case['graph']]
    if file_hash(profile['graph_path'])!=profile['sha256']:raise RuntimeError('Generated input graph changed')
    env=os.environ.copy();env['XLA_FLAGS']=FLAGS+(' --xla_gpu_deterministic_ops=true' if case.get('deterministic') else '')
    env['JAX_ENABLE_X64']='1' if case.get('float_type')=='fp64' else '0'
    if case.get('cpu'):env['JAX_PLATFORMS']='cpu'
    else:env.pop('JAX_PLATFORMS',None);env.pop('JAX_PLATFORM_NAME',None)
    outputs=[];started=stamp();failures=[]
    for i in range(case.get('processes',1)):
        proc=folder/f'process-{i:02d}';proc.mkdir(exist_ok=True);config=proc/'config.toml';output=proc/'outputs'
        text=config_for(model,case,profile,output)
        if config.exists() and config.read_text()!=text:raise RuntimeError('Refusing to change existing process configuration')
        config.write_text(text)
        with (proc/'inference.log').open('w') as log:
            result=subprocess.run([RUNTIME,str(SCRIPT),'infer','--config',str(config),'--receipt',str(proc/'provenance.json')],env=env,stdout=log,stderr=subprocess.STDOUT)
        outputs.append(output)
        if result.returncode:failures.append({'process':i,'returncode':result.returncode,'log':str(proc/'inference.log')})
        # A failed deterministic backend or precision attempt is a recorded incompatibility, not ten successful repeats.
        if result.returncode and case.get('processes',1)==1:break
    status={'material':material,'run_id':run,'setting':name,'started':started,'finished':stamp(),
            'checkpoint_epoch':model['checkpoint']['checkpoint_epoch'],'checkpoint_sha256':model['checkpoint']['checkpoint_sha256'],
            'graph_sha256':profile['sha256'],'graph_path':profile['graph_path'],'effective_case':case,'failures':failures}
    if not failures:
        try:
            rows=summarize_case(model,case,profile,folder,outputs)
            status.update(status='done',raw_predictions=len(profile['records'])*len(outputs),minimum_repeats=min(r['repeats'] for r in rows))
        except Exception as exc:status.update(status='failed',analysis_error=repr(exc))
    else:status['status']='failed'
    save(folder/'status.json',status);print(json.dumps(status,ensure_ascii=False),flush=True)

def cache_seed(model,directory):
    # Read-only copies of previously generated compilation caches; no cleanup.
    label=model['checkpoint']['basis_type'][0].upper()+str(model['checkpoint']['absolute_basis_num'])
    source=Path('/share/lws/cache/jax-deeph-xlafix/runs')/f'{model["material"]}-{label}-long'/'DTR'
    destination=directory/'jax-cache'
    if not destination.exists():
        if source.is_dir():shutil.copytree(source,destination,copy_function=shutil.copy2)
        else:destination.mkdir(parents=True)
    return destination,{'source':str(source),'source_exists':source.is_dir(),'destination':str(destination),'policy':'task-private copy; retained source cache read-only'}

def submit_job(model,cpu=False,pilot=False):
    directory=model_root(model['material'],model['run_id'])/'jobs'/('pilot-cpu' if pilot else 'cpu' if cpu else 'gpu')
    receipt=directory/'submission.json'
    if receipt.exists():return read(receipt)['job_id']
    directory.mkdir(parents=True,exist_ok=True)
    cache,cache_provenance=cache_seed(model,directory)
    cases=[c for c in settings() if bool(c.get('cpu'))==cpu and (not c.get('materials') or model['material'] in c['materials'])]
    commands=[shlex.join([RUNTIME,str(SCRIPT),'run-case','--material',model['material'],'--model',model['run_id'],'--setting',c['name']]) for c in cases]
    script=directory/'submit.sh'
    script.write_text(f'''#!/bin/bash
#SBATCH --job-name=a1-{model['material']}-{model['checkpoint']['absolute_basis_num']}-{'cpu' if cpu else 'gpu'}
#SBATCH --partition=gpu
#SBATCH --nodelist={NODE}
{'' if cpu else '#SBATCH --gres=gpu:1'}
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --chdir={ROOT}
#SBATCH --output=/share/lws/slurm/%x-%j.out
#SBATCH --error=/share/lws/slurm/%x-%j.err
set -euo pipefail
export TMPDIR={directory}/tmp
export TMP="$TMPDIR" TEMP="$TMPDIR" XDG_CACHE_HOME="$TMPDIR/cache" MPLCONFIGDIR="$TMPDIR/matplotlib"
export PYTHONPYCACHEPREFIX="$TMPDIR/pycache"
export JAX_ENABLE_COMPILATION_CACHE=true
export JAX_COMPILATION_CACHE_DIR={cache}
export JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none
export XLA_FLAGS='{FLAGS}'
export PYTHONPATH='{GUARD}:{ROOT}/code'
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$PYTHONPYCACHEPREFIX"
if command -v module >/dev/null 2>&1; then module load cuda/12.9; fi
'''+'\n'.join(commands)+'\n')
    subprocess.run(['bash','-n',str(script)],check=True)
    subprocess.run(['sbatch','--test-only',str(script)],check=True,capture_output=True)
    result=subprocess.run(['sbatch','--parsable',str(script)],check=True,text=True,capture_output=True)
    job=result.stdout.strip().split(';')[0]
    if not job.isdigit():raise RuntimeError('Invalid Slurm job response')
    save(receipt,{'job_id':job,'submitted':stamp(),'script':str(script),'cases':[c['name'] for c in cases],'cache':cache_provenance})
    print('submitted',job,model['material'],model['run_id'],'CPU' if cpu else 'GPU',flush=True)
    return job

def submit(pilot=False):
    plan=prepare()
    if pilot:return [submit_job(plan['models'][0],cpu=True,pilot=True)]
    check=model_root(*MODELS[0])/'settings/N4/status.json'
    if not check.exists() or read(check)['status']!='done':raise RuntimeError('CPU single-model/single-structure pilot must pass before batch submission')
    jobs=[]
    for model in plan['models']:
        jobs.append(submit_job(model))
        if (model['material'],model['run_id'])!=MODELS[0]:jobs.append(submit_job(model,cpu=True))
    save(EXPERIMENT/'batch-jobs.json',{'job_ids':jobs,'submitted':stamp()})
    return jobs

def report():
    plan=read(EXPERIMENT/'manifest.json');noise=[];statuses=[];closure=[]
    for model in plan['models']:
        for case in plan['settings']:
            if case.get('materials') and model['material'] not in case['materials']:continue
            folder=model_root(model['material'],model['run_id'])/'settings'/case['name'];p=folder/'status.json'
            if not p.exists():raise RuntimeError(f'Incomplete setting: {folder}')
            status=read(p);statuses.append(status)
            if status['status']=='done':
                noise+=csv_read(folder/'noise.csv')
                if (folder/'closure.csv').exists():closure+=csv_read(folder/'closure.csv')
    calibrated=[];a0=csv_read(ROOT/'results/summaries/a0-noise-baseline/verified/points.csv')
    for model in plan['models']:
        material,run=model['material'],model['run_id']
        zero=[r for r in noise if r['material']==material and r['run_id']==run and r['setting']=='N0' and r['kind']=='zero' and r['partition']=='full_canonical']
        if len(zero)!=4:raise RuntimeError(f'Missing N0 structure calibration: {material}/{run}')
        for prior in [p for p in a0 if p['material']==material and p['run_id']==run]:
            observed=next(r for r in zero if r['structure_id']==prior['structure_id']);sigma=float(observed['sigma']);factor=float(prior['projection_factor']);baseline=sigma*np.sqrt(factor)
            calibrated.append({'material':material,'run_id':run,'structure_id':prior['structure_id'],'direction':prior['direction'],
                               'historical_R':float(prior['R_measured']),'sigma_N0_measured':sigma,'sigma_old_proxy':float(prior['sigma']),
                               'R_noise_N0':float(baseline),'R_over_R_noise_N0':float(prior['R_measured'])/baseline if baseline else None,
                               'R_over_R_noise_proxy':float(prior['R_over_R_noise']),
                               'calibration_status':'cross_run_empirical_sigma' if baseline else 'N0_zero_variance_no_finite_ratio',
                               'repeats':int(observed['repeats'])})
    if len(calibrated)!=40:raise RuntimeError('Expected 40 calibrated A0 direction points')
    protected={}
    for name,expected in plan['source_sha256'].items():
        if file_hash(name)!=expected:raise RuntimeError(f'Retained input changed: {name}')
        protected[name]=expected
    SUMMARY.mkdir(parents=True,exist_ok=True)
    csv_write(SUMMARY/'noise.csv',noise);csv_write(SUMMARY/'a0-calibration.csv',calibrated)
    if closure:csv_write(SUMMARY/'closure.csv',closure)
    save(SUMMARY/'settings-status.json',statuses)
    final=[]
    for model in plan['models']:
        mat,run=model['material'],model['run_id'];sid=focal(mat)
        values=[r for r in noise if r['material']==mat and r['run_id']==run and r['structure_id']==sid and r['kind']=='zero' and r['partition']=='full_canonical']
        default=next(r for r in values if r['setting']=='N0')
        # N5 alters inference semantics and is diagnostic, never a recommended replacement.
        candidates=[r for r in values if not r['setting'].startswith('N5') and float(r['relative_noise_max'])<=1e-6]
        best=min(candidates,key=lambda r:float(r['relative_noise_max'])) if candidates else None
        cal=[r for r in calibrated if r['material']==mat and r['run_id']==run]
        ratios=[r['R_over_R_noise_N0'] for r in cal if r['R_over_R_noise_N0'] is not None]
        final.append({'material':mat,'run_id':run,'N0_relative_max':float(default['relative_noise_max']),
                      'N0_sigma_focal':float(default['sigma']),'low_noise_setting':best['setting'] if best else 'not_found',
                      'low_noise_relative_max':float(best['relative_noise_max']) if best else None,
                      'A0_proxy_median':float(np.median([r['R_over_R_noise_proxy'] for r in cal])),
                      'A0_N0_median':float(np.median(ratios)) if len(ratios)==8 else None,
                      'A0_finite_calibrated_points':len(ratios),
                      'failed_settings':sum(s['status']!='done' for s in statuses if s['material']==mat and s['run_id']==run)})
    csv_write(SUMMARY/'models.csv',final)
    save(SUMMARY/'provenance.json',{'protocol_id':PROTOCOL,'completed':stamp(),'manifest':str(EXPERIMENT/'manifest.json'),
                                   'manifest_sha256':file_hash(EXPERIMENT/'manifest.json'),'source_sha256':protected,
                                   'raw_prediction_policy':'all raw HDF5 and elementwise std retained',
                                   'caveat':'N0 sigma measured in a new runtime; historical R unchanged; no independence or stationarity claim'})
    lines=['# A1 噪声来源与 A0 校准','',
           '| 材料 / 模型 | N0 相对差最大值 | N0 σ（指定结构） | 低噪声候选 | A0 近似中位数 | A0 实测 σ 中位数 | 失败设置 |',
           '|---|---:|---:|---|---:|---:|---:|']
    for r in final:
        fmt=lambda x:'未定义（零方差）' if x is None else f'{x:.6g}'
        lines.append(f'| {r["material"]} / {r["run_id"]} | {fmt(r["N0_relative_max"])} | {fmt(r["N0_sigma_focal"])} | {r["low_noise_setting"]} | {fmt(r["A0_proxy_median"])} | {fmt(r["A0_N0_median"])} | {r["failed_settings"]} |')
    lines+=['','一句话结论：以本次重复推理实测结果区分输入表示差异、同进程噪声与跨进程差异；低噪声候选仅适用于已测结构，历史 A0 的跨运行校准不单独证明真实物理信号。','',
            '## 证据与限制','',
            '- noise.csv 保存 N0–N6 的 full_canonical、onsite、hopping 和 full_edges 统计；N5 仅诊断，不用于推荐替换正式推理。',
            '- 相对差按全部重复对计算，分母为两份 H 的 Frobenius 范数均值；σ 是十重复的逐元素复数样本标准差的 Frobenius 范数。',
            '- 原始 HDF5、SHA256、逐元素标准差和运行 provenance 均保留在逐模型设置目录。N2/N3 失败不算作十次成功。',
            '- 输入审计在实验 inputs/<material>/input-audit.json，比较结构 ID 以外的所有物理字段并单独报告球坐标与笛卡尔差异。',
            '- NiBr2 的 0°、360° 与伪 360° 各十份默认推理另存 closure.csv；未扩展到全圈重复谱或开始其他 S2 工作。',
            '- σ=0 表示此设置下十次重复未检测到变化；不以无穷大比值认定真实信号。',
            '- 历史 R 不重测，N0 σ 来自本次默认 patched 运行；跨运行设置一致性、噪声平稳性和独立性仍限制 A0 校准解释。',
            '- 不训练、不修改已有正式结果，完成 A1 后停止。','']
    text='\n'.join(lines);(SUMMARY/'results.md').write_text(text);(EXPERIMENT/'results.md').write_text(text)
    save(SUMMARY/'acceptance.json',{'status':'completed_with_recorded_incompatibilities' if any(s['status']!='done' for s in statuses) else 'passed',
                                  'models':5,'A0_calibrated_direction_points':40,'minimum_successful_repeats':min(int(r['repeats']) for r in noise),
                                  'settings':len(statuses),'failed_settings':sum(s['status']!='done' for s in statuses),
                                  'sources_unchanged':True,'next_task_started':False})
    print(text)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('prepare','submit-pilot','submit','run-case','infer','report','status'))
    p.add_argument('--material');p.add_argument('--model');p.add_argument('--setting');p.add_argument('--config',type=Path);p.add_argument('--receipt',type=Path)
    a=p.parse_args()
    if a.command=='prepare':prepare()
    elif a.command=='submit-pilot':submit(True)
    elif a.command=='submit':submit()
    elif a.command=='run-case':run_case(a.material,a.model,a.setting)
    elif a.command=='infer':infer(a.config,a.receipt)
    elif a.command=='report':report()
    else:
        for mat,run in MODELS:
            for f in sorted((model_root(mat,run)/'settings').glob('*/status.json')):
                r=read(f);print(mat,run,r['setting'],r['status'])
if __name__=='__main__':main()
