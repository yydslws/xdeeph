import json,hashlib,tomllib,copy,math,shutil,re,ast
from pathlib import Path
R=Path('/share/lws/projects/xdeeph');E=R/'experiments/nibr2-depth5-short-20261013-v1';C=E/'control'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
 return h.hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
source=R/'runs/NiBr2/runs-v3/capacity-scan-gaussian-n96/config.toml';split=R/'checkpoints/NiBr2/capacity-scan-gaussian-n96/dataset_split.json';graph=R/'code/NiBr2/graph/NiBr2-mag.train-HSwithM.memory.npz'
models=[R/'tmp/runtime-models/NiBr2/capacity-scan-gaussian-n96-model',R/'checkpoints/NiBr2/capacity-scan-gaussian-n96/model',R/'checkpoints/NiBr2/capacity-scan-gaussian-n96-long/model']
for seed in [43,44]:
 d=R/f'control/energy-validation-20261009-v1/second-batch-cachefixed/NiBr2-G96-short-seed{seed}';models+=list(d.glob('outputs/*/model'))
paths=[R/'HANDOFF.md',graph,source,split,R/'runs/NiBr2/runs-v3/capacity-scan-gaussian-n96-long/config.toml']
for m in models:paths += [p for p in m.rglob('*') if p.is_file()]+[p for p in [m.parent/'dataset_split.json',m.parent/'deepx.log'] if p.exists()]
paths=sorted(set(paths))
if not (E/'preservation-check.json').exists():save(E/'preservation-check.json',dict(phase='start',files={str(p):dict(bytes=p.stat().st_size,start_sha256=sha(p)) for p in paths}))
(E/'inputs/graph').mkdir(parents=True,exist_ok=True)
for name,target in [('graph/'+graph.name,graph),('dft',R/'code/NiBr2/dft'),('.jax_jit_cache',C/'jax-cache')]:
 p=E/'inputs'/name
 if not p.exists() and not p.is_symlink():p.symlink_to(target,target_is_directory=name in ['dft','.jax_jit_cache'])
for n in ['jax-cache','runtime','mpl','xdg-cache']: (C/n).mkdir(exist_ok=True)
(E/'dataset_split.json').write_bytes(split.read_bytes())
base=tomllib.loads(source.read_text());text=source.read_text().replace(base['data']['inputs_dir'],str(E/'inputs')).replace(base['data']['outputs_dir'],str(E/'outputs')).replace('num_blocks = 3','num_blocks = 5').replace('[data.split]\n',f'[data.split]\ndataset_split_json = "{E}/dataset_split.json"\n').replace('latest = false','latest = true\nlatest_interval = 16\nlatest_num = 10000')
(E/'config.toml').write_text(text);new=tomllib.loads(text);norm=copy.deepcopy(new)
norm['model']['advanced']['num_blocks']=3;norm['data']['inputs_dir']=base['data']['inputs_dir'];norm['data']['outputs_dir']=base['data']['outputs_dir'];norm['data']['split'].pop('dataset_split_json');norm['process']['train']['checkpoint']=base['process']['train']['checkpoint'];assert norm==base
md=json.loads((models[0]/'params/best.pytree/epoch_144/default/_METADATA').read_text())['tree_metadata'];counts={}
for k,v in md.items():
 keys=ast.literal_eval(k);sh=v['value_metadata'].get('write_shape');n=math.prod(sh) if sh is not None else 0
 block=str(keys[keys.index('nn_so3_blocks')+1]) if 'nn_so3_blocks' in keys else 'other';counts[block]=counts.get(block,0)+n
old=sum(counts.values());assert old==15274088 and counts['0']==counts['1']==counts['2'];five=old+2*counts['0']
checks={}
for name,p in [('net_irreps',('model','advanced','net_irreps')),('basis_num',('model','advanced','basis_num')),('basis_type',('model','advanced','basis_type')),('num_heads',('model','advanced','num_heads')),('diffusion_iterations',('model','advanced','diffusion_iterations')),('optimizer',('process','train','optimizer')),('scheduler',('process','train','scheduler')),('seed',('system','random_seed')),('batch_size',('data','dataloader','batch_size')),('precision',('system','float_type')),('max_epoch',('process','train','max_epoch'))]:
 a=base;b=new
 for k in p:a=a[k];b=b[k]
 checks[name]=dict(original=a,new=b,equal=a==b)
checks['training_graph']=dict(original=str(graph.resolve()),new=str((E/'inputs/graph'/graph.name).resolve()),equal=graph.resolve()==(E/'inputs/graph'/graph.name).resolve(),sha256=sha(graph));checks['split']=dict(source=str(split),sha256=sha(split),new_sha256=sha(E/'dataset_split.json'),equal=sha(split)==sha(E/'dataset_split.json'))
assert all(v['equal'] for v in checks.values())
save(C/'preflight.json',dict(source_config=str(source),fallback_used=False,all_checked_equal=True,checks=checks,num_blocks=dict(original=3,new=5),operational_changes=['isolated input/cache path; graph symlink is identical','output directory','explicit original split path','checkpoint retention'],checkpoint_interval_epochs=16,checkpoint_fraction=16/144,checkpoint_epochs=list(range(16,145,16)),retain_all=True,best=True,expected_final_epoch=144,parameters_3blocks=old,parameters_5blocks=five,parameter_count_method='sum native Orbax parameter shapes; add two identical SO3 block shapes; native log verification pending',per_block_parameters=counts,cache_limit_bytes=8*2**30,dry_run='pending'))
# Upper estimate: native uncompressed params + conservative 6x params for optimizer/state, 9 periodic + best, margin 50%.
cp=five*4*7*10*1.5;cache=8*2**30;stats=512*2**20;other=512*2**20;total=cp+cache+stats+other
save(C/'space-estimate.json',dict(share_new_upper_bytes=math.ceil(total),share_new_upper_GiB=total/2**30,checkpoint_upper_bytes=math.ceil(cp),training_cache_cap_bytes=cache,statistics_upper_bytes=stats,logs_runtime_upper_bytes=other,graph_copy_bytes=0,source_data_readonly=True,gate_GiB=20,passes=total<=20*2**30,node_local_measured_3block_peak_bytes=6398570409,node_local_reservation_3blocks_bytes=math.ceil(6398570409*1.5),node_local_reservation_5blocks_initial_bytes=math.ceil((6398570409+8*2**30)*1.5),notes='5-layer local cache allowance conservatively adds full 8GiB cap to measured 3-layer peak; each evaluation records measured peak, reserve >= peak+50%; no job concurrency throttle'))
assert total<=20*2**30
save(C/'decision-rule.json',dict(primary='Ni d onsite subblock, full spinor contraction against v2 corrected sensitivity and shared total-error Huber weights; use absolute contribution magnitude as error size',useful='5-layer best |Ni_d_J13_contribution| below each 3-layer seed and <=0.7*three-seed mean; Ni_d_level_slope above each seed',uncertainty='five layers has only seed42; final checkpoint is a consistency check',J='reference only; short dominated by Br',long_training='recommend only, never submit'))
print(json.dumps(dict(parameters_3=old,parameters_5=five,share_upper_GiB=total/2**30),indent=2))
