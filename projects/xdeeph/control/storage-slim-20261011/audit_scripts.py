import csv,json,re
from pathlib import Path
R=Path('/share/lws/projects/xdeeph');B=Path(__file__).resolve().parent
required=['control/se-taylor-wide-v1/run.py','control/basis-seeds-followup-20261010-v1/wide_followup.py','control/basis-seeds-followup-20261010-v1/mechanism.py','control/checkpoint-learning-20261010-v1/task.py','control/dtr-seed-variance-20261010-v1/wide.py','code/evaluation/basis_size_infer.py','code/evaluation/a3_fp64.py','code/evaluation/capacity_infer_runtime.py']
files=set(R/p for p in required)
# Bounded code census: control scripts at at most two levels; evaluation all .py.
for parent in [R/'control',R/'code/evaluation',R/'experiments']:
 for p in parent.rglob('*.py') if parent.name in ['evaluation','experiments'] else parent.glob('*/*.py'):
  if p.is_relative_to(B):continue
  s=p.read_text(errors='replace')
  if ('infer' in s and any(x in s for x in ['subprocess.run','sbatch','runpy.run','outputs_dir'])) or 'hamiltonian_pred.h5' in s or ('runpy.run_path' in s and 'infer' in s):files.add(p)
known={
required[0]:('/tmp/*/outputs','/tmp mkdtemp','是，紧接推理','是，评分成功后 rmtree','失败留在 /tmp；无持久归档','prepare 时复制一份共享 JAX cache；任务复用模型', 'wide-slim.py se CrI3 INDEX'),
required[1]:('/tmp/*/outputs','动态复用 run.task 的 /tmp；Ni 输入图现场生成','是','是','失败留 /tmp；无持久归档','每个模型/epoch copytree params 至 /share/runtime-model；每材料共享 new-jax-cache','wide-slim.py basis MATERIAL INDEX'),
required[2]:('/tmp/basis-mech-*/outputs','/tmp；pycache 继承 sbatch 的 /share','是，含本征谱和 attribution','是','失败留 /tmp；无持久归档','runtime_model 复制 params 到 /share；材料共享 JAX cache','mechanism-slim.py task INDEX'),
required[3]:('results/summaries/checkpoint-learning-20261010-v1/points/*/outputs','sbatch 将 TMPDIR 指向 /share results/.../tmp 或项目 tmp','Cr 点立即 DTR/MAE；Ni 后续 spectra 才统计','point 不删；外部 cleanup_completed_inference.py 仅 Ni','/share 原地保留','每 point 复制 params/states 和整份 JAX cache；缓存上限 1TiB','checkpoint-task-slim.py INDEX'),
required[4]:('results/CrI3/dtr-seed-variance-20261010-v1/wide-pilot/jobs/*/outputs','继承 sbatch；输入图 /share','是','否','/share 原地保留','prepare 复制共享缓存；任务链接缓存','wide-slim.py seed CrI3 INDEX'),
required[5]:('config data.outputs_dir','继承调用者环境','否，纯 CLI 入口','否','由调用者决定','纯入口本身不复制；由调用者配置','basis-size-infer-slim.py CONFIG MANIFEST MODEL_ID'),
required[6]:('results/<material>/se-taylor-v1-fp64-x64in/*/jobs/*/outputs 等','job_script/继承 TMPDIR','分离 a3_score；非立即自动','否','/share 原地保留','seed_caches copytree 到 /share；paired cache 链接','a3-fp64-slim.py CONFIG MANIFEST MODEL_ID'),
required[7]:('委托 basis_size_infer 的 config.outputs_dir','同 basis_size_infer','否','否','由调用者决定','委托入口','capacity-infer-runtime-slim.py CONFIG MANIFEST MODEL_ID')}
active=json.loads((B/'active-jobs.json').read_text());commands=[Path(x['Command']) for x in active if 'Command' in x];live=set(commands)
for p in commands:
 if p.is_file():
  text=p.read_text()
  for q in files:
   if str(q) in text or q.name in text:live.add(q)
rows=[]
for p in sorted(files):
 rel=str(p.relative_to(R));s=p.read_text(errors='replace')
 if rel in known:data=known[rel]
 else:
  evidence=[f'{i}: {l.strip()}' for i,l in enumerate(s.splitlines(),1) if any(x in l for x in ['outputs_dir','TMPDIR','rmtree','copytree','hamiltonian_pred.h5'])]
  data=('见 evidence；配置/计划决定','含 mkdtemp' if 'mkdtemp' in s else '继承环境/配置','需调用方统计；仅扫描识别，未逐分支实跑','含删除代码，需看适用范围' if 'rmtree' in s or '.unlink()' in s else '无删除代码','需逐分支验证','有 copytree；见证据' if 'copytree' in s else '未见 copytree；可能由调用方复制','历史/旁支入口：未来提交需接公共模块，不自动改旧计划')
 evidence=' | '.join(f'{i}: {l.strip()}' for i,l in enumerate(s.splitlines(),1) if any(x in l for x in ['outputs_dir','TMPDIR','rmtree','copytree','hamiltonian_pred.h5']))[:8000]
 rows.append(dict(script=str(p),raw_hdf5=data[0],temporary_directory=data[1],immediate_statistics=data[2],delete_on_success=data[3],failure_policy=data[4],model_and_cache_copy=data[5],active_job=('是，脚本/间接依赖需保留' if p in live or 'basis-seeds-followup' in rel or rel==required[0] else '未发现直接引用；仍不覆盖'),new_entry=data[6],evidence=evidence))
with (B/'scripts-audit.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('scripts',len(rows))
