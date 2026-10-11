from pathlib import Path
import difflib
B=Path(__file__).resolve().parent;R=B.parents[1]
p=R/'control/basis-seeds-followup-20261010-v1/mechanism.py';s=p.read_text()
s=s.replace('from wide_followup import *',"import sys\nsys.path.insert(0,str(__import__('pathlib').Path('/share/lws/projects/xdeeph/control/basis-seeds-followup-20261010-v1')))\nfrom wide_followup import *\nsys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parent))\nfrom storage_slim import Task,protect,audit_sid\nB=Path(__file__).resolve().parent")
a=s.index('def task(index):');b=s.index("\nif __name__",a);fn=s[a:b]
fn=fn.replace("m=read(M/'models.json')[index];dest=M/'models'/m['id'];dest.mkdir(parents=True,exist_ok=False);runtime=runtime_model(m)","m=read(M/'models.json')[index];dest=t.dest\n source=Path(m['source_model']);kind=m['kind'];epoch=m['epoch']\n epoch=epoch if epoch is not None else int(next((source/f'params/{kind}.pytree').glob('epoch_*')).name[6:])\n runtime=dict(model=str(t.model(source,epoch,kind,target_mode='best')),source=str(source),epoch=epoch,source_hashes=t.hashes.copy())")
a1=fn.index(' scratch=');b1=fn.index(" base=",a1)
fn=fn[:a1]+" scratch=t.scratch;inputs=scratch/'inputs';graph=Path(read(M/'first-order-inputs.json')['graph']);cache=B/'shared-jax-cache'\n"+fn[b1:]
a1=fn.index(' config=');b1=fn.index(' with ProcessPoolExecutor',a1)
fn=fn[:a1]+" config=dest/'config.toml';effective=tomllib.loads(text);assert effective['system']['float_type']=='fp64' and effective['data']['dataloader']['batch_size']==1 and effective['model']['diffusion_iterations']==2\n t.hashes.update(protect([R/'HANDOFF.md',M/'models.json',M/'first-order-inputs.json',graph,M/'reference.npz',M/'DFT-training-occupied-eigenvalues.npy',*list((M/'sensitivities').glob('*.npy'))]))\n pred={s:str(p) for s,p in t.infer(effective,graph).items()};receipt=read(dest/'runtime.json');assert set(pred)==set(read(M/'first-order-inputs.json')['train'])\n"+fn[b1:]
fn=fn.replace(" shutil.rmtree(scratch);print('MECHANISM DONE',m['id'],flush=True)"," ids=read(M/'first-order-inputs.json')['train'];records=[dict(state_id=s,source_id=s,kind='training') for s in ids];pred={s:Path(p) for s,p in pred.items()}\n for sid in ids:t.compact(graph,records,sid,pred)\n audit,reason=audit_sid('NiBr2',ids);t.audit(audit,reason);t.finish();print('MECHANISM DONE',m['id'],flush=True)")
lines=fn.splitlines();fn=lines[0]+"\n m=read(M/'models.json')[index]\n with Task('mechanism-'+m['id'],B/'new-results'/'mechanism'/m['id'],peak_bytes=14*2**30) as t:\n"+'\n'.join(' '+l for l in lines[1:])+ '\n'
s=s[:a]+fn+"\nif __name__=='__main__':\n assert sys.argv[1]=='task', 'Only future task execution is supported; existing plans stay read-only'\n task(int(sys.argv[2]))\n"
(B/'mechanism-slim.py').write_text(s)
pairs=[(R/'control/se-taylor-wide-v1/run.py',B/'wide-slim.py'),(R/'control/basis-seeds-followup-20261010-v1/wide_followup.py',B/'wide-slim.py'),(R/'control/dtr-seed-variance-20261010-v1/wide.py',B/'wide-slim.py'),(R/'control/checkpoint-learning-20261010-v1/task.py',B/'checkpoint-task-slim.py'),(p,B/'mechanism-slim.py')]
for old,new in pairs:
 text=''.join(difflib.unified_diff(old.read_text().splitlines(True),new.read_text().splitlines(True),fromfile=str(old.relative_to(R)),tofile=str(new.relative_to(R))))
 (B/'diffs'/f'{old.parent.name}-{old.stem}.patch').write_text(text)
