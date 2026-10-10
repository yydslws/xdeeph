"""Measure previously unmeasured NiBr2 short-seed trajectories without changing active plans."""
from wide_followup import *
S=C/'existing-ni-supplement'

def prepare():
 S.mkdir(exist_ok=True)
 original=read(O/'models-plan.json');inventory=list(csv.DictReader((O/'existing-trajectory-inventory/seed-checkpoint-inventory.csv').open()))
 models=[]
 for seed in (43,44):
  trajectory=f'NiBr2-G96-short-seed{seed}'
  best=dict(next(m for m in original if m['id']==trajectory),trajectory=trajectory)
  best['source_model']=next(r['model_path'] for r in inventory if r['trajectory']==trajectory)
  models.append(best)
  src=Path(best['source_model']);epochs={int(r['epoch']) for r in inventory if r['trajectory']==trajectory}
  for p in sorted(src.glob('params/latest.pytree/epoch_*'),key=lambda p:int(p.name.split('_')[1])):
   epoch=int(p.name.split('_')[1]);assert epoch in epochs and (p/'_CHECKPOINT_METADATA').is_file()
   models.append(dict(best,id=f'{trajectory}-epoch{epoch}',kind='latest',epoch=epoch))
 assert len(models)==22
 tasks=[]
 for m in models:
  if m['kind']=='best':continue  # Already in the main wide array.
  for sid in read(O/'NiBr2/protocol.json')['structures']:
   dest=O/'NiBr2/jobs'/m['id']/sid;dest.mkdir(parents=True,exist_ok=False)
   tasks.append(dict(model=m['id'],seed=m['seed'],structure_id=sid,directory=str(dest),manifest=str(O/'NiBr2/inputs'/sid/'manifest.json'),reuse=False))
 assert len(tasks)==400
 save(S/'models.json',models);save(S/'tasks.json',tasks)
 save(S/'definition.json',dict(reason='Request4: all existing NiBr2 seed trajectories need three-metric checkpoint selection',wide='same20 structures,5/10/20degree, N3 fp64 bs1 float64 magnetic moments',reuse='two short-seed best wide evaluations in main array',old_sources='read only',mechanism_checkpoints=22,additional_wide_tasks=400))

def reader(path):
 p=Path(path)
 if p==O/'models-plan.json':return read(S/'models.json')
 if p==O/'NiBr2/tasks.json':return read(S/'tasks.json')
 if p==O/'mechanism/models.json':return read(S/'models.json')
 return read(p)

def wide_task(index):
 import wide_followup as wmod
 wmod.read=reader
 wmod.task('NiBr2',index)

def mechanism_task(index):
 import mechanism as mmod
 mmod.read=reader
 mmod.task(index)

def report_all():
 import report as rmod
 def report_reader(path):
  p=Path(path)
  if p==O/'models-plan.json':
   models=read(p);new=read(S/'models.json');replace={m['id']:m for m in new}
   return [replace.get(m['id'],m) for m in models]+[m for m in new if m['id'] not in {x['id'] for x in models}]
  if p==O/'mechanism/models.json':return read(p)+read(S/'models.json')
  return read(p)
 rmod.read=report_reader
 rmod.trajectories('all-existing-NiBr2-trajectories')

if __name__=='__main__':
 command=sys.argv[1]
 if command=='prepare':prepare()
 elif command=='wide':wide_task(int(sys.argv[2]))
 elif command=='mechanism':mechanism_task(int(sys.argv[2]))
 elif command=='report':report_all()
