"""Wide DTR for retained CrI3 seed checkpoints; no overlap S, exchange left unavailable."""
from wide_followup import *
S=C/'existing-cri-supplement'

def prepare():
 S.mkdir(exist_ok=False);models=[];tasks=[]
 inventory=list(csv.DictReader((O/'existing-trajectory-inventory/seed-checkpoint-inventory.csv').open()))
 for trajectory in dict.fromkeys(r['trajectory'] for r in inventory if r['trajectory'].startswith('CrI3')):
  src=Path(next(r['model_path'] for r in inventory if r['trajectory']==trajectory));_,basis,stage,seedstr=trajectory.split('-');seed=int(seedstr[4:])
  for p in sorted(src.glob('params/latest.pytree/epoch_*'),key=lambda p:int(p.name.split('_')[1])):
   epoch=int(p.name.split('_')[1]);assert (p/'_CHECKPOINT_METADATA').exists()
   m=dict(id=f'{trajectory}-epoch{epoch}',material='CrI3',basis=basis,stage=stage,seed=seed,source_model=str(src),kind='latest',epoch=epoch,trajectory=trajectory);models.append(m)
   for sid in read(R/'results/summaries/se-taylor-wide-v1/protocol.json')['structures']:
    dest=O/'CrI3/jobs'/m['id']/sid;dest.mkdir(parents=True,exist_ok=False)
    tasks.append(dict(model=m['id'],seed=seed,structure_id=sid,directory=str(dest),manifest=str(R/'results/CrI3/dtr-seed-variance-20261010-v1/wide-pilot/inputs'/sid/'manifest.json'),reuse=False))
 assert len(models)==80 and len(tasks)==1600
 save(S/'models.json',models);save(S/'tasks.json',tasks)

def reader(path):
 p=Path(path)
 if p==O/'models-plan.json':return read(S/'models.json')
 if p==O/'CrI3/tasks.json':return read(S/'tasks.json')
 return read(p)

def task(index):
 import wide_followup as wmod
 wmod.read=reader;wmod.task('CrI3',index)

def report():
 import report as rmod
 from scipy.stats import rankdata
 rmod.read=reader
 rr,_=rmod.summary_rows('CrI3')
 inv=list(csv.DictReader((O/'existing-trajectory-inventory/seed-checkpoint-inventory.csv').open()))
 history={(r['trajectory'],int(r['epoch'])):float(r['validation_mae']) for r in inv}
 old=list(csv.DictReader((R/'results/summaries/se-taylor-wide-v1/models.csv').open()))
 rows=[]
 for r in rr:rows.append(dict(trajectory=r['trajectory'],epoch=r['epoch'],validation_mae=history[r['trajectory'],r['epoch']],DTR=r['DTR'],DTR_protocol='se-taylor-wide-v1',valence_exchange_ratio=None,three_objective_best=None))
 for trajectory in dict.fromkeys(r['trajectory'] for r in rows):
  src=Path(next(r['model_path'] for r in inv if r['trajectory']==trajectory));epoch=int(next((src/'params/best.pytree').glob('epoch_*')).name.split('_')[1])
  if any(r['trajectory']==trajectory and r['epoch']==epoch for r in rows):continue
  v=next(r for r in old if r['model']==trajectory)
  rows.append(dict(trajectory=trajectory,epoch=epoch,validation_mae=history[trajectory,epoch],DTR=float(v['DTR']),DTR_protocol='se-taylor-wide-v1 retained best',valence_exchange_ratio=None,three_objective_best=None))
 dest=O/'CrI3/existing-seed-trajectories';dest.mkdir(exist_ok=False);best=[];lines=['CrI3缺少overlap S，价带交换比值及三指标综合最优不可计算。以下仅标出MAE/DTR等权组内排名的暂定点。所有DTR为同一wide协议，保留旧best测量，新增周期checkpoint测量。']
 for trajectory in dict.fromkeys(r['trajectory'] for r in rows):
  group=sorted([r for r in rows if r['trajectory']==trajectory],key=lambda r:r['epoch']);ranks=(rankdata([r['validation_mae'] for r in group])+rankdata([r['DTR'] for r in group]))/2
  for r,rank in zip(group,ranks):
   r['two_objective_mean_rank']=float(rank);r['two_objective_provisional_best']=bool(rank==min(ranks))
   if r['two_objective_provisional_best']:best.append(r.copy())
  fig,axes=rmod.plt.subplots(2,1,figsize=(8,6),sharex=True)
  for ax,key in zip(axes,['validation_mae','DTR']):
   ax.plot([r['epoch'] for r in group],[r[key] for r in group],'-o');ax.set_ylabel(key);ax.grid(alpha=.2)
   for r in group:
    if r['two_objective_provisional_best']:ax.axvline(r['epoch'],color='green',ls=':')
  axes[0].set_title(trajectory+'; exchange unavailable');axes[-1].set_xlabel('epoch');fig.tight_layout();fig.savefig(dest/(trajectory+'.png'),dpi=180);rmod.plt.close(fig)
  lines.extend([trajectory,'![MAE and DTR]('+str(dest/ (trajectory+'.png'))+')'])
 write(dest/'checkpoint-metrics.csv',rows);write(dest/'two-objective-provisional-checkpoints.csv',best);(dest/'results.md').write_text('\n\n'.join(lines)+'\n');save(dest/'completion.json',dict(done=True,trajectories=8,periodic_checkpoints=80,best_reused=8,exchange_unavailable_no_overlap_S=True))

if __name__=='__main__':
 if sys.argv[1]=='prepare':prepare()
 elif sys.argv[1]=='task':task(int(sys.argv[2]))
 elif sys.argv[1]=='report':report()
