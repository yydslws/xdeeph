from lib import *
old=load(V/'all-models.json');old+=load(M/'models.json');points={}
for m in old:
 if m['id'].startswith('NiBr2-existing-G96') or (m.get('trajectory') in ['NiBr2-G96-long-seed43','NiBr2-G96-long-seed44']):
  source=Path(m['source_model']);epoch=m['epoch'] or int(next((source/'params'/f'{m["kind"]}.pytree').glob('epoch_*')).name[6:]);assert (source/'params'/f'{m["kind"]}.pytree'/f'epoch_{epoch}').exists()
  v=dict(m);v.update(id='baseline-'+m['id'],epoch=epoch,w=1,trajectory='original-seed42-trajectory' if m['id'].startswith('NiBr2-existing-G96') else 'original-seed'+str(m['seed']))
  points[(str(source),epoch,m['kind'])]=v
save(E/'control/baselines.json',list(points.values()));print('baseline checkpoints',len(points))
