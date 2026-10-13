from lib import *
import re
pilot=load(E/'control/pilot-comparison.json');assert pilot['pilot_agrees']
done=load(E/'control/train-completion.json');model=Path(done['output'])/'model';points=[]
for kind in ['latest','best']:
 for path in sorted((model/'params'/f'{kind}.pytree').glob('epoch_*'),key=lambda p:int(p.name[6:])):
  if kind == 'latest' and path.name == 'epoch_1':
   continue
  epoch=int(path.name[6:]);assert (model/'states'/f'{kind}.pytree'/path.name).is_dir()
  points.append(dict(id=f'weighted-{kind}-epoch{epoch}',source_model=str(model),epoch=epoch,kind=kind,trajectory='weighted-seed42',w=load(E/'control/weight.json')['w']))
assert len([m for m in points if m['kind']=='latest'])==10
save(E/'control/checkpoints.json',points)
(E/'control/checkpoints-note.txt').write_text('latest/epoch_1 skipped: initial checkpoint saved at training start, not one of the 10 periodic checkpoints (66–660); original directory retained.\n')
print('weighted checkpoints',len(points))
