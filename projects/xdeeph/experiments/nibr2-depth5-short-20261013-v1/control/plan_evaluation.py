from lib import *
assert load(E/'control/pilot-comparison.json')['pilot_agrees']
done=load(E/'control/train-completion.json');out=Path(done['output']);model=out/'model';points=[]
for kind in ['best','latest']:
 epochs=sorted(int(p.name[6:]) for p in (model/'params'/f'{kind}.pytree').glob('epoch_*'));epoch=epochs[-1];assert kind!='latest' or epoch==done['last_epoch']
 assert (model/'states'/f'{kind}.pytree'/f'epoch_{epoch}').is_dir();points.append(dict(id=f'G96-5block-short-seed42-{kind}-epoch{epoch}',source_model=str(model),epoch=epoch,kind=kind,seed=42,num_blocks=5,log=str(out/'deepx.log')))
save(E/'control/checkpoints.json',points);print(points)
