from tasklib import *
if len(sys.argv)>1 and sys.argv[1]=='finish':finish_hashes();print(load(E/'preservation-check.json')['all_unchanged'])
else:
 paths=[R/'HANDOFF.md',R/'AGENTS.md',M/'inputs/graph/NiBr2-trajectory-train64.infer-HSwithM.memory.npz',Path(load(M/'first-order-inputs.json')['source'])]
 paths+=list(M.rglob('*'))+list((M.parent/'NiBr2/trajectory-report').rglob('*'))
 paths+=[OLD/n for n in ['layer-definitions.json','layer-index.npz','models.json','bin-J13-contributions.csv']]
 for m in load(E/'all-models.json'):
  p=Path(m['source_model']);paths += [p/'train.toml',p/'variables.json']
  for kind in ['params','states']:paths+=list((p/kind/f'{m["kind"]}.pytree'/f'epoch_{m["epoch"]}').rglob('*'))
 track(paths);print('protected',len(load(E/'preservation-check.json')['files']),flush=True)
