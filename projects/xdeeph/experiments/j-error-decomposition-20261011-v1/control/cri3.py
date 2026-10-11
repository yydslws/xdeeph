from tasklib import *
graph=R/'datasets/CrI3-graph/CrI3-mag.train-HwithM.memory.npz';split=R/'checkpoints/CrI3/capacity-scan-gaussian-n96/dataset_split.json';configs=list(Path('/small_file/home/deeph/xDeepH/CrI3').glob('*.toml'));track([graph,split,*configs])
with zipfile.ZipFile(graph) as z:
 ids=list(map(str,npy(z,'__info__:all_structure_id')));names=z.namelist();overlap=[n for n in names if 'overlap' in n.lower()];all_fields=sorted({n.split(':',1)[1] for n in names if n.split(':')[0].isdigit()})
sp=load(split);train=list(map(str,sp['train']));rows=[]
for path in ['/data/home/deeph/work/xDeepH/CrI3','/small_file/home/deeph/xDeepH/CrI3','/data/home/deeph/work/Wangzx/xDeepH','/small_file/home/deeph/work/Wangzx/xDeepH','/data/home/deeph/work/xDeepH/CrI3/raw']:
 p=Path(path);rows.append(dict(path=path,exists=p.exists(),resolved=str(p.resolve()),contents=';'.join(q.name for q in p.iterdir()) if p.is_dir() else '',overlap_structures_verified=0))
csvout(E/'CrI3-source-paths.csv',rows);csvout(E/'CrI3-split-coverage.csv',[dict(structure_id=s,partition=part,present_in_training_graph=s in ids,overlap_verified=False) for part,ss in sp.items() for s in map(str,ss)])
save(E/'CrI3-overlap-check.json',dict(graph=str(graph),graph_structures=len(ids),train_structures=len(train),split_all_matched=all(str(s) in ids for ss in sp.values() for s in ss),graph_overlap_fields=overlap,graph_fields=all_fields,verified_overlap_structures=0,generalized_eigenvalue_test='not run: no verified S',original_config_inputs_dir='/home/deeph/work/Wangzx/xDeepH (not currently present at /data mapping)',search_scope='/data/home/deeph/work maxdepth4 plus documented source paths; permission denied recorded; no global nonexistence claim',status='cannot establish raw DFT provenance or overlap availability; accessible documented graph has no S'))
print('CrI3',len(ids),len(train),len(overlap),flush=True)
