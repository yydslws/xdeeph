from wide_followup import *
folder=C/'float64-moments';folder.mkdir(exist_ok=False)
src=(C/'nibr2_full_inputs.py').read_text().replace('exist_ok=False','exist_ok=True');a=src.index('    with zipfile.ZipFile(graph,');b=src.index('    for r in records:',a)
src=src[:a]+f"    np.save(Path('{folder}')/f'{{sid}}.npy',np.stack([r['magmom'] for r in records]))\n"+src[b:]
src=src.replace("    save(directory/'manifest.json',info)",'    pass').replace('graph_sha256=sha(graph)','graph_sha256=None').replace('graph.stat().st_size','0')
namespace={};exec(src,namespace)
for sid in read(O/'NiBr2/protocol.json')['structures']:
 info=read(O/'NiBr2/inputs'/sid/'manifest.json');namespace['build_graph']((sid,info['source_graph_index'],1.,Path(info['source_graph']),[]));mm=np.load(folder/f'{sid}.npy')
 assert [w.digest(v) for v in mm]==[r['magmom_sha256'] for r in info['records']]
# Use saved exact moments and record coordinates on every node.
src=(C/'nibr2_full_inputs.py').read_text();needle="    byte_arrays={f:npy_bytes(v) for f,v in arrays.items() if f not in ['structure_id','magmom']}"
insert=f"    stored=read(Path('{O}/NiBr2/inputs')/sid/'manifest.json')\n    moments=np.load(Path('{folder}')/f'{{sid}}.npy')\n    for i,r in enumerate(records):\n        assert np.max(abs(r['magmom']-moments[i]))<1e-12\n        r.update({{k:v for k,v in stored['records'][i].items() if k!='magmom_sha256'}})\n        r['magmom']=moments[i]\n"
assert needle in src;src=src.replace(needle,insert+needle);(C/'nibr2_full_inputs.py').write_text(src)
save(C/'float64-moments.json',{str(p):sha(p) for p in folder.glob('*.npy')});print('MOMENTS VERIFIED',flush=True)
