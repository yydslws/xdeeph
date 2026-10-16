def merge_graph(destination,groups):
    """Copy physical NPY payloads byte for byte; change only routing metadata."""
    if destination.exists():raise FileExistsError(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    rows=[]; nodes=[];edges=[]
    with zipfile.ZipFile(destination,'w',compression=zipfile.ZIP_STORED) as out:
        metadata=False
        for source,selected in groups:
            with zipfile.ZipFile(source) as z:
                if not metadata:
                    for name in z.namelist():
                        if not name.split(':')[0].isdigit() and name not in {'__num_graphs__.npy','__info__:structure_num.npy','__info__:node_num_list.npy','__info__:edge_num_list.npy','__info__:all_structure_id.npy'}:
                            out.writestr(name,z.read(name))
                    metadata=True
                for old,r in selected:
                    j=len(rows);fields=[name for name in z.namelist() if name.startswith(f'{old}:')]
                    for name in fields:
                        payload=z.read(name);field=name.split(':',1)[1]
                        if field=='structure_id.npy':
                            b=io.BytesIO();np.save(b,np.asarray(r['state_id']),allow_pickle=False);payload=b.getvalue()
                        out.writestr(f'{j}:{field}',payload)
                    nodes.append(len(npy(z,f'{old}:x.npy')));edges.append(npy(z,f'{old}:edge_index.npy').shape[1]);rows.append(r)
        for name,v in [('__num_graphs__.npy',np.asarray(len(rows),dtype=np.int64)),('__info__:structure_num.npy',np.asarray(len(rows),dtype=np.int64)),('__info__:node_num_list.npy',np.asarray(nodes,dtype=np.int64)),('__info__:edge_num_list.npy',np.asarray(edges,dtype=np.int64)),('__info__:all_structure_id.npy',np.asarray([r['state_id'] for r in rows]))]:
            b=io.BytesIO();np.save(b,v,allow_pickle=False);out.writestr(name,b.getvalue())
    return rows
