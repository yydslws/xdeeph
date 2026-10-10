from pathlib import Path
import json,csv,sys,zipfile,io
import numpy as np
import h5py
ROOT=Path('/share/lws/projects/xdeeph');OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
from evaluation.physical_consistency import decode_graph_labels,read_hdf5_blocks
from evaluation.smoothness.score import npy
from evaluation.spectral_s2 import output_index
from common.paths import file_sha256
m=json.loads((OUT/'manifest.json').read_text())
def save(name,v):(OUT/name).write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
def csvwrite(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def load(name):
    if name in ['A-pair-32','B-pair-32']:name+='-ordered'
    j=next(j for j in m['jobs'] if j['name']==name);p=m['profiles'][j['profile']];d=Path(j['directory'])
    assert json.loads((d/'exit.json').read_text())['returncode']==0
    assert json.loads((d/'runtime.json').read_text())['jax_enable_x64']
    files=output_index(d,[r['state_id'] for r in p['records']]);values=[];geoms=[]
    with zipfile.ZipFile(p['graph']) as z:
        mapping=np.load(io.BytesIO(z.read('__info__:elements_orbital_map.npy')),allow_pickle=True).item();common=int(npy(z,'__info__:common_orbital_num.npy'))
        for i,r in enumerate(p['records']):
            x=npy(z,f'{i}:x.npy');counts=np.array([sum(2*int(l)+1 for l in mapping[int(a)]) for a in x]);keys=npy(z,f'{i}:edge_key.npy');sm=npy(z,f'{i}:shape_mask.npy');mask=npy(z,f'{i}:mask.npy')
            labels=decode_graph_labels(npy(z,f'{i}:label.npy'),sm,keys,counts,common)
            valid=[v.real.astype(bool) for v in decode_graph_labels((sm&mask).astype(np.complex128),sm,keys,counts,common)]
            blocks=read_hdf5_blocks(files[r['state_id']],keys,counts)
            with h5py.File(files[r['state_id']]) as h:assert str(h['entries'].dtype)=='complex128'
            v=np.concatenate([a[b] for a,b in zip(blocks,valid)]);lab=np.concatenate([a[b] for a,b in zip(labels,valid)])
            values.append({'value':v,'MAE':float(np.mean(abs(v-lab))),'blocks':blocks,'valid':valid,'output':str(files[r['state_id']])})
            geoms.append({'x':x,'keys':keys,'mapping':mapping,'counts':counts})
    return values,geoms
def rel(a,b):return float(np.linalg.norm(a-b)/np.linalg.norm(b))
def record(task,result):
    save(task+'-complete.json',result)
    p=json.loads((OUT/'progress.json').read_text());p[task]='complete';save('progress.json',p)
    print(task,json.dumps(result,ensure_ascii=False),flush=True)
def t1():
    rows=[]
    for model in ['A','B']:
        base=load(model+'-n1')[0][0]['value']
        for n in [1,2,3,4,5,6,8]:
            values,_=load(f'{model}-n{n}');first=values[0]['value']
            rows.append({'model':model,'n':n,'DFT_MAE':float(np.mean([v['MAE'] for v in values])),'relative_difference':rel(first,base),'duplicate_max_relative_difference':max(rel(v['value'],first) for v in values),'valid_entries':len(first)})
    csvwrite('T1.csv',rows)
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(6.5,4.2))
    for model in ['A','B']:
        r=[r for r in rows if r['model']==model];ax.plot([r['n'] for r in r],[r['DFT_MAE'] for r in r],'o-',label=model)
    ax.set(xlabel='Copies n (batch size n)',ylabel='DFT MAE (native H units)',xticks=[1,2,3,4,5,6,8]);ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(OUT/'T1-mae.png',dpi=180);fig.savefig(OUT/'T1-mae.pdf');plt.close(fig)
    record('T1',rows)
def t1a():
    base=load('A-n1')[0][0]['value'];rows=[]
    for n in [1,2,3,4,5,6,8]:
        values,_=load(f'A-n{n}');v=values[0]['value']
        rows.append({'model':'A','n':n,'DFT_MAE':float(np.mean([x['MAE'] for x in values])),'relative_difference':rel(v,base),'duplicate_max_relative_difference':max(rel(x['value'],v) for x in values)})
    csvwrite('T1-A.csv',rows);save('T1-A-complete.json',rows);print(json.dumps(rows,indent=2),flush=True)
def t2():
    rows=[]
    for model in ['A','B']:
        one=load(model+'-n1')[0][0]['value'];duplicate=load(model+'-n2')[0][0]['value'];pair=load(model+'-pair-32')[0][0]['value']
        for name,index in [('n2',0),('pair-32',0),('pair-20',0),('reverse-32',1)]:
            values,_=load(model+'-'+name);v=values[index]['value']
            rows.append({'model':model,'combination':name,'target_position':index,'relative_to_single':rel(v,one),'relative_to_duplicate':rel(v,duplicate),'relative_to_pair32':rel(v,pair),'DFT_MAE':values[index]['MAE']})
    csvwrite('T2.csv',rows);record('T2',rows)
def t3():
    a,g=load('A-n1');b,_=load('A-n2');a=a[0];b=b[0];g=g[0]
    delta=[v-u for u,v in zip(a['blocks'],b['blocks'])];total_d=sum(float(np.sum(abs(v[mask])**2)) for v,mask in zip(delta,a['valid']));total_h=float(np.sum(abs(a['value'])**2));totals={}
    for edge,(u,d,mask,key) in enumerate(zip(a['blocks'],delta,a['valid'],g['keys'])):
        i,j=int(key[-2]),int(key[-1]);el=sorted([int(g['x'][i]),int(g['x'][j])]);pair='-'.join({24:'Cr',53:'I'}[e] for e in el)
        kind='onsite' if i==j and np.all(key[:3]==0) else 'hopping'
        li=np.concatenate([np.full(2*int(l)+1,int(l)) for l in g['mapping'][int(g['x'][i])]]);lj=np.concatenate([np.full(2*int(l)+1,int(l)) for l in g['mapping'][int(g['x'][j])]])
        si=np.repeat([0,1],len(li));sj=np.repeat([0,1],len(lj));spin=np.where(si[:,None]==sj[None,:],'diagonal','offdiagonal');spinnames=np.array(['up-up','up-down','down-up','down-down'])[(si[:,None]*2+sj[None,:])]
        angular=np.char.add(np.char.add(np.tile(li,2).astype(str)[:,None],'-'),np.tile(lj,2).astype(str)[None,:])
        partitions={'geometry':np.full(u.shape,kind),'element_pair':np.full(u.shape,pair),'spin_group':spin,'spin_block':spinnames,'angular_momentum':angular}
        for dimension,parts in partitions.items():
            for part in np.unique(parts):
                sel=mask&(parts==part);dh=float(np.sum(abs(d[sel])**2));hh=float(np.sum(abs(u[sel])**2));k=(dimension,str(part));old=totals.get(k,(0.,0.,0));totals[k]=(old[0]+dh,old[1]+hh,old[2]+int(sel.sum()))
    rows=[{'dimension':k[0],'part':k[1],'delta_H_squared':v[0],'H1_squared':v[1],'delta_fraction':v[0]/total_d,'H_fraction':v[1]/total_h,'valid_entries':v[2]} for k,v in totals.items()]
    for dim in set(r['dimension'] for r in rows):
        assert abs(sum(r['delta_fraction'] for r in rows if r['dimension']==dim)-1)<1e-12
        assert abs(sum(r['H_fraction'] for r in rows if r['dimension']==dim)-1)<1e-12
    csvwrite('T3.csv',rows);record('T3',{'reference':'H single, all valid directed spinful entries','delta_squared':total_d,'H1_squared':total_h,'rows':rows})
def t4():
    rows=[]
    for mode in ['original','zero','parallel-z']:
        names=['A-n1','A-n2'] if mode=='original' else [f'A-{mode}-1',f'A-{mode}-2']
        a=load(names[0])[0][0]['value'];b=load(names[1])[0][0]['value']
        rows.append({'magnetic_input':mode,'relative_batch_difference':rel(b,a),'delta_norm':float(np.linalg.norm(b-a)),'H1_norm':float(np.linalg.norm(a)),'max_abs_difference':float(np.max(abs(b-a)))})
    csvwrite('T4.csv',rows);record('T4',rows)
if __name__=='__main__':
    for task in sys.argv[1:]:globals()[task.lower()]()
