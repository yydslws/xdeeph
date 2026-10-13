import os
from pathlib import Path
import json, csv, hashlib, io, subprocess
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

E=Path(__file__).resolve().parent.parent
O=E/'precision-check'
C=E/'control'
ROOT=E.parent.parent
def load(p): return json.loads(p.read_text())
def write(name,rows):
    with (O/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def save(name,obj): (O/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
inputs={}
def readnp(p):
    before=p.stat();b=p.read_bytes();after=p.stat()
    assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
    inputs[str(p)]={'bytes':len(b),'mtime_ns':after.st_mtime_ns,'sha256':hashlib.sha256(b).hexdigest()}
    return np.load(io.BytesIO(b),allow_pickle=False)
def amp(y):
    a=2*np.abs(np.fft.rfft(y-y.mean(0),axis=0))/len(y)
    a[-1]*=.5
    return a
models=load(C/'models.json');tasks=load(C/'tasks.json');sels=load(C/'edge-selection.json');defs=load(C/'scan-definition.json')
precision=[];groups=[];energyrows=[];overall=[];rng=np.random.default_rng(20261014)
with (O/'matrix-elements.csv').open('w',newline='') as outf:
    columns=['model','edge_type','shell','edge_index','row','column','component','mean_abs_eV','plateau20_40_microeV','tail120_179_microeV','plateau_to_size','tail_to_size','plateau_over_6e8_line','active_top_half']
    writer=csv.DictWriter(outf,fieldnames=columns);writer.writeheader()
    for mi,m in enumerate(models):
        sel=sels[m['material']];edges=sel['selected'];files={}
        for ti,t in enumerate(tasks):
            if t['model_index']==mi:
                assert load(E/'tasks'/f'{ti:04d}'/'completion.json')['done']
                for angle in t['angles']:files[angle]=E/'tasks'/f'{ti:04d}'/f'{defs[m["material"]]["structure_id"]}__direction-{angle:03d}.npz'
        assert sorted(files)==list(range(360))
        raw={v['edge_index']:np.empty((360,*v['shape']),np.complex128) for v in edges}
        ndim=None
        for angle in range(360):
            with readnp(files[angle]) as z:
                assert int(z['angle_deg'])==angle and str(z['unit'])=='eV'
                for v in edges:
                    b=z[f'edge_{v["edge_index"]:05d}'];assert b.dtype==np.complex128 and np.isfinite(b).all()
                    raw[v['edge_index']][angle]=b
                if m['material']=='NiBr2':ndim=z['eigenvalues'].shape[-1]
        gp={};pools={};noise_sum={'plateau':0.,'tail':0.}
        for v in edges:
            y=raw[v['edge_index']];key=(v['edge_type'],v['shell']);gp.setdefault(key,[])
            for angle in (0,90,180):
                for component,a in [('real',y[angle].real),('imag',y[angle].imag)]:
                    back=a.astype(np.float32).astype(np.float64);diff=np.abs(back-a);nz=a!=0
                    precision.append(dict(model=m['id'],angle_deg=angle,edge_type=key[0],shell=key[1],edge_index=v['edge_index'],component=component,count=a.size,nonzero_count=int(nz.sum()),exact_count=int((back==a).sum()),exact_nonzero_count=int(((back==a)&nz).sum()),exact_fraction=float((back==a).mean()),exact_nonzero_fraction=float((back[nz]==a[nz]).mean()) if nz.any() else None,max_relative_difference=float(np.max(diff[nz]/np.abs(a[nz]))) if nz.any() else 0.,max_abs_difference_eV=float(diff.max()),stored_dtype=str(y.dtype)))
            components=np.stack((y.real,y.imag),axis=-1)
            a=amp(components);size=np.mean(np.abs(components),axis=0);p=np.median(a[20:41],axis=0);tail=np.median(a[120:180],axis=0);rms=np.std(components,axis=0)
            gp[key].append((size.ravel(),p.ravel(),tail.ravel(),rms.ravel()))
            # First-order random-projector energy surrogate, excluding onsite.
            if ndim is not None and key[0]!='onsite':
                rank=180;d2=rank*(ndim-rank)/(ndim*(ndim**2-1))
                weights=np.full((*v['shape'],2),d2/2)
                if v['atom_i']==v['atom_j']:
                    ix=np.arange(min(v['shape']));weights[ix,ix,0]=(rank/ndim)**2/2;weights[ix,ix,1]=(rank/ndim)**2/2
                for label,spectrum in [('plateau',p),('tail',tail)]:
                    sigma=spectrum*np.sqrt(360)/(2*np.sqrt(np.log(2)))
                    noise_sum[label]+=float(np.sum(sigma**2*weights))
            nr,nc=v['shape']
            for i,j,k in np.ndindex(nr,nc,2):
                x=float(size[i,j,k]);pp=float(p[i,j,k]);tt=float(tail[i,j,k])
                writer.writerow(dict(model=m['id'],edge_type=key[0],shell=key[1],edge_index=v['edge_index'],row=i,column=j,component=['real','imag'][k],mean_abs_eV=x,plateau20_40_microeV=pp*1e6,tail120_179_microeV=tt*1e6,plateau_to_size=pp/x if x else '',tail_to_size=tt/x if x else '',plateau_over_6e8_line=pp/x/6e-8 if x else '',active_top_half=''))
        fig,axes=plt.subplots(1,3,figsize=(17,5),squeeze=False)
        for ax,typ in zip(axes[0],['onsite','touching','other']):
            for key,vs in gp.items():
                if key[0]!=typ:continue
                size,p,tail,rms=[np.concatenate([t[i] for t in vs]) for i in range(4)]
                valid=(size>0)&(p>0);ratio=p[valid]/size[valid];active=np.argsort(rms,kind='stable')[::-1][:len(rms)//2];av=(size[active]>0)&(p[active]>0)
                corr=float(np.corrcoef(np.log10(size[valid]),np.log10(p[valid]))[0,1]) if valid.sum()>1 else None
                groups.append(dict(model=m['id'],edge_type=typ,shell=key[1],components=len(size),valid_nonzero=int(valid.sum()),median_plateau_microeV=float(np.median(p)*1e6),median_tail_microeV=float(np.median(tail)*1e6),ratio_q25=float(np.quantile(ratio,.25)),ratio_median=float(np.median(ratio)),ratio_q75=float(np.quantile(ratio,.75)),median_over_reference=float(np.median(ratio)/6e-8),log_correlation=corr,active_ratio_median=float(np.median(p[active][av]/size[active][av])),active_plateau_microeV=float(np.median(p[active])*1e6)))
                ax.scatter(size[valid]*1e6,p[valid]*1e6,s=3,alpha=.23,label=f'shell {key[1]}',rasterized=True)
                pools.setdefault(typ,[]).append(ratio)
            ax.set(xscale='log',yscale='log',xlabel='Mean |component| (micro-eV)',ylabel='Median harmonics 20-40 (micro-eV)',title=typ)
            xmin,xmax=ax.get_xlim();xx=np.geomspace(max(xmin,1e-12),xmax,100);ax.plot(xx,xx*6e-8,'k--',label='size x 6e-8');ax.legend(fontsize=7);ax.grid(alpha=.15)
        fig.suptitle(m['id']);fig.tight_layout()
        for ext in ['png','pdf']:fig.savefig(O/(m['id']+'-scatter.'+ext),dpi=170,bbox_inches='tight')
        plt.close(fig)
        for typ,rs in pools.items():
            rr=np.concatenate(rs);pr=[r for r in precision if r['model']==m['id'] and r['edge_type']==typ]
            overall.append(dict(model=m['id'],edge_type=typ,exact_fraction=sum(r['exact_count'] for r in pr)/sum(r['count'] for r in pr),exact_nonzero_fraction=sum(r['exact_nonzero_count'] for r in pr)/sum(r['nonzero_count'] for r in pr),max_relative_difference=max(r['max_relative_difference'] for r in pr),ratio_median=float(np.median(rr)),ratio_q25=float(np.quantile(rr,.25)),ratio_q75=float(np.quantile(rr,.75))))
        if ndim is not None:
            data=np.genfromtxt(E/(m['id']+'-energy-curve.csv'),delimiter=',',names=True);be=data['band_energy_eV'];ea=amp(be)*1e6
            hopping_count=sum(v['edge_type']!='onsite' for v in edges)
            atom_count=len(defs[m['material']]['base_magmom']);extrap=(sel['actual_graph_edges']-atom_count)/hopping_count
            for source in ['plateau','tail']:
                for full in [False,True]:
                    for keff in [1,16]:
                        sigma=np.sqrt(noise_sum[source]*(extrap if full else 1)/keff)
                        # Gaussian contraction is equivalent to independent Gaussian element noise
                        # under the stated first-order projector assumptions. No new inference.
                        trial=rng.normal(0,sigma,(360,200));ta=amp(trial)*1e6;floors=np.median(ta[120:180],axis=0)
                        energyrows.append(dict(model=m['id'],noise_from=source,scope='all_hoppings_stationary_extrapolation' if full else 'saved_hoppings',effective_independent_k=keff,hamiltonian_dimension=ndim,window_rank=180,saved_hopping_edges=hopping_count,total_hopping_edges=sel['actual_graph_edges']-atom_count,edge_variance_extrapolation=extrap if full else 1,energy_noise_rms_microeV=sigma*1e6,predicted_tail_median_microeV=float(np.median(floors)),predicted_tail_q05_microeV=float(np.quantile(floors,.05)),predicted_tail_q95_microeV=float(np.quantile(floors,.95)),actual20_40_microeV=float(np.median(ea[20:41])),actual120_179_microeV=float(np.median(ea[120:180]))))
            fig,ax=plt.subplots(figsize=(8,4));ax.semilogy(range(1,181),ea[1:],label='stored energy')
            rr=[r for r in energyrows if r['model']==m['id'] and r['noise_from']=='tail' and r['scope']=='all_hoppings_stationary_extrapolation']
            ax.axhspan(min(r['predicted_tail_median_microeV'] for r in rr),max(r['predicted_tail_median_microeV'] for r in rr)*np.sqrt(2),alpha=.2,label='random projector estimate; k / reverse-pair scenarios')
            ax.set(xlabel='Harmonic order',ylabel='Amplitude (micro-eV)',title=m['id']);ax.legend();fig.tight_layout();fig.savefig(O/(m['id']+'-energy-estimate.png'),dpi=170);plt.close(fig)
        print('FINISHED',m['id'],flush=True)
        del raw
write('precision-by-block.csv',precision);write('model-summary.csv',overall);write('platform-by-shell.csv',groups);write('energy-noise-estimate.csv',energyrows)
agg=[]
for model,typ,shell,component in sorted(set((r['model'],r['edge_type'],r['shell'],r['component']) for r in precision)):
    rr=[r for r in precision if (r['model'],r['edge_type'],r['shell'],r['component'])==(model,typ,shell,component)]
    agg.append(dict(model=model,edge_type=typ,shell=shell,component=component,count=sum(r['count'] for r in rr),nonzero_count=sum(r['nonzero_count'] for r in rr),exact_fraction=sum(r['exact_count'] for r in rr)/sum(r['count'] for r in rr),exact_nonzero_fraction=sum(r['exact_nonzero_count'] for r in rr)/sum(r['nonzero_count'] for r in rr),max_relative_difference=max(r['max_relative_difference'] for r in rr)))
write('precision-by-shell.csv',agg)
# Inspect source text only: do not import workflow or DeepH, which can write files.
sources=[C/'workflow.py',E.parent/'smoothness-figure-20261013-v1/control/workflow.py',ROOT/'control/storage-slim-20261011/v2/storage_slim.py',ROOT/'control/storage-slim-20261011/storage_slim.py',ROOT/'control/se-taylor-wide-v1/infer_compressed.py',ROOT/'code/evaluation/smoothness/noise_source.py']
audit=[]
for p in sources:
    text=p.read_text();audit.append({'path':str(p),'sha256':hashlib.sha256(text.encode()).hexdigest(),'relevant_lines':[{'line':i,'text':line} for i,line in enumerate(text.splitlines(),1) if any(word in line for word in ['complex64','float32','complex128','entries','def infer','runpy','create_dataset','compression'])]})
rawfiles=[p for d in [E,E.parent/'smoothness-figure-20261013-v1'] for p in d.rglob('hamiltonian_pred.h5')]
assert not rawfiles,'Raw audit found: inspect explicitly'
save('code-dtype-audit.json',{'raw_audit_files_found':[], 'hdf5_dtype_evidence':'workflow.py line 141 asserts entries complex128 (same entries dataset for onsite and hopping); no raw HDF5 survives in either allowed experiment', 'sources':audit})
for p,meta in inputs.items():
    s=Path(p).stat();assert s.st_size==meta['bytes'] and s.st_mtime_ns==meta['mtime_ns'],p
save('input-manifest.json',inputs)
cancel=subprocess.run(['scontrol','show','job','22035'],capture_output=True,text=True)
(O/'cancel-22035.txt').write_text(cancel.stdout+cancel.stderr)
save('completion.json',{'done':True,'job_id':os.environ.get('SLURM_JOB_ID'),'models':8,'input_npz_count':len(inputs),'input_metadata_unchanged':True,'inference':False,'cpu_only':True,'seed':20261014,'cancel_22035_verified':'JobState=CANCELLED' in cancel.stdout})
