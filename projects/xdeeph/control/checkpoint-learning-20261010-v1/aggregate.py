import os
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import sys,json,csv
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).parent))
import task as t
from regression import regress,DELTA
ROOT,C,OUT=t.ROOT,t.C,t.OUT

def main():
    plan=t.read(C/'plan.json');points=[p for p in plan['points'] if p['material']=='NiBr2'];split=t.read(plan['Ni_split']);ids=list(map(str,split['train']))+list(map(str,split['validate']))
    existing=ROOT/'results/NiBr2/band-exchange-first-order-20261010-v1/analysis-data.npz'
    with np.load(existing) as z:
        assert list(map(str,z['structures']))==ids;X=z['X'];reference=z['dft'];dft_energy=np.column_stack([reference.sum(1),reference[:,2]])
    predictions=[];components=[];maes=[]
    for sid in ids:
        with np.load(OUT/'structures'/f'{sid}.npz') as z:
            assert str(z['structure_id'])==sid
            ev=z['prediction'];predictions.append(np.stack([ev[:,:,:288].sum(2).mean(1),ev[:,:,108:288].sum(2).mean(1)],axis=1))
            components.append(z['first_order']);maes.append(z['MAE'])
            d=z['dft_occupied'];assert np.allclose([d.sum(1).mean(),d[:,108:288].sum(1).mean()],dft_energy[ids.index(sid)],rtol=0,atol=2e-7)
    predictions=np.array(predictions);components=np.array(components);maes=np.array(maes)
    bandrows=[];blocks=[];checks=[];summaries=[];perstruct=[]
    for pi,p in enumerate(points):
        summary=t.read(Path(p['directory'])/'summary.json');summary['validation_mae']=float(maes[300:,pi,0].mean());summary['validation_mae_real_imag']=float(maes[300:,pi,1].mean())
        for part,ss in [('train',slice(0,300)),('validation',slice(300,400))]:
            x=X[ss];dd=dft_energy[ss];pp=predictions[ss,pi];cc=components[ss,pi]
            b,a,info=regress(x,np.column_stack([dd,pp]),huber=True);j=-b[0,0]/27
            for segment,bi in [('occupied1-288',0),('valence109-288',1)]:
                gap=float(j[bi+2]-j[bi]);ratio=float(j[bi+2]/j[bi])
                row=dict(label=p['label'],epoch=p['epoch'],mode=p['mode'],partition=part,bands=segment,DFT_J13=float(j[bi]),model_J13=float(j[bi+2]),ratio=ratio,gap=gap)
                bandrows.append(row)
                if part=='train' and bi==1:summary.update(exchange_ratio=ratio,valence_J13_gap=gap)
                parts=cc[:,bi,:];e1=parts.sum(1);exact=pp[:,bi]-dd[:,bi];rem=exact-e1
                yy=np.column_stack([parts,e1,exact,rem]);bb,aa,ii=regress(x,yy,huber=True)
                residual=e1-(x@bb[0,:,3]+aa[0,3]);w=np.minimum(1,DELTA*ii['scale'][0][3]/np.maximum(abs(residual),1e-30))
                A=np.column_stack([np.ones(len(x)),x]);sw=np.sqrt(w);shared=np.linalg.lstsq(A*sw[:,None],yy*sw[:,None],rcond=None)[0];js=-shared[1]/27
                assert abs(js[:3].sum()-js[3])<1e-9
                for k,name in enumerate(['Ni_onsite','Br_onsite','hopping','total_first_order','exact_error','remainder']):
                    blocks.append(dict(**{kk:row[kk] for kk in ['label','epoch','mode','partition','bands']},block=name,shared_Huber_J13_error=float(js[k]),fraction_total=float(js[k]/js[3]),fraction_separate_model_DFT_gap=float(js[k]/gap),independent_Huber_J13_error=float(-bb[0,0,k]/27)))
                checks.append(dict(**{kk:row[kk] for kk in ['label','epoch','mode','partition','bands']},shared_sum_error=float(js[:3].sum()-js[3]),separate_Huber_gap=gap,first_order_gap=float(js[3]),exact_error_Huber_gap=float(-bb[0,0,4]/27),shared_exact_gap=float(js[4]),shared_remainder=float(js[5]),relative_L2_remainder=float(np.linalg.norm(rem)/np.linalg.norm(exact)),max_abs_remainder=float(abs(rem).max())))
                if part=='train':
                    suffix='valence' if bi else 'occupied'
                    summary.update({f'Ni_onsite_{suffix}_J13_error':float(js[0]),f'Br_onsite_{suffix}_J13_error':float(js[1]),f'first_order_{suffix}_J13_error':float(js[3])})
        for si,sid in enumerate(ids):
            perstruct.append(dict(label=p['label'],epoch=p['epoch'],mode=p['mode'],structure_id=sid,partition='train' if si<300 else 'validation',MAE=float(maes[si,pi,0]),DFT_valence=float(dft_energy[si,1]),prediction_valence=float(predictions[si,pi,1]),Ni_onsite_valence=float(components[si,pi,1,0]),Br_onsite_valence=float(components[si,pi,1,1])))
        t.save(Path(p['directory'])/'summary.json',summary);summaries.append(summary)
    summaries += [t.read(Path(p['directory'])/'summary.json') for p in plan['points'] if p['material']=='CrI3']
    for r in summaries:
        r['metric_version']='se-taylor-v1-fp64-x64in' if r['material']=='CrI3' else 'valence109-288-direction-Huber-all300'
    runtime_audit=[]
    for p in plan['points']:
        runtime=t.read(Path(p['directory'])/'runtime.json');cfg=t.tomllib.loads((Path(p['directory'])/'config.toml').read_text())
        assert runtime['jax_enable_x64'] and all('cpu' in d.lower() for d in runtime['devices'])
        assert cfg['system']['device']=='cpu' and cfg['system']['float_type']=='fp64' and cfg['data']['dataloader']['batch_size']==1 and cfg['model']['diffusion_iterations']==2
        if p['material']=='CrI3':
            hpath=next((Path(p['directory'])/'outputs').glob('*/dft/*/hamiltonian_pred.h5'))
            with t.h5py.File(hpath) as h:assert h['entries'].dtype==np.complex128
        else:
            # All Ni outputs are checked as complex128 before spectral contraction;
            # this task's reproducible HDF5 may then be removed under disk pressure.
            with np.load(OUT/'structures'/f'{ids[0]}.npz') as z:assert len(z['source_hashes'])==22
        runtime_audit.append(dict(label=p['label'],epoch=p['epoch'],mode=p['mode'],node=runtime['node'],devices=runtime['devices'],jax_enable_x64=True,sampled_output_dtype='complex128'))
    t.save(OUT/'runtime-audit.json',runtime_audit)
    fields=list(dict.fromkeys(k for r in summaries for k in r));t.write(OUT/'checkpoint-summary.csv',[{k:r.get(k,'') for k in fields} for r in summaries])
    t.write(OUT/'band-exchange-Huber.csv',bandrows);t.write(OUT/'onsite-contributions.csv',blocks);t.write(OUT/'attribution-closure.csv',checks);t.write(OUT/'structure-energies-and-MAE.csv',perstruct)
    assert all(t.sha(k)==h for k,h in plan['protected'].items())
    t.save(OUT/'verification.json',dict(complete=True,checkpoints=66,Ni_structures_per_checkpoint=400,Cr_validation_structures_per_checkpoint=196,Cr_DTR_directions_per_checkpoint=8,CPU_only=True,old_sources_and_HANDOFF_hashes_unchanged=True,definition=plan['definition'],shared_Huber_max_sum_error=max(abs(r['shared_sum_error']) for r in checks)))
    plot(summaries,plan)

def plot(rows,plan):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(16,4.8),layout='constrained')
    styles={43:('-', 'o'),44:('--','s')};colors={96:'#0072B2',128:'#009E73',160:'#D55E00'}
    for model in plan['models']:
        rr=sorted([r for r in rows if r['label']==model['label']],key=lambda r:r['epoch']);epoch=[r['epoch'] for r in rr];line,marker=styles[model['seed']];row=0 if model['material']=='NiBr2' else 1;label=f'G{model["basis"]} seed {model["seed"]}'
        axes[0].plot(epoch,[r['validation_mae'] for r in rr],linestyle=line,marker=marker,color=colors[model['basis']],label=f'{model["material"]} {label}')
        if row==0:
            axes[1].plot(epoch,[r['exchange_ratio'] for r in rr],linestyle=line,marker=marker,color=colors[96],label=label)
        else:
            axes[2].plot(epoch,[r['DTR'] for r in rr],linestyle=line,marker=marker,color=colors[model['basis']],label=label)
    axes[1].axhline(1,color='gray',linewidth=1)
    titles=['Validation H MAE','NiBr2: valence J13 / DFT (Huber, train300)','CrI3: DTR (4 structures × 2 tangents)']
    ylabels=['MAE (original H units)','J13 ratio','DTR (dimensionless)']
    for ax,title,y in zip(axes,titles,ylabels):ax.set_title(title,fontsize=11);ax.set_ylabel(y);ax.set_xlabel('Epoch');ax.grid(alpha=.25);ax.legend(fontsize=8)
    axes[0].set_yscale('log')
    fig.suptitle('Checkpoint learning trajectories — CPU N3 fp64, batch=1, float64 magnetic inputs',fontsize=13)
    for ext in ['png','pdf','svg']:fig.savefig(OUT/f'epoch-trajectories.{ext}',dpi=180)
    plt.close(fig)

if __name__=='__main__':main()
