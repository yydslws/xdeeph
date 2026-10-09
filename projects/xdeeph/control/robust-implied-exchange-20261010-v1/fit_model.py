from task import *
from regression import regress,retained_masks,DELTA
import time
def consume_spectra(path,energies,hashes):
    path=Path(path);hashes[str(path)]=sha(path)
    with np.load(path) as z:
        ids=list(map(str,z['structures']));v=z['eigenvalues'];assert v.dtype==np.float64 and v.shape[1:]==(16,936)
        assert np.array_equal(z['k_fractional'],np.array([[i/4,j/4,0.] for i in range(4) for j in range(4)]))
        ev=v[:,:,:288].sum(2).mean(1)
        for sid,e in zip(ids,ev):
            if sid in energies:assert abs(energies[sid]-e)<1e-8
            energies[sid]=float(e)
def main(label):
    m=entry(label);dest=Path(m['directory']);fitdir=dest/'fits';fitdir.mkdir(exist_ok=False);start=time.time();hashes={}
    if m['required_inference']:assert read(dest/'data-integrity.json')['source_hashes_unchanged']
    energies={}
    for path in m['existing_spectra']:consume_spectra(path,energies,hashes)
    if m['required_inference']:consume_spectra(dest/'new-eigenvalues.npz',energies,hashes)
    split=read(read(C/'plan.json')['split']);required=list(map(str,split['train']))+list(map(str,split['validate']))
    assert set(energies)==set(required),(label,len(energies),len(required))
    prior=ROOT/'results/NiBr2/magnetic-energy-features-20261009-v1'
    fpath=prior/'magnetic-features-all500.csv';hashes[str(fpath)]=sha(fpath);rr=rows(fpath);ids=[r['structure_id'] for r in rr];ix={s:i for i,s in enumerate(ids)};ydft=np.array([float(r['DFT_total_energy']) for r in rr])
    magpath=ROOT/'results/NiBr2/dft-label-audit-20261009-v1/dft/onsite-diagonals.npz';hashes[str(magpath)]=sha(magpath)
    with np.load(magpath) as z:
        assert list(map(str,z['structures']))==ids
        vectors=np.array([to_cartesian(mm)[:9] for mm in z['magmom']])
    featurecode=module('reused_features',ROOT/'control/reference-bootstrap-multicurve-20261009-v1/common.py');F=featurecode.feature_factory()
    features=F(vectors); forms=['cos_shell_only','cos_full','extended_1000']
    names=read(ROOT/'results/NiBr2/heisenberg-reference-20261009-v1/fitted-regression-models.json')['features']
    with np.load(PRIOR/'circle-magnetic-inputs.npz') as z:cf={str(c):F(np.array([to_cartesian(mm)[:9] for mm in moments])) for c,moments in zip(z['circle'],z['moments'])}
    curvepaths=[]
    if '-long-seed' in label:
        curvepaths=[PRIOR/f'jobs/{label}/old-circle/energy-curves.csv',PRIOR/f'jobs/{label}/multicircle/energy-curves.csv']
    else:curvepaths=[ROOT/'results/NiBr2/heisenberg-reference-20261009-v1/all-curve-values.csv',PRIOR/f'jobs/{label}/multicircle/energy-curves.csv']
    actual={};zero_differences={}
    for path in curvepaths:
        if not path.exists():continue # pending long rotation jobs; full aggregation fills these later
        hashes[str(path)]=sha(path)
        rr=rows(path)
        for circle in cf:
            selected=[r for r in rr if r['model']==label and r.get('circle','256-Ni0')==circle and r.get('sampling','grid4x4')=='grid4x4']
            if selected:
                selected.sort(key=lambda r:float(r['theta_deg']));assert len(selected)==73
                ev=np.array([float(r['E']) for r in selected]);actual[circle]=np.fft.fft(ev[:72]-ev[:72].mean())[1]/72
                zero_differences[circle]=float(abs(ev[0]-energies[circle.split('-')[0]]))
                assert zero_differences[circle]<1e-7,(label,circle,zero_differences[circle])
    canonical={(r['reference'],r['circle']):float(r['k1_amplitude']) for r in rows(PRIOR/'reference-Fourier-all-seven-circles.csv')}
    coefficients=[];fits=[];pathrows=[];exclusions=[];boots={};states={}
    for part,splitname,seed in [('train','train',20261010),('validation','validate',20261011)]:
        sid=list(map(str,split[splitname]));ii=np.array([ix[s] for s in sid]);Y=np.column_stack([ydft[ii],[energies[s] for s in sid]])
        error=Y[:,1]-Y[:,0];mask=retained_masks(sid,error);draws=np.random.default_rng(seed).integers(len(ii),size=(1000,len(ii)));bootmask=retained_masks(sid,error,draws)
        np.save(fitdir/f'{part}-bootstrap-indices.npy',ii[draws])
        worst=set(np.array(sid)[np.argsort(-abs(error),kind='stable')[:int(np.ceil(.02*len(sid)))]])
        for i,s in enumerate(sid):exclusions.append(dict(model=label,partition=part,structure_id=s,absolute_energy_error=float(abs(error[i])),named_exclusion=s in ['129','243','470','181'],top_2_percent=s in worst,retained=bool(mask[0,i]),energy_unit=UNIT))
        for form in forms:
            X=features[form][ii]
            for method in ['OLS','trimmed_Huber']:
                ishub=method=='trimmed_Huber';keep=mask if ishub else np.ones((1,len(ii)),dtype=bool)
                beta,intercept,info=regress(X,Y,keep,huber=ishub);beta=beta[0];intercept=intercept[0]
                chunks=[];maxgrad=0.;maxiter=0
                # Limit memory and provide progress while doing 1000 paired draws.
                for lo in range(0,1000,100):
                    dd=draws[lo:lo+100];bm=bootmask[lo:lo+100] if ishub else np.ones(dd.shape,dtype=bool)
                    bb,_,bi=regress(X[dd],Y[dd],bm,huber=ishub);chunks.append(bb);maxgrad=max(maxgrad,bi['max_stationarity_gradient']);maxiter=max(maxiter,bi['iterations'])
                boot=np.concatenate(chunks);key=f'{part}_{form}_{method}';boots[key]=boot
                states[key]=dict(features=names[form],coefficients=beta.tolist(),intercepts=intercept.tolist(),retained_count=int(keep.sum()),target_order=['DFT','model'],Huber_OLS_residual_MAD_scale=info['scale'][0],Huber_delta=DELTA)
                pred=X@beta+intercept;sel=keep[0]
                for j,target in enumerate(['DFT','model']):
                    e=pred[sel,j]-Y[sel,j];den=np.sum((Y[sel,j]-Y[sel,j].mean())**2)
                    fits.append(dict(model=label,partition=part,form=form,method=method,target=target,n=int(sel.sum()),RMSE=float(np.sqrt(np.mean(e**2))),R2=float(1-np.sum(e**2)/den),bootstrap_max_iterations=maxiter,bootstrap_max_stationarity_gradient=maxgrad,energy_unit=UNIT))
                for k,name in enumerate(names[form]):
                    factor=(-1/27 if form.startswith('cos') else -1) if k<2 else 1
                    dboot=boot[:,k,0]*factor;mboot=boot[:,k,1]*factor
                    dc=np.quantile(dboot,[.025,.975]);mc=np.quantile(mboot,[.025,.975]);ratios=boot[:,k,1]/boot[:,k,0];rc=np.quantile(ratios,[.025,.975])
                    term=['J1+J3','J2'][k] if k<2 else ('K1+K3' if name=='sum_squared_dot_shell13' else name)
                    coefficients.append(dict(model=label,partition=part,form=form,method=method,term=term,feature=name,model_coefficient=float(beta[k,1]*factor),model_CI_low=float(mc[0]),model_CI_high=float(mc[1]),DFT_coefficient=float(beta[k,0]*factor),DFT_CI_low=float(dc[0]),DFT_CI_high=float(dc[1]),model_over_DFT=float(beta[k,1]/beta[k,0]),ratio_CI_low=float(rc[0]),ratio_CI_high=float(rc[1]),DFT_CI_crosses_zero=bool(dc[0]<=0<=dc[1]),bootstrap_count=1000,unit=UNIT+(' / 原磁矩单位²' if k<2 and form=='extended_1000' else ' / 原磁矩单位⁴' if term=='K1+K3' else ' / 原磁矩单位' if k>=2 else '')))
                for circle,cfeatures in cf.items():
                    x=cfeatures[form][:72];fc=np.fft.fft(x-x.mean(0),axis=0)[1]/72
                    v=fc@beta[:,1];vd=fc@beta[:,0];samples=2*abs(boot[:,:,1]@fc);ci=np.quantile(samples,[.025,.975]);ac=actual.get(circle)
                    pathrows.append(dict(model=label,partition=part,form=form,method=method,circle=circle,own_k1=float(2*abs(v)),own_k1_CI_low=float(ci[0]),own_k1_CI_high=float(ci[1]),own_k1_real=float(v.real),own_k1_imag=float(v.imag),matched_DFT_k1=float(2*abs(vd)),canonical_DFT_train_OLS_k1=canonical[form,circle],actual_k1=float(2*abs(ac)) if ac is not None else '',actual_over_own=float(abs(ac)/abs(v)) if ac is not None else '',actual_over_canonical_DFT=float(2*abs(ac)/canonical[form,circle]) if ac is not None else '',phase_difference_deg=float(np.angle(ac*np.conj(v),deg=True)) if ac is not None else '',energy_unit=UNIT))
                print(label,part,form,method,'done',round(time.time()-start,1),flush=True)
    write(fitdir/'coefficients-ratios-95CI.csv',coefficients);write(fitdir/'fit-diagnostics.csv',fits);write(fitdir/'seven-path-self-consistency.csv',pathrows);write(fitdir/'exclusions.csv',exclusions)
    np.savez_compressed(fitdir/'bootstrap-coefficients.npz',**boots);save(fitdir/'fitted-models.json',states)
    write(dest/'all400-band-energies.csv',[dict(model=label,structure_id=s,partition='train' if s in set(map(str,split['train'])) else 'validation',model_E=energies[s],DFT_E=float(ydft[ix[s]]),energy_unit=UNIT) for s in required])
    assert all(sha(p)==h for p,h in hashes.items())
    save(fitdir/'completion.json',dict(done=True,model=label,train_count=300,validation_count=100,CPU_only=True,elapsed_seconds=time.time()-start,OLS_and_trimmed_Huber=True,bootstrap_replicates=1000,zero_path_vs_raw_structure_energy_differences=zero_differences,source_hashes=hashes,source_hashes_unchanged=True))
if __name__=='__main__':main(sys.argv[1])
