from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).parent));from analyze import *
from evaluation import spectral_jitter as jitter
from evaluation.directional_benchmark_score import graph_geometry
OUT=Path(__file__).parent

def crossing_analyze():
    folder=OUT/'crossing';m=read(folder/'manifest.json');assert read(folder/'job/runtime.json')['jax_enable_x64']
    geometry=graph_geometry(Path(m['graph']));idx=output_index(folder/'job',[r['state_id'] for r in m['records']]);layout=None;values=[]
    for r in m['records']:
        with h5py.File(idx[r['state_id']]) as h:
            assert h['entries'].dtype==np.complex128
            assert np.array_equal(h['atom_pairs'][:],geometry[2])
            b=h['chunk_boundaries'][:];sh=h['chunk_shapes'][:]
            assert np.array_equal(np.diff(b),np.prod(sh,axis=1))
            assert np.array_equal(np.diff(b),geometry[3].sum(axis=1))
            if layout is not None:assert np.array_equal(b,layout[0]) and np.array_equal(sh,layout[1])
            layout=(b,sh);v=h['entries'][b[r['edge']]:b[r['edge']+1]];assert np.all(np.isfinite(v));values.append(v)
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    stats=[];fitrows=[];rawrows=[];elementrows=[]
    for edgeinfo in m['edges']:
        edge=edgeinfo['edge'];shape=layout[1][edge]
        for root in (0,1):
            datasets={}
            for scale in ('coarse','fine'):
                ii=[i for i,r in enumerate(m['records']) if r['edge']==edge and r['root_index']==root and r['scale']==scale];rs=[m['records'][i] for i in ii];y=np.stack([values[i] for i in ii]);x=np.array([r['serialized_angle_deg']-r['theta_star'] for r in rs]);xn=np.array([r['delta_deg'] for r in rs]);assert np.all(np.diff(x)>0)
                h=np.diff(x);d1=np.diff(y,axis=0)/h[:,None];xm=(x[1:]+x[:-1])/2;d2=np.diff(d1,axis=0)/np.diff(xm)[:,None]
                nominal_step=.02 if scale=='coarse' else .0002
                # Secant slopes in actual angle; differences and derivatives retained separately.
                delta=np.diff(y,axis=0);delta2=np.diff(y,n=2,axis=0)
                stats.append({'edge':edge,'kind':edgeinfo['kind'],'root_index':root,'theta_star':edgeinfo['theta_stars_deg'][root],'scale':scale,'nominal_step_deg':nominal_step,'center_max_abs_value_difference':float(np.max(abs(delta[49:51]))),'center_value_difference_norm':float(np.max(np.linalg.norm(delta[49:51],axis=1))),'center_max_abs_first_derivative_change':float(np.max(abs(d1[50]-d1[49]))),'center_first_derivative_change_norm':float(np.linalg.norm(d1[50]-d1[49])),'center_second_derivative_norm':float(np.linalg.norm(d2[49])),'max_second_derivative_norm':float(max(np.linalg.norm(d2,axis=1))),'peak_second_difference_delta_deg':float(xn[1:-1][np.argmax(np.linalg.norm(d2,axis=1))]),'max_angle_quantization_error_deg':float(max(abs(x-xn)))})
                for span in (10,25,50):
                    # Separate cubics on either side, omit nearest point to accommodate serialized center/root offset.
                    left=np.arange(50-span,50);right=np.arange(51,51+span);span_size=span*nominal_step
                    coefficients=[];errors=[]
                    for inds in (left,right):
                        u=x[inds]/span_size;d=np.column_stack([np.ones(len(u)),u,u*u,u*u*u]);c=np.linalg.lstsq(d,y[inds],rcond=None)[0];coefficients.append(c);errors.append(float(np.linalg.norm(y[inds]-d@c)))
                    cl,cr=coefficients;J=cr[0]-cl[0];K=(cr[1]-cl[1])/span_size
                    fitrows.append({'edge':edge,'kind':edgeinfo['kind'],'root_index':root,'scale':scale,'halfwidth_deg':span_size,'points_each_side':span,'extrapolated_value_jump_norm':float(np.linalg.norm(J)),'extrapolated_value_jump_max_abs':float(np.max(abs(J))),'extrapolated_slope_jump_norm':float(np.linalg.norm(K)),'extrapolated_slope_jump_max_abs':float(np.max(abs(K))),'left_fit_residual_norm':errors[0],'right_fit_residual_norm':errors[1]})
                datasets[scale]=(rs,x,xn,y,d1,d2,delta,delta2)
            fine=datasets['fine'];score=np.max(abs(fine[5]),axis=0);top=np.argsort(score)[-4:][::-1];variation=np.argmax(np.ptp(fine[3].real,axis=0));chosen=list(dict.fromkeys([*map(int,top),int(variation),0]))[:6]
            fig,axes=plt.subplots(3,2,figsize=(14,10))
            for col,scale in enumerate(('coarse','fine')):
                rs,x,xn,y,d1,d2,delta,delta2=datasets[scale]
                for e in chosen:
                    row,colidx=np.unravel_index(e,tuple(shape));label=f'H[{row},{colidx}]'
                    for comp,style in [('real','-'),('imag','--')]:
                        component=lambda a:a.real if comp=='real' else a.imag
                        axes[0,col].plot(x,component(y[:,e]),style,lw=1,label=label+' '+comp)
                        axes[1,col].plot((x[1:]+x[:-1])/2,component(d1[:,e]),style,lw=1)
                        axes[2,col].plot(x[1:-1],component(d2[:,e]),style,lw=1)
                    for i,r in enumerate(rs):
                        elementrows.append({'edge':edge,'root_index':root,'scale':scale,'matrix_row':int(row),'matrix_col':int(colidx),'requested_delta_deg':r['delta_deg'],'serialized_delta_deg':float(x[i]),'real':float(y[i,e].real),'imag':float(y[i,e].imag)})
                for n,r in enumerate(rs[:-1]):rawrows.append({'edge':edge,'root_index':root,'scale':scale,'left_delta_deg':r['delta_deg'],'value_difference_norm':float(np.linalg.norm(delta[n])),'first_derivative_norm':float(np.linalg.norm(d1[n])),'second_difference_norm':float(np.linalg.norm(delta2[n])) if n<99 else None,'second_derivative_norm':float(np.linalg.norm(d2[n])) if n<99 else None})
                for ax,label in zip(axes[:,col],('H (eV)','first derivative (eV/deg)','second derivative (eV/deg^2)')):ax.set_ylabel(label);ax.set_xlabel('serialized angle - theta* (deg)');ax.axvline(0,color='black',ls=':',lw=.8);ax.grid(alpha=.2)
                axes[0,col].set_title(f'{scale}: edge {edge}, theta*={edgeinfo["theta_stars_deg"][root]:.10f}');axes[0,col].legend(fontsize=6,ncol=2)
            fig.tight_layout();fig.savefig(folder/f'edge-{edge}-root-{root}.png',dpi=180);fig.savefig(folder/f'edge-{edge}-root-{root}.pdf');plt.close(fig)
    write_csv(folder/'difference-statistics.csv',stats);write_csv(folder/'piecewise-fit.csv',fitrows);write_csv(folder/'difference-curves.csv',rawrows);write_csv(folder/'matrix-elements.csv',elementrows)
    save_json(OUT/'step4-complete.json',{'edges':m['edges'],'predictions':len(values),'figures':8,'difference_coordinate':'actual serialized circle angle, degrees','repeats':1});print(json.dumps(stats,indent=2))

def perpendicular():
    source=ROOT/'results/summaries/se-taylor-v1-fp64/coordinate-diagnosis';a=rows(source/'all-angles.csv');p=rows(source/'spike-angles.csv');result=[]
    for field in [k for k in a[0] if k.startswith('angle_to_')]:
        for threshold in (1,2,5):
            av=np.array([float(r[field]) for r in a if r[field]]);pv=np.array([float(r[field]) for r in p if r[field]])
            result.append({'reference':field.removeprefix('angle_to_').removesuffix('_deg'),'threshold_deg':threshold,'spike_perpendicular_count':int(sum(abs(pv-90)<=threshold)),'spike_count':len(pv),'spike_proportion':float(np.mean(abs(pv-90)<=threshold)),'all_perpendicular_count':int(sum(abs(av-90)<=threshold)),'all_angle_count':len(av),'baseline_proportion':float(np.mean(abs(av-90)<=threshold))})
    write_csv(OUT/'perpendicular-counts.csv',result);save_json(OUT/'step5-complete.json',{'source':str(source),'spikes':len(p),'all_angles':len(a),'description_only':True});print(json.dumps(result,indent=2))

if __name__=='__main__':globals()[sys.argv[1]]()
