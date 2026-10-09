from task import *
from scipy.spatial.distance import cdist
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
def nearest(reference,query):
    sd=reference.std(0);sd=np.maximum(sd,1e-10)
    rr=reference/sd;qq=query/sd
    distance=cdist(rr,rr)/np.sqrt(reference.shape[1]);np.fill_diagonal(distance,np.inf)
    loo=distance.min(1);qdist=cdist(qq,rr)/np.sqrt(reference.shape[1]);index=qdist.argmin(1);nn=qdist.min(1)
    p95=float(np.quantile(loo,.95));percentile=(loo[None]<=nn[:,None]).mean(1)
    return dict(nn=nn,index=index,p95=p95,percentile=percentile,loo=loo,sd=sd)
def main():
    dest=OUT/'path-diagnostic';dest.mkdir(exist_ok=False)
    split=read(read(C/'plan.json')['split']);trainids=list(map(str,split['train']))
    frows=rows(ROOT/'results/NiBr2/magnetic-energy-features-20261009-v1/magnetic-features-all500.csv');ids=[r['structure_id'] for r in frows];ix={s:i for i,s in enumerate(ids)}
    magpath=ROOT/'results/NiBr2/dft-label-audit-20261009-v1/dft/onsite-diagonals.npz'
    with np.load(magpath) as z:
        assert list(map(str,z['structures']))==ids
        v=np.array([to_cartesian(mm)[:9] for mm in z['magmom']])
    train=v[[ix[s] for s in trainids]];u=train/np.linalg.norm(train,axis=2)[:,:,None]
    bonds=rows(ROOT/'results/NiBr2/magnetic-energy-features-20261009-v1/Ni-neighbor-shell-bonds.csv')
    neighbours=sorted({int(r['Ni_col']) for r in bonds if r['shell']=='1' and r['Ni_row']=='0'});assert len(neighbours)==6
    local=np.einsum('ni,nji->nj',u[:,0],u[:,neighbours]);sortedlocal=np.sort(local,axis=1)
    gram_indices=np.triu_indices(9,1);gram=np.einsum('nai,nbi->nab',u,u)[:,gram_indices[0],gram_indices[1]]
    train_angles=np.rad2deg(np.arccos(np.clip(local,-1,1)))
    angles_all=[]
    for atom in range(9):
        near=sorted({int(r['Ni_col']) for r in bonds if r['shell']=='1' and int(r['Ni_row'])==atom})
        angles_all.extend(np.rad2deg(np.arccos(np.clip(np.einsum('ni,nji->nj',u[:,atom],u[:,near]),-1,1))).ravel().tolist())
    q=np.quantile(angles_all,[.01,.05,.5,.95,.99])
    fits=read(OUT/'models/G96-long/fits/fitted-models.json')
    fcode=module('path_features',ROOT/'control/reference-bootstrap-multicurve-20261009-v1/common.py');factory=fcode.feature_factory()
    with np.load(PRIOR/'circle-magnetic-inputs.npz') as z:momentmap={str(c):moments for c,moments in zip(z['circle'],z['moments'])}
    sourcepaths=[ROOT/'results/NiBr2/heisenberg-reference-20261009-v1/all-curve-values.csv',PRIOR/'jobs/G96-long/multicircle/energy-curves.csv']
    sourcecurves=[r for path in sourcepaths for r in rows(path)]
    summaries=[];states=[];angle_summary=[];curverows=[];regions=[]
    font=FontProperties(fname=str(ROOT/'control/energy-validation-20261009-v1/fonts/NotoSansCJKsc-Regular.otf'))
    fig,axes=plt.subplots(3,2,figsize=(14,12),sharex=True)
    for column,circle in enumerate(['256-Ni0','265-Ni0']):
        vv=np.array([to_cartesian(mm)[:9] for mm in momentmap[circle]])
        uu=vv/np.linalg.norm(vv,axis=2)[:,:,None]
        loc=np.einsum('ni,nji->nj',uu[:,0],uu[:,neighbours]);sortedloc=np.sort(loc,axis=1)
        gg=np.einsum('nai,nbi->nab',uu,uu)[:,gram_indices[0],gram_indices[1]]
        angles=np.rad2deg(np.arccos(np.clip(loc,-1,1)))
        coverage={'ordered_local':nearest(local,loc),'sorted_local':nearest(sortedlocal,sortedloc),'global_36_cos':nearest(gram,gg)}
        fr=factory(vv);ss=sorted([r for r in sourcecurves if r['model']=='G96-long' and r.get('circle','256-Ni0')==circle and r.get('sampling','grid4x4')=='grid4x4'],key=lambda r:float(r['theta_deg']))
        assert len(ss)==73
        actual=np.array([float(r['E']) for r in ss]);actual=actual-actual[:72].mean()
        x=fr['cos_full'];theta=np.arange(73)*5
        axes[0,column].plot(theta,actual,color='#222222',lw=2,label='Actual model')
        for method,color,style in [('OLS','#2878b5','--'),('trimmed_Huber','#d55e00','-')]:
            beta=np.array(fits['train_cos_full_'+method]['coefficients'])[:,1];own=(x-x[:72].mean(0))@beta
            ac=np.fft.fft(actual[:72])[1]/72;fc=np.fft.fft(own[:72])[1]/72
            axes[0,column].plot(theta,own,color=color,ls=style,lw=1.8,label='Own '+method)
            for i in range(73):curverows.append(dict(circle=circle,theta_deg=i*5,method=method,actual_centered_E=float(actual[i]),own_fit_centered_E=float(own[i]),energy_unit=UNIT))
            summaries.append(dict(circle=circle,method=method,actual_k1=float(2*abs(ac)),own_fit_k1=float(2*abs(fc)),actual_over_own=float(abs(ac)/abs(fc)),phase_difference_deg=float(np.angle(ac*np.conj(fc),deg=True)),centered_curve_RMSE=float(np.sqrt(np.mean((actual[:72]-own[:72])**2))),energy_unit=UNIT))
            if method=='trimmed_Huber':
                error=actual[:72]-own[:72];sparse=coverage['sorted_local']['nn'][:72]>coverage['sorted_local']['p95'];worst=int(np.argmax(abs(error)));actfft=np.fft.fft(actual[:72])/72;ownfft=np.fft.fft(own[:72])/72
                regions.append(dict(circle=circle,worst_discrepancy_theta_deg=float(theta[worst]),worst_abs_centered_curve_error=float(abs(error[worst])),worst_point_sorted_local_sparse=bool(sparse[worst]),fraction_squared_error_in_sorted_local_sparse_angles=float(np.sum(error[sparse]**2)/np.sum(error**2)),actual_k2=float(2*abs(actfft[2])),own_Huber_k2=float(2*abs(ownfft[2])),energy_unit=UNIT))
        axes[0,column].set_title(circle+' / G96-long / train cos_full')
        axes[0,column].set_ylabel('去均值能量（'+UNIT+'）',fontproperties=font);axes[0,column].legend(fontsize=9)
        axes[1,column].axhspan(q[0],q[-1],color='#999999',alpha=.15,label='Train pooled bond P1–P99')
        for j,atom in enumerate(neighbours):
            axes[1,column].plot(theta,angles[:,j],lw=1.1,label=f'Ni0–Ni{atom}')
            angle_summary.append(dict(circle=circle,neighbour=atom,path_angle_min=float(angles[:72,j].min()),path_angle_max=float(angles[:72,j].max()),train_same_bond_min=float(train_angles[:,j].min()),train_same_bond_max=float(train_angles[:,j].max()),train_same_bond_P1=float(np.quantile(train_angles[:,j],.01)),train_same_bond_P99=float(np.quantile(train_angles[:,j],.99)),path_angles_outside_same_bond_P1_P99=int(np.sum((angles[:72,j]<np.quantile(train_angles[:,j],.01))|(angles[:72,j]>np.quantile(train_angles[:,j],.99))))))
        axes[1,column].set_ylabel('Ni0与6个近邻夹角（°）',fontproperties=font);axes[1,column].set_ylim(0,180);axes[1,column].legend(fontsize=7,ncol=2)
        for name,col in [('ordered_local','#2878b5'),('sorted_local','#009e73'),('global_36_cos','#d55e00')]:
            co=coverage[name];axes[2,column].plot(theta,co['nn']/co['p95'],label=name,color=col)
        axes[2,column].axhline(1,color='#555555',ls='--',label='Train LOO nearest distance P95')
        axes[2,column].set_ylabel('最近训练距离 / 训练LOO距离P95',fontproperties=font);axes[2,column].set_xlabel('Rotation angle (deg)');axes[2,column].legend(fontsize=8)
        for i in range(73):
            record=dict(circle=circle,theta_deg=i*5)
            for name,co in coverage.items():
                record.update({name+'_nearest_distance':float(co['nn'][i]),name+'_train_LOO_P95':co['p95'],name+'_above_train_P95':bool(co['nn'][i]>co['p95']),name+'_empirical_percentile':float(co['percentile'][i]),name+'_nearest_training_structure':trainids[int(co['index'][i])]})
            states.append(record)
    for ax in axes.ravel():ax.set_xticks(np.arange(0,361,60));ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(dest/'G96-long-two-paths-curve-and-coverage.png',dpi=180,bbox_inches='tight');fig.savefig(dest/'G96-long-two-paths-curve-and-coverage.pdf',bbox_inches='tight');plt.close(fig)
    write(dest/'actual-and-own-fit-curves.csv',curverows);write(dest/'curve-comparison.csv',summaries);write(dest/'nearest-training-coverage-by-angle.csv',states);write(dest/'nearest-neighbour-angle-ranges.csv',angle_summary)
    write(dest/'sparsity-versus-curve-discrepancy.csv',regions)
    counts=[]
    for circle in ['256-Ni0','265-Ni0']:
        rr=[r for r in states if r['circle']==circle and r['theta_deg']<360]
        counts.append(dict(circle=circle,**{name+'_angles_above_train_P95':sum(r[name+'_above_train_P95'] for r in rr) for name in ['ordered_local','sorted_local','global_36_cos']}))
    save(dest/'completion.json',dict(done=True,CPU_only=True,primary_path='256-Ni0',distinct_max_phase_path='265-Ni0',curves=summaries,coverage=counts,train_structure_count=300,training_pooled_neighbour_angle_quantiles=q.tolist(),unit=UNIT))
    lines=['振幅比约0.19和最大相位差约98°来自不同路径：256–Ni0与265–Ni0；两条均绘图，训练cos_full OLS曲线复现此前比较，另加本次筛选Huber。', '', '![curve and coverage](G96-long-two-paths-curve-and-coverage.png)', '', '| 路径 | OLS实测/自身k1 | OLS相位差 | Huber实测/自身k1 | Huber相位差 | 72角度中稀疏：有序局部/排序局部/全局 |','| --- | --- | --- | --- | --- | --- |']
    for co in counts:
        o=next(r for r in summaries if r['circle']==co['circle'] and r['method']=='OLS');h=next(r for r in summaries if r['circle']==co['circle'] and r['method']=='trimmed_Huber')
        lines.append(f"| {co['circle']} | {o['actual_over_own']:.3f} | {o['phase_difference_deg']:.2f}° | {h['actual_over_own']:.3f} | {h['phase_difference_deg']:.2f}° | {co['ordered_local_angles_above_train_P95']} / {co['sorted_local_angles_above_train_P95']} / {co['global_36_cos_angles_above_train_P95']} |")
    lines+=['',f'训练300结构的全部最近邻键夹角P1/P5/P50/P95/P99={q.round(2).tolist()}°；每近邻路径夹角范围及与训练同键的对照见nearest-neighbour-angle-ranges.csv。', '', '覆盖判据预先固定：局部6个Ni0–近邻cos（有序或排序）、全局9Ni的36个两两cos；按训练标准差缩放后计算RMS最近邻距离，与300训练结构留一法最近距离的P95比较，超过者记为稀疏。排序局部对近邻排列不敏感；全局Gram对整体自旋刚性旋转不敏感。角度点高度相关，不把72点视作独立统计样本。', '', '此检查描述方向空间覆盖，未证明路径真实DFT能量；若仅局部判据稀疏而全局判据不稀疏，应报告证据依赖描述符，不能直接认定分布外；Huber仍不一致时也不能排除三种低阶特征本身表达不足。']
    (dest/'results.md').open('x').write('\n'.join(lines)+'\n')
    print(json.dumps(dict(summaries=summaries,coverage=counts),ensure_ascii=False),flush=True)
if __name__=='__main__':main()
