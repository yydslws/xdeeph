"""Absolute spin orientations retain lattice/SOC information lost by Gram descriptors."""
from task import *
from scipy.spatial.distance import cdist
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
def main():
    dest=OUT/'path-diagnostic';split=read(read(C/'plan.json')['split']);trainids=list(map(str,split['train']))
    fr=rows(ROOT/'results/NiBr2/magnetic-energy-features-20261009-v1/magnetic-features-all500.csv');ix={r['structure_id']:i for i,r in enumerate(fr)}
    with np.load(ROOT/'results/NiBr2/dft-label-audit-20261009-v1/dft/onsite-diagonals.npz') as z:v=np.array([to_cartesian(mm)[:9] for mm in z['magmom']])
    tr=v[[ix[s] for s in trainids]];unit=tr/np.linalg.norm(tr,axis=2)[:,:,None]
    with np.load(PRIOR/'circle-magnetic-inputs.npz') as z:mm={str(c):m for c,m in zip(z['circle'],z['moments'])}
    records=[];summary=[];curves=rows(dest/'actual-and-own-fit-curves.csv');invariant=rows(dest/'nearest-training-coverage-by-angle.csv')
    for name,train in [('absolute_27_unit_cartesian',unit.reshape(300,-1)),('absolute_27_moment_cartesian',tr.reshape(300,-1))]:
        sd=train.std(0);reference=train/sd;rd=cdist(reference,reference)/np.sqrt(train.shape[1]);np.fill_diagonal(rd,np.inf);loo=rd.min(1);threshold=float(np.quantile(loo,.95))
        for circle in ['256-Ni0','265-Ni0']:
            q=np.array([to_cartesian(m)[:9] for m in mm[circle]])[:72]
            if 'unit' in name:q=q/np.linalg.norm(q,axis=2)[:,:,None]
            query=q.reshape(72,-1)/sd;qd=cdist(query,reference)/np.sqrt(train.shape[1]);nn=qd.min(1);nearest=qd.argmin(1);sparse=nn>threshold
            rr=sorted([r for r in curves if r['circle']==circle and r['method']=='trimmed_Huber' and float(r['theta_deg'])<360],key=lambda r:float(r['theta_deg']));error=np.array([float(r['actual_centered_E'])-float(r['own_fit_centered_E']) for r in rr]);worst=int(np.argmax(abs(error)))
            for i in range(72):records.append(dict(descriptor=name,circle=circle,theta_deg=5*i,nearest_train_distance=float(nn[i]),train_LOO_P95=threshold,distance_over_P95=float(nn[i]/threshold),above_P95=bool(sparse[i]),nearest_training_structure=trainids[int(nearest[i])],absolute_curve_error=float(abs(error[i])),energy_unit=UNIT))
            summary.append(dict(descriptor=name,circle=circle,angles_above_train_P95=int(sparse.sum()),distance_over_P95_min=float(nn.min()/threshold),distance_over_P95_max=float(nn.max()/threshold),sparse_theta_deg=[int(i*5) for i in np.flatnonzero(sparse)],worst_curve_error_theta_deg=int(worst*5),worst_point_above_P95=bool(sparse[worst]),fraction_squared_curve_error_in_sparse_angles=float(np.sum(error[sparse]**2)/np.sum(error**2))))
    write(dest/'absolute-direction-coverage-by-angle.csv',records)
    save(dest/'absolute-coverage-summary.json',dict(summary=summary,definition='9 unit or raw Ni magnetic vectors flattened to 27 Cartesian components in the fixed lattice coordinate frame; train std scaling; query nearest distance compared to train leave-one-out nearest distance P95',interpretation='preserves absolute spin orientation, relevant to spin-orbit/anisotropy; slight threshold exceedance is descriptive evidence of weaker coverage, not proof of extrapolation failure'))
    # Updated standalone scientific figure includes absolute orientation coverage.
    font=FontProperties(fname=str(ROOT/'control/energy-validation-20261009-v1/fonts/NotoSansCJKsc-Regular.otf'))
    fig,axes=plt.subplots(3,2,figsize=(14,12),sharex=True);bonds=rows(ROOT/'results/NiBr2/magnetic-energy-features-20261009-v1/Ni-neighbor-shell-bonds.csv');near=sorted({int(r['Ni_col']) for r in bonds if r['shell']=='1' and r['Ni_row']=='0'})
    quantile=read(dest/'completion.json')['training_pooled_neighbour_angle_quantiles']
    for col,circle in enumerate(['256-Ni0','265-Ni0']):
        for method,color,style in [('OLS','#2878b5','--'),('trimmed_Huber','#d55e00','-')]:
            rr=sorted([r for r in curves if r['circle']==circle and r['method']==method],key=lambda r:float(r['theta_deg']));theta=np.array([float(r['theta_deg']) for r in rr])
            if method=='OLS':axes[0,col].plot(theta,[float(r['actual_centered_E']) for r in rr],color='#222222',lw=2,label='Actual model')
            axes[0,col].plot(theta,[float(r['own_fit_centered_E']) for r in rr],color=color,ls=style,lw=1.8,label='Own '+method)
        axes[0,col].set_title(circle+' / G96-long / train cos_full');axes[0,col].set_ylabel('去均值能量（'+UNIT+'）',fontproperties=font);axes[0,col].legend(fontsize=9)
        vec=np.array([to_cartesian(m)[:9] for m in mm[circle]]);uv=vec/np.linalg.norm(vec,axis=2)[:,:,None];angles=np.rad2deg(np.arccos(np.clip(np.einsum('ni,nji->nj',uv[:,0],uv[:,near]),-1,1)))
        axes[1,col].axhspan(quantile[0],quantile[-1],color='#999999',alpha=.15,label='Train pooled bond P1–P99')
        for j,atom in enumerate(near):axes[1,col].plot(np.arange(73)*5,angles[:,j],lw=1.1,label=f'Ni0–Ni{atom}')
        axes[1,col].set_ylabel('Ni0与6个近邻夹角（°）',fontproperties=font);axes[1,col].set_ylim(0,180);axes[1,col].legend(fontsize=7,ncol=2)
        rr=sorted([r for r in invariant if r['circle']==circle],key=lambda r:float(r['theta_deg']))
        for name,color in [('ordered_local','#2878b5'),('sorted_local','#009e73'),('global_36_cos','#d55e00')]:axes[2,col].plot([float(r['theta_deg']) for r in rr],[float(r[name+'_nearest_distance'])/float(r[name+'_train_LOO_P95']) for r in rr],color=color,label=name)
        ar=[r for r in records if r['circle']==circle and r['descriptor']=='absolute_27_unit_cartesian'];ratio=[r['distance_over_P95'] for r in ar]
        axes[2,col].plot(np.arange(73)*5,ratio+[ratio[0]],color='#8a2be2',lw=2,ls=':',label='absolute 27 spin directions')
        axes[2,col].axhline(1,color='#555555',ls='--',label='Train LOO distance P95');axes[2,col].set_ylabel('最近训练距离 / 训练LOO距离P95',fontproperties=font);axes[2,col].set_xlabel('Rotation angle (deg)');axes[2,col].legend(fontsize=7,ncol=2)
    for ax in axes.ravel():ax.grid(alpha=.2);ax.set_xticks(np.arange(0,361,60))
    fig.tight_layout();fig.savefig(dest/'G96-long-curves-and-coverage-with-absolute-directions.png',dpi=180,bbox_inches='tight');fig.savefig(dest/'G96-long-curves-and-coverage-with-absolute-directions.pdf',bbox_inches='tight');plt.close(fig)
    with (dest/'results.md').open('a') as f:
        f.write('\n进一步保留相对晶格的绝对方向（SOC/各向异性相关）：\n\n![absolute directions](G96-long-curves-and-coverage-with-absolute-directions.png)\n')
        for r in summary:
            if r['descriptor']=='absolute_27_unit_cartesian':f.write(f"\n{r['circle']}绝对单位方向为{r['angles_above_train_P95']}/72角度超过训练LOO最近距离P95，最大距离/P95={r['distance_over_P95_max']:.4f}，稀疏角度={r['sparse_theta_deg']}°，这些角度占平方曲线误差{100*r['fraction_squared_curve_error_in_sparse_angles']:.2f}%，最大曲线偏离点被判稀疏={r['worst_point_above_P95']}。\n")
        f.write('\n覆盖结论应区分描述符：旋转不变及联合回归特征空间未整体稀疏，但部分绝对方向角区覆盖偏弱；阈值超出幅度较小，不能把路径偏离唯一归因于外推，也不能由旋转不变检查排除各向异性相关的外推。\n')
    print(summary,flush=True)
if __name__=='__main__':main()
