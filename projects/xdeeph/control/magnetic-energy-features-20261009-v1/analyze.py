"""CPU arithmetic only; reuse retained energy spectra/errors; immutable source audit."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['JAX_PLATFORMS']='cpu';os.environ['OPENBLAS_NUM_THREADS']='1'
import sys,json,csv,hashlib,zipfile,io,itertools
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.stats import spearmanr
from scipy.spatial.distance import cdist
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('/share/lws/projects/xdeeph');C=ROOT/'control/magnetic-energy-features-20261009-v1';OUT=ROOT/'results/NiBr2/magnetic-energy-features-20261009-v1'
sys.path.insert(0,str(ROOT/'code'))
from evaluation.directional_benchmark_inputs import to_cartesian,read_npy
UNIT='原始单位（推断为 eV）';TARGETS=['129','243','470','181','91'];COLORS=['#d62728','#ff7f0e','#2ca02c','#9467bd','#1f77b4']
protected={}
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def protect(p):protected[str(p)]=sha(p);return p
def load(p):protect(p);return json.loads(Path(p).read_text())
def rows(p):
    protect(p)
    with Path(p).open() as f:return list(csv.DictReader(f))
def save(name,v):
    with (OUT/name).open('x') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def write(name,rr):
    with (OUT/name).open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def table(headers,rr):
    def fmt(x):return f'{x:.7g}' if isinstance(x,(float,np.floating)) else str(x)
    return ['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(fmt,r))+' |' for r in rr]
def correlation(x,y):
    r,p=spearmanr(x,y);return float(r),float(p)
def figure(fig,name):fig.savefig(OUT/name,dpi=180,bbox_inches='tight');plt.close(fig)
OUT.mkdir();protect(ROOT/'HANDOFF.md')
split=load(ROOT/'checkpoints/NiBr2/capacity-scan-gaussian-n96/dataset_split.json')
membership={str(s):p for p,ss in split.items() for s in ss}
source=ROOT/'datasets/NiBr2-graph/NiBr2-mag.train-HSwithM.memory.npz'
stat=source.stat();known=load(ROOT/'control/dft-label-audit-20261009-v1/protected-sources.json');protected[str(source)]=known[str(source)]
dftfile=ROOT/'results/NiBr2/dft-label-audit-20261009-v1/dft/eigenvalues.npz';protect(dftfile)
with np.load(dftfile,allow_pickle=False) as z:
    ids=list(map(str,z['structures']));eigen=z['eigenvalues'];assert eigen.shape==(500,16,936) and eigen.dtype==np.float64
    assert np.array_equal(z['k_fractional'],np.array([[i/4,j/4,0] for i in range(4) for j in range(4)]))
ix={s:i for i,s in enumerate(ids)};assert set(ids)==set(membership)
energies={name:eigen[:,:,lo:hi].sum(axis=2).mean(axis=1) for name,lo,hi in [('total',0,288),('semicore',0,72),('valence',108,288)]}
del eigen
outliers=set(load(ROOT/'results/NiBr2/dft-label-audit-20261009-v1/dft/DFT-outlier-definition.json')['outlier_ids'])
validation=rows(ROOT/'results/NiBr2/energy-population-20261009-v1/summary/per-structure-energy-errors.csv');validation=[r for r in validation if r['partition']=='validate']
training=rows(ROOT/'results/NiBr2/dft-label-audit-20261009-v1/training/all300-fitting-errors.csv')
models=list(dict.fromkeys(r['label'] for r in validation));assert len(models)==12
train_idx=np.array([ix[str(s)] for s in split['train']]);valid_idx=np.array([ix[str(s)] for s in split['validate']]);test_idx=np.array([ix[str(s)] for s in split['test']])
validation_errors={m:{r['structure_id']:float(r['absolute_delta_E']) for r in validation if r['label']==m} for m in models}
for m,rr in validation_errors.items():assert set(rr)==set(map(str,split['validate']))
training_models=list(dict.fromkeys(r['label'] for r in training));assert training_models==['G96-short','G96-long']
training_errors={m:{r['structure_id']:float(r['absolute_delta_E']) for r in training if r['label']==m} for m in training_models}
for m,rr in training_errors.items():assert set(rr)==set(map(str,split['train']))
for r in validation:
    assert abs(float(r['DFT_E'])-energies['total'][ix[r['structure_id']]])<1e-8
print('All retained energy sources aligned',flush=True)

# Part1: separate validation/training Spearman and scatter panels.
corrrows=[];scatterrows=[]
for partition,mm,errors,indices in [('validate',models,validation_errors,valid_idx),('train',training_models,training_errors,train_idx)]:
    for energy_name,en in energies.items():
        fig,axes=plt.subplots(4,3,figsize=(13,13),sharex=True) if partition=='validate' else plt.subplots(1,2,figsize=(11,4.5),sharex=True)
        for ax,m in zip(axes.ravel(),mm):
            y=np.array([errors[m][ids[i]] for i in indices]);x=en[indices]
            r,p=correlation(x,y);corrrows.append(dict(partition=partition,model=m,DFT_energy=energy_name,scope='all',structure_count=len(y),Spearman_rho=r,p_value_two_sided=p))
            kept=np.array([ids[i] not in outliers for i in indices]);rk,pk=correlation(x[kept],y[kept]);corrrows.append(dict(partition=partition,model=m,DFT_energy=energy_name,scope='exclude_DFT_outliers',structure_count=int(kept.sum()),Spearman_rho=rk,p_value_two_sided=pk))
            ax.scatter(x,y,s=14 if partition=='validate' else 10,alpha=.6,color='#6b7785');ax.set_yscale('log');ax.set_title(f'{m} | Spearman={r:+.3f}',fontsize=10)
            for sid,col in zip(TARGETS,COLORS):
                if sid in errors[m]:
                    ax.scatter(en[ix[sid]],errors[m][sid],s=45,color=col,edgecolor='black',linewidth=.3);ax.annotate(sid,(en[ix[sid]],errors[m][sid]),xytext=(3,3),textcoords='offset points',fontsize=7,color=col)
            ax.set_xlabel(f'DFT {energy_name} band-energy');ax.set_ylabel('Absolute model band-energy error');ax.ticklabel_format(axis='x',style='plain',useOffset=False);ax.grid(alpha=.2)
            for i,xx,yy in zip(indices,x,y):scatterrows.append(dict(partition=partition,model=m,structure_id=ids[i],DFT_energy_type=energy_name,DFT_energy=float(xx),absolute_delta_E=float(yy),DFT_outlier=ids[i] in outliers,energy_unit=UNIT))
        fig.suptitle(f'{partition}: absolute error vs DFT {energy_name} energy; y-axis logarithmic',fontsize=13);fig.tight_layout(rect=(0,0,1,.97));figure(fig,f'{partition}-error-vs-DFT-{energy_name}.png')
write('energy-error-Spearman.csv',corrrows);write('energy-error-scatter-data.csv',scatterrows)
print('Part1 correlation plots complete',flush=True)

# Part2: periodic Ni-Ni neighbor shells in Cartesian geometry. Labels/input only.
with zipfile.ZipFile(source) as z:
    sourceids=list(map(str,read_npy(z,'__info__:all_structure_id.npy')));assert sourceids==ids
    lat=read_npy(z,'0:lattice.npy').reshape(3,3);pos=read_npy(z,'0:pos.npy');atomic=read_npy(z,'0:x.npy');ni=np.flatnonzero(atomic==28);assert np.array_equal(ni,np.arange(9))
    keys=read_npy(z,'0:edge_key.npy');attr=read_npy(z,'0:edge_attr.npy')
    displacement=pos[keys[:,4]]-pos[keys[:,3]]+keys[:,:3]@lat;assert np.max(abs(np.linalg.norm(displacement,axis=1)-attr[:,0]))<1e-6
    # Read all500 magmom; immutable geometries already certified for all500.
    moments=np.array([read_npy(z,f'{i}:magmom.npy').astype(np.float64) for i in range(500)])
invariance=load(ROOT/'results/NiBr2/dft-label-audit-20261009-v1/dft/geometry-overlap-invariance.json');assert invariance['all500_invariant']
shelltol=1e-3
def shells(image_bound):
    candidates=[]
    for a,b in itertools.product(ni,repeat=2):
        for R in itertools.product(range(-image_bound,image_bound+1),repeat=3):
            if a==b and R==(0,0,0):continue
            d=float(np.linalg.norm(pos[b]-pos[a]+np.array(R)@lat));candidates.append((d,int(a),int(b),R))
    candidates.sort();groups=[]
    for item in candidates:
        if not groups or item[0]-groups[-1][0][0]>shelltol:
            if len(groups)==3:break
            groups.append([item])
        else:groups[-1].append(item)
    return groups
shells2=shells(2);shells3=shells(3)
assert [[(a,b,R) for _,a,b,R in g] for g in shells2]==[[(a,b,R) for _,a,b,R in g] for g in shells3]
shellmeta=[];bondrows=[]
for sh,g in enumerate(shells2,1):
    bonds={(a,b,R) for _,a,b,R in g};assert all((b,a,tuple(-r for r in R)) in bonds for a,b,R in bonds)
    cc=Counter(a for _,a,_,_ in g);assert len(set(cc.values()))==1
    shellmeta.append(dict(shell=sh,distance_min=min(x[0] for x in g),distance_max=max(x[0] for x in g),distance_mean=float(np.mean([x[0] for x in g])),directed_bonds=len(g),undirected_bonds=len(g)//2,neighbors_per_Ni=cc,periodic_images_included=True))
    bondrows.extend(dict(shell=sh,Ni_row=a,Ni_col=b,R0=R[0],R1=R[1],R2=R[2],distance=d) for d,a,b,R in g)
vectors=np.array([to_cartesian(m)[:9] for m in moments]);magnitudes=moments[:,:9,1];assert np.all(magnitudes>0)
unit=vectors/magnitudes[:,:,None];shellfeatures=[]
for g in shells2:
    aa=np.array([a for _,a,_,_ in g]);bb=np.array([b for _,_,b,_ in g]);cos=np.einsum('nbi,nbi->nb',unit[:,aa,:],unit[:,bb,:]);assert np.max(abs(cos))<=1+1e-12;shellfeatures.append(cos.mean(axis=1))
net=np.linalg.norm(vectors.sum(axis=1),axis=1)
X=np.column_stack(shellfeatures+[magnitudes[:,a] for a in range(9)]+[net]);names=['shell1_mean_cos','shell2_mean_cos','shell3_mean_cos']+[f'Ni{a}_magnitude' for a in range(9)]+['Ni_net_magnetization']
assert X.shape==(500,13) and np.isfinite(X).all()
feature_rows=[];target_rows=[]
means=X[train_idx].mean(axis=0);stds=X[train_idx].std(axis=0,ddof=0);assert np.all(stds>0);XS=(X-means)/stds
for i,sid in enumerate(ids):
    row=dict(structure_id=sid,partition=membership[sid],DFT_outlier=sid in outliers,**{name:float(X[i,j]) for j,name in enumerate(names)},**{f'DFT_{name}_energy':float(y[i]) for name,y in energies.items()},energy_unit=UNIT);feature_rows.append(row)
    if sid in TARGETS:
        for j,name in enumerate(names):
            tr=X[train_idx,j];rank=float((np.sum(tr<X[i,j])+.5*np.sum(tr==X[i,j]))/300*100)
            target_rows.append(dict(structure_id=sid,partition=membership[sid],feature=name,value=float(X[i,j]),training_percentile_midrank=rank,training_mean=float(means[j]),training_std=float(stds[j]),training_standardized_value=float(XS[i,j]),training_min=float(tr.min()),training_median=float(np.median(tr)),training_max=float(tr.max())))
write('magnetic-features-all500.csv',feature_rows);write('target-feature-positions.csv',target_rows);write('Ni-neighbor-shell-bonds.csv',bondrows)
save('shell-definition.json',dict(distance_absolute_group_tolerance=shelltol,periodic_image_bounds_verified=[2,3],geometry_constant_all500=True,shells=shellmeta,magnetic_features='average unit-direction cosine per directed periodic bond,9 Ni magnitudes,Ni net vector-sum length; no Br moments',shell1_shell3_feature_max_difference=float(abs(X[:,0]-X[:,2]).max()),energy_unit=UNIT))
fig,axes=plt.subplots(4,4,figsize=(15,13))
for j,(name,ax) in enumerate(zip(names,axes.ravel())):
    ax.hist(X[:,j],bins=35,color='#aab4bf',alpha=.8,label='all500');ax.hist(X[train_idx,j],bins=35,histtype='step',color='black',linewidth=1,label='train300')
    for sid,col in zip(TARGETS,COLORS):ax.axvline(X[ix[sid],j],color=col,label=sid,linewidth=1)
    ax.set_title(name,fontsize=10);ax.grid(alpha=.15)
    if j==0:ax.legend(fontsize=7)
for ax in axes.ravel()[13:]:ax.set_visible(False)
fig.suptitle('Magnetic feature distributions: all500 / train300; target structure locations',fontsize=13);fig.tight_layout(rect=(0,0,1,.97));figure(fig,'magnetic-feature-distributions.png')

# OLS fit ONLY train300, validate100: shell-only and all requested features.
regression=[];coefficients=[];regression_predictions=[];design_info={};fig,axes=plt.subplots(2,3,figsize=(13,8))
for ri,(fitname,columns) in enumerate([('shell_only',[0,1,2]),('full_features',list(range(13)))]):
    design=np.column_stack([np.ones(500),XS[:,columns]]);A=design[train_idx];singular=np.linalg.svd(A,compute_uv=False);rank=int(np.linalg.matrix_rank(A));condition=float(singular[0]/singular[-1])
    design_info[fitname]=dict(columns=[names[c] for c in columns],design_columns=len(columns)+1,rank=rank,rank_deficient=rank<len(columns)+1,singular_values=singular.tolist(),condition_number=condition)
    for ei,(energy_name,en) in enumerate(energies.items()):
        baseline=float(en[train_idx].mean());weights,_,_,_=np.linalg.lstsq(A,en[train_idx]-baseline,rcond=None);pred=design@weights+baseline
        rawcoef=np.zeros(13)
        for c,w in zip(columns,weights[1:]):rawcoef[c]=w/stds[c]
        intercept=float(baseline+weights[0]-np.dot(rawcoef,means))
        for part,indices in [('train',train_idx),('validate',valid_idx)]:
            actual=en[indices];residual=pred[indices]-actual;ss=float(np.sum((actual-actual.mean())**2));r2=1-float(np.sum(residual**2))/ss
            regression.append(dict(fit=fitname,DFT_energy=energy_name,partition=part,structures=len(indices),R_squared=r2,RMSE=float(np.sqrt(np.mean(residual**2))),mean_absolute_error=float(abs(residual).mean()),design_rank=rank,design_columns=A.shape[1],beta_shell1=float(rawcoef[0]),beta_shell2=float(rawcoef[1]),beta_shell3=float(rawcoef[2]),beta_shell1_plus_shell3=float(rawcoef[0]+rawcoef[2]),J1_minus_beta_per_undirected_unit_spin_bond=float(-rawcoef[0]/shellmeta[0]['undirected_bonds']),J2_minus_beta_per_undirected_unit_spin_bond=float(-rawcoef[1]/shellmeta[1]['undirected_bonds']),J3_minus_beta_per_undirected_unit_spin_bond=float(-rawcoef[2]/shellmeta[2]['undirected_bonds']),J1_J3_independently_identifiable=rank==A.shape[1],energy_unit=UNIT))
        for j,c in enumerate(columns):coefficients.append(dict(fit=fitname,DFT_energy=energy_name,feature=names[c],raw_scale_coefficient=float(rawcoef[c]),standardized_coefficient=float(weights[j+1]),intercept=intercept,minimum_norm_solution=True,energy_unit=UNIT))
        for i,sid in enumerate(ids):regression_predictions.append(dict(fit=fitname,DFT_energy=energy_name,structure_id=sid,partition=membership[sid],DFT_label=float(en[i]),linear_fit_prediction=float(pred[i]),residual=float(pred[i]-en[i]),energy_unit=UNIT))
        ax=axes[ri,ei];ax.scatter(en[train_idx],pred[train_idx],s=10,alpha=.35,color='#888888',label='train');ax.scatter(en[valid_idx],pred[valid_idx],s=20,alpha=.6,color='#4c78a8',label='validation')
        for sid,col in zip(TARGETS,COLORS):ax.scatter(en[ix[sid]],pred[ix[sid]],s=45,color=col);ax.annotate(sid,(en[ix[sid]],pred[ix[sid]]),xytext=(3,3),textcoords='offset points',fontsize=7,color=col)
        lo=min(en.min(),pred.min());hi=max(en.max(),pred.max());ax.plot([lo,hi],[lo,hi],color='black',linestyle='--',linewidth=1);v=next(r for r in regression if r['fit']==fitname and r['DFT_energy']==energy_name and r['partition']=='validate');ax.set_title(f'{fitname} / {energy_name} | val R2={v["R_squared"]:.3f}');ax.set_xlabel('DFT band-energy');ax.set_ylabel('Linear fit predicted band-energy');ax.ticklabel_format(style='plain',useOffset=False);ax.grid(alpha=.15);ax.legend(fontsize=8)
fig.tight_layout();figure(fig,'linear-regression-train-validation.png')
write('linear-regression-results.csv',regression);write('linear-regression-coefficients.csv',coefficients);write('linear-regression-predictions.csv',regression_predictions);save('linear-regression-design.json',design_info)
save('feature-standardization.json',dict(fit_only_partition='train',training_count=300,features=names,means=means.tolist(),population_stds_ddof0=stds.tolist(),regression='unregularizedOLS centered energy minimum norm;validation never used for fit',coverage='Euclidean distance in13 train-standardized features;5nearest train neighbors averaged'))
print('Part2 feature/regression complete; shell1/3 diff',abs(X[:,0]-X[:,2]).max(),'ranks',[(k,v['rank'],v['design_columns']) for k,v in design_info.items()],flush=True)

# Part3: requested13D and sensitivity removing redundant third-shell feature.
meanerror=np.array([np.mean([validation_errors[m][ids[i]] for m in models]) for i in valid_idx]);coverage=[];coveragecorr=[];nnrows=[];coverage_definitions={}
for definition,columns in [('requested13D',list(range(13))),('drop_redundant_shell3',[0,1]+list(range(3,13)))]:
    distances=cdist(XS[valid_idx][:,columns],XS[train_idx][:,columns]);order=np.argsort(distances,axis=1,kind='stable')[:,:5];nearest=np.take_along_axis(distances,order,axis=1);means5=nearest.mean(axis=1);coverage_definitions[definition]=dict(feature_count=len(columns),features=[names[c] for c in columns])
    for vi,i in enumerate(valid_idx):
        coverage.append(dict(definition=definition,structure_id=ids[i],mean5NN_training_distance=float(means5[vi]),mean12_model_absolute_delta_E=float(meanerror[vi]),DFT_total_energy=float(energies['total'][i]),DFT_outlier=ids[i] in outliers,nearest5_training_ids=','.join(ids[train_idx[j]] for j in order[vi]),energy_unit=UNIT))
        for r,(j,d) in enumerate(zip(order[vi],nearest[vi])):nnrows.append(dict(definition=definition,validation_structure=ids[i],neighbor_rank=r+1,training_structure=ids[train_idx[j]],standardized_distance=float(d)))
    for scope,mask in [('all',np.ones(100,dtype=bool)),('exclude_DFT_outliers',np.array([ids[i] not in outliers for i in valid_idx]))]:
        rho,p=correlation(means5[mask],meanerror[mask]);coveragecorr.append(dict(definition=definition,scope=scope,validation_count=int(mask.sum()),x='mean_distance_to5_training_neighbors',y='mean12model_absolute_energy_error',Spearman_rho=rho,p_value_two_sided=p))
    if definition=='requested13D':
        requested_distance=means5
        fig,ax=plt.subplots(figsize=(7.5,5.3));ax.scatter(means5,meanerror,s=25,c=['#cc6666' if ids[i] in outliers else '#788896' for i in valid_idx],alpha=.8);ax.set_yscale('log')
        for sid,col in zip(TARGETS,COLORS):
            if sid in validation_errors[models[0]]:
                vi=list(valid_idx).index(ix[sid]);ax.scatter(means5[vi],meanerror[vi],s=65,color=col,edgecolor='black',linewidth=.4);ax.annotate(sid,(means5[vi],meanerror[vi]),xytext=(5,5),textcoords='offset points',fontsize=9,color=col)
        rho=coveragecorr[-2]['Spearman_rho'];ax.set_title(f'Validation coverage vs mean12model error | Spearman={rho:+.3f}');ax.set_xlabel('Mean distance to nearest5 training structures (train-standardized13D)');ax.set_ylabel('Mean absolute band-energy error across12models');ax.grid(alpha=.2);figure(fig,'training-coverage-vs-validation-error.png')
write('validation-training-coverage.csv',coverage);write('nearest5-training-structures.csv',nnrows);write('coverage-error-Spearman.csv',coveragecorr);save('coverage-definitions.json',coverage_definitions)

# Quantify high-energy/sparse-quartile enrichment in high-error tail,without claiming causation.
relationship=[];overallcorr=[]
for energy_name,en in energies.items():
    xx=en[valid_idx];r,p=correlation(xx,meanerror);overallcorr.append(dict(DFT_energy=energy_name,validation_count=100,error='mean12model_abs_delta_E',Spearman_rho=r,p_value_two_sided=p))
for variable,xx in [('DFT_total_energy',energies['total'][valid_idx]),('coverage_distance',requested_distance)]:
    order=np.argsort(xx,kind='stable');low=order[:25];high=order[-25:];toperr=np.argsort(-meanerror,kind='stable')[:10];threshold=float(np.quantile(xx,.75))
    relationship.append(dict(variable=variable,lower25_mean_absolute_error=float(meanerror[low].mean()),upper25_mean_absolute_error=float(meanerror[high].mean()),lower25_median_absolute_error=float(np.median(meanerror[low])),upper25_median_absolute_error=float(np.median(meanerror[high])),highest_error10_in_upper25_count=len(set(toperr)&set(high)),upper_quartile_threshold=threshold,energy_unit=UNIT))
write('high-energy-sparsity-error-enrichment.csv',relationship);write('DFT-energy-vs-mean12error-Spearman.csv',overallcorr)
write('validation-mean12model-error.csv',[dict(structure_id=ids[i],DFT_total_energy=float(energies['total'][i]),DFT_semicore_energy=float(energies['semicore'][i]),DFT_valence_energy=float(energies['valence'][i]),mean12_absolute_delta_E=float(meanerror[k]),coverage_distance=float(requested_distance[k]),DFT_outlier=ids[i] in outliers,energy_unit=UNIT) for k,i in enumerate(valid_idx)])

# Reports, with all unit-bearing quantities explicitly specified in prose.
lines=['# 模型能量误差与DFT能量关系','','所有能量、能量误差、线性系数单位为 **'+UNIT+'**（磁矩、夹角余弦和标准化距离另按其原输入或无量纲定义）。DFT能量是4×4等权网格最低288条spinor能带和；半芯态1–72、价带109–288，不是DFT总能量。全部CPU分析，直接复用已有DFT能谱和预测误差，没有新推理或求谱。误差为abs(E预测−EDFT)。','','## validation：100结构×12模型','']
lines+=table(['模型','总能量ρ','半芯态和ρ','价带和ρ'],[[m]+[next(r['Spearman_rho'] for r in corrrows if r['partition']=='validate' and r['model']==m and r['DFT_energy']==en and r['scope']=='all') for en in energies] for m in models])
for en in energies:lines+=['',f'![validation {en}](validate-error-vs-DFT-{en}.png)']
lines+=['','## 训练：300结构×G96 short/long','']+table(['模型','总能量ρ','半芯态和ρ','价带和ρ'],[[m]+[next(r['Spearman_rho'] for r in corrrows if r['partition']=='train' and r['model']==m and r['DFT_energy']==en and r['scope']=='all') for en in energies] for m in training_models])
for en in energies:lines+=['',f'![train {en}](train-error-vs-DFT-{en}.png)']
lines+=['','正ρ表示较高（较不负）的DFT能量对应更大的模型绝对误差。validation和训练分开计算，不合并结构或模型。散点纵轴为log，只改变显示、不改变Spearman。逐模型描述性p值及剔除既定14个DFT离群结构的敏感性结果见 [energy-error-Spearman.csv](energy-error-Spearman.csv)。']
(OUT/'energy-error-results.md').write_text('\n'.join(lines)+'\n')
lines=['# Ni磁构型特征及DFT能量线性拟合','','能量单位：**'+UNIT+'**。仅DFT标签和输入用于特征/拟合；300训练结构拟合，100validation检验。各Ni模长和净磁化强度沿用原输入磁矩单位（缓存未声明单位，不另推断）；净磁化=abs(Σ9Ni磁矩Cartesian向量)，不包含Br。','','## 周期Ni–Ni邻居壳层','','使用Cartesian pos及完整3D周期平移R@lattice，排除R=0自身；按距离1e-3绝对容差合并近简并距离，前三壳层分别计算相邻Ni单位方向余弦的平均值。周期image范围±2与±3结果一致；反向边成对，平均有向边与平均无向边相同。距离采用源pos/lattice的长度单位。','']
lines+=table(['壳层','距离均值','最小/最大距离','有向边数','无向边数','每Ni邻居数'],[[r['shell'],r['distance_mean'],f'{r["distance_min"]:.8g}/{r["distance_max"]:.8g}',r['directed_bonds'],r['undirected_bonds'],str(r['neighbors_per_Ni'])] for r in shellmeta])
lines+=['','## 500结构特征及目标位置','','![feature distributions](magnetic-feature-distributions.png)','','目标特征值、训练经验百分位及训练标准化z值：','']
for sid in TARGETS:
    lines+=['','### 结构'+sid,'']+table(['特征','原值','训练百分位%','训练z'],[[r['feature'],r['value'],r['training_percentile_midrank'],r['training_standardized_value']] for r in target_rows if r['structure_id']==sid])
lines+=['','## OLS线性回归','','拟合两组：仅3个壳层余弦；全部13特征（3壳层+9Ni模长+净磁化）。标准化参数只来自训练300；常数截距，普通最小二乘，不在validation调参。R²使用各自分区的DFT能量方差，不用训练均值替代validation基准。','']
lines+=table(['拟合','DFT能量','train R²','validation R²','validation RMSE','β1','β2','β3','β1+β3'],[[fit,en,next(r['R_squared'] for r in regression if r['fit']==fit and r['DFT_energy']==en and r['partition']=='train')]+[r[k] for k in ['R_squared','RMSE','beta_shell1','beta_shell2','beta_shell3','beta_shell1_plus_shell3']] for fit in ['shell_only','full_features'] for en in energies for r in regression if r['fit']==fit and r['DFT_energy']==en and r['partition']=='validate'])
lines+=['','![linear regression](linear-regression-train-validation.png)','',f'本3×3周期超胞中第1、第3壳层的平均余弦在500结构上最大差为{abs(X[:,0]-X[:,2]).max():.3g}；二者使用的磁矩原子对重复，因周期混叠无法独立识别J1、J3。表中β1/β3是lstsq最小范数分配，不能作为分别测得的交换常数；β1+β3与β2是可识别组合。完整设计秩和奇异值见 linear-regression-design.json。','','定义E=C+Σβ_s〈cosθ〉_s+其他特征项；若改写为E=C−ΣJ_s Σ_无向键 cosθ，则J_s=−β_s/N_s，每壳层无向键数N_s见上表。这只是占据态能带和的经验线性系数，未含磁矩模长乘积，且不是DFT总能量的物理交换常数。为避免误读，原始β和形式J均保存在 linear-regression-results.csv，J1/J3不可独立识别。','','[全部500特征和DFT能量](magnetic-features-all500.csv)、[目标位置](target-feature-positions.csv)、[回归R²及壳层系数](linear-regression-results.csv)、[全部线性系数](linear-regression-coefficients.csv)。']
(OUT/'feature-regression-results.md').write_text('\n'.join(lines)+'\n')
lines=['# validation训练覆盖度与平均模型误差','','距离特征为3壳层平均cos、9个Ni模长、Ni净磁化（13维）；逐列用300训练结构均值和总体标准差(ddof=0)标准化。每个validation计算到全部300训练结构的Euclidean距离，取最近5个距离的平均；误差为同一结构12模型absΔE的算术平均。单位：能量误差为**'+UNIT+'**，标准化距离无量纲。','','![coverage](training-coverage-vs-validation-error.png)','']
lines+=table(['特征定义','范围','validation数','Spearmanρ'],[[r['definition'],r['scope'],r['validation_count'],r['Spearman_rho']] for r in coveragecorr])
lines+=['','13维保留用户指定全部特征；因壳层1/3重复，另给移除重复壳层3的12维敏感性结果。两个定义均只使用训练标准化参数，不在validation选择特征。','','目标validation结构的位置：','']
lines+=table(['结构','平均5NN距离','12模型平均absΔE','最近5训练ID'],[[r['structure_id'],r['mean5NN_training_distance'],r['mean12_model_absolute_delta_E'],r['nearest5_training_ids']] for sid in TARGETS for r in coverage if r['definition']=='requested13D' and r['structure_id']==sid])
lines+=['','91属于训练集，不是validation距离查询；其各特征训练分位数已在特征报告中列出。','','高能量/高距离四分位的误差富集（只作描述，不作因果推断）：','']+table(['变量','低25%平均误差','高25%平均误差','低25%中位误差','高25%中位误差','最差10结构中位于高25%的数'],[[r['variable'],r['lower25_mean_absolute_error'],r['upper25_mean_absolute_error'],r['lower25_median_absolute_error'],r['upper25_median_absolute_error'],r['highest_error10_in_upper25_count']] for r in relationship])
lines+=['','[每validation距离及误差](validation-training-coverage.csv)、[最近5训练结构](nearest5-training-structures.csv)、[相关与敏感性结果](coverage-error-Spearman.csv)。低维汇总特征中的接近不能证明原始磁构型空间完全覆盖；这些距离可能掩盖逐原子方向模式。']
(OUT/'coverage-results.md').write_text('\n'.join(lines)+'\n')

# Integrity audit of all actually consumed retained sources;no model/inference calls.
save('source-hashes-before.json',protected)
fail=[p for p,h in protected.items() if sha(p)!=h];assert not fail,fail
assert source.stat().st_size==stat.st_size and source.stat().st_mtime_ns==stat.st_mtime_ns
save('source-integrity.json',dict(CPU_only=True,new_predictions=0,new_eigensolves=0,all_source_hashes_unchanged=True,source_file_count=len(protected),HANDOFF_unchanged=True,old_results_unchanged=True,source_graph_unchanged=True,failure_paths=fail))
save('key-findings.json',dict(energy_mean12_error_correlations=overallcorr,coverage_error_correlations=coveragecorr,high_energy_sparsity_enrichment=relationship,validation_regression=[r for r in regression if r['partition']=='validate'],shell1_shell3_max_difference=float(abs(X[:,0]-X[:,2]).max())))
lines=['# NiBr2 能量、磁构型与训练覆盖度','','单位：**'+UNIT+'**。全部CPU，只读复用已有预测/DFT能谱，无新推理或求谱；旧结果与HANDOFF哈希均未变。','','| 项目 | 结果 | 明细 |','|---|---|---|','| 1 能量与误差 | 100validation×12模型、300train×G96 short/long分别分析，总和/半芯态/价带各一组散点和Spearman | [逐模型相关与图](energy-error-results.md) |','| 2 磁构型特征 | 全500结构周期前三Ni壳层、9Ni模长及净磁化；train300拟合、validation100检验；目标位置全部列出 | [特征及回归](feature-regression-results.md) |','| 3 训练覆盖 | 训练标准化后validation到最近5train平均距离与12模型平均绝对误差；13维和去冗余12维均报告 | [覆盖度相关及图](coverage-results.md) |','','validation平均12模型误差与DFT能量相关：','']
lines+=table(['DFT能量','Spearmanρ'],[[r['DFT_energy'],r['Spearman_rho']] for r in overallcorr])
lines+=['','训练覆盖距离与平均12模型误差相关：','']+table(['特征','范围','Spearmanρ'],[[r['definition'],r['scope'],r['Spearman_rho']] for r in coveragecorr])
lines+=['','[全部关键数值](key-findings.json)、[源文件保护核验](source-integrity.json)。']
(OUT/'results.md').write_text('\n'.join(lines)+'\n')
print('KEY FINDINGS',json.dumps(dict(overall_energy_correlations=overallcorr,coverage=coveragecorr,enrichment=relationship,regression=[r for r in regression if r['partition']=='validate']),ensure_ascii=False),flush=True)
