from onsite_lib import *
from scipy.stats import rankdata
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shutil
MODES=['baseline','constant_crossfit','per_structure_shift','Ni_d_replace','Br_p_replace','Ni_d_and_Br_p_replace']
def ci(v):return tuple(float(x) for x in np.quantile(v,[.025,.975]))
def table(rows,keys):
 return '| '+' | '.join(keys)+' |\n| '+' | '.join(['---']*len(keys))+' |\n'+'\n'.join('| '+' | '.join(str(r[k]) if not isinstance(r[k],float) else f'{r[k]:.6g}' for k in keys)+' |' for r in rows)+'\n'
def spearman_struct(a,f,draws):
 if np.ptp(f)<1e-10:return None,None,None,'构型中不变，相关无法定义'
 def corr(x,y):
  rx=rankdata(x);ry=rankdata(y)
  if np.std(rx)==0 or np.std(ry)==0:return np.nan
  return np.corrcoef(rx,ry)[0,1]
 rho=corr(a.ravel(),f.ravel());bs=np.array([corr(a[q].ravel(),f[q].ravel()) for q in draws]);valid=bs[np.isfinite(bs)]
 if len(valid)<1900:return float(rho),None,None,'有效 bootstrap 少于1900'
 lo,hi=ci(valid);return float(rho),lo,hi,'结构 bootstrap；同结构原子整体重抽'

def main():
 models=load(E/'models.json');draws=np.load(E/'bootstrap-structure-indices.npy');ref=np.load(M/'reference.npz');x=ref['X'];ids=list(map(str,ref['structures']));ev=np.load(M/'DFT-training-occupied-eigenvalues.npy');dft=ev[:,:,108:288].sum(2).mean(1)
 shiftrows=[];atomrows=[];corrrows=[];contribrows=[];jrows=[];maerows=[];gaugerows=[];verifications=[];judgments=[]
 fig,axs=plt.subplots(7,2,figsize=(11,21));fa,axatom=plt.subplots(7,1,figsize=(10,21));fj,aj=plt.subplots(figsize=(12,6))
 for mi,m in enumerate(models):
  name=m['id'];dest=E/'retry2/models'/name;receipt=load(dest/'receipt.json');assert receipt['status']=='done' and receipt['scratch_deleted']
  z=np.load(dest/'statistics.npz');assert list(map(str,z['structures']))==ids
  a=z['a'];mean=float(a.mean());std=float(a.std(ddof=1));ratio=mean/std;shiftrows.append(dict(model=name,mean=mean,std=std,mean_over_std=ratio,absolute_mean_over_std=abs(ratio),structure_mean_std=float(a.mean(1).std(ddof=1)),atoms=a.shape[1],structures=300))
  feat=[];bond=[];atoms=[]
  for ti,sid in enumerate(ids):
   with np.load(dest/'onsite'/f'{sid}.npz') as b:
    feat.append(b['magnetic_cosine']);bond.append(b['Ni_Br_bond_A']);atoms.append(b['Ni_atom'])
    assert b['Ni_model'].shape==(9,10,10) and b['Br_model'].shape==(18,12,12) and b['Br_radial_model'].shape==(18,2,6,6)
    for k,atom in enumerate(b['Ni_atom']):atomrows.append(dict(model=name,structure=sid,atom=int(atom),a=float(a[ti,k]),magnetic_cosine=float(feat[-1][k]),Ni_Br_bond_A=float(bond[-1][k])))
  for feature,f in [('magnetic_cosine',np.array(feat)),('Ni_Br_bond_A',np.array(bond))]:
   rho,lo,hi,status=spearman_struct(a,f,draws);corrrows.append(dict(model=name,feature=feature,Spearman=rho,CI95_low=lo,CI95_high=hi,status=status,feature_min=float(f.min()),feature_max=float(f.max()),bootstrap_n=2000))
  axatom[mi].boxplot(a,showfliers=False);axatom[mi].set_title(name+' by Ni atom');axatom[mi].set_xlabel('Ni atom ordinal');axatom[mi].set_ylabel('shift');axs[mi,0].hist(a.ravel(),bins=45);axs[mi,0].axvline(mean,color='red');axs[mi,0].set_title(name+' atom shifts');axs[mi,0].set_xlabel('Native H units')
  axs[mi,1].hist(a.mean(1),bins=35);axs[mi,1].set_title(name+' structure mean shifts');axs[mi,1].set_xlabel('Native H units')
  # Shared Huber weights use exactly v2's total first-order error, including
  # other blocks, NOT the Ni-only or individual a/b/c residuals.
  total=z['total'];parts=z['a_b_c'];lin,c=contribution(x,total,parts);boots=[]
  for start in range(0,2000,25):
   q=draws[start:start+25];_,bc=contribution(x[q],total[q],parts[q]);boots.append(bc)
  bs=np.concatenate(boots)
  for k,part in enumerate(['a_shift','b_relative_diagonal','c_offdiagonal']):
   lo,hi=ci(bs[:,k]);contribrows.append(dict(model=name,component=part,J13_contribution=float(c[k]),CI95_low=lo,CI95_high=hi,bootstrap_n=2000,total_first_order_J13=float(lin)))
  gauge=load(dest/'global-gauge.json');gaugerows.append(dict(model=name,**gauge))
  yy=np.column_stack([dft,z['energies']]);j=jfit(x,yy)[0];jboots=[]
  for start in range(0,2000,25):
   q=draws[start:start+25];jboots.append(jfit(x[q],yy[q]))
  bj=np.concatenate(jboots);ratios=bj[:,1:]/bj[:,0,None]
  for k,mode in enumerate(MODES):
   lo,hi=ci(ratios[:,k]);jrows.append(dict(model=name,correction=mode,J13_DFT=float(j[0]),J13_model=float(j[k+1]),ratio=float(j[k+1]/j[0]),CI95_low=lo,CI95_high=hi,paired_bootstrap=True,bootstrap_n=2000))
  rr=j[1:]/j[0];dif=abs(rr[1]-rr[3]);ld,hd=ci(ratios[:,1]-ratios[:,3]);near3=abs(rr[3]-1)<=.05
  if near3 and dif<=.05:judgment='常数修正接近 Ni 整块替换，可考虑简单修正或 Ni onsite 加权。'
  elif near3:judgment='Ni 整块替换拉近 1，常数不行；需处理结构或磁构型变化。'
  else:judgment='Ni 整块替换未进入距1为0.05的范围；如实保留其他误差，不硬归因。'
  judgments.append(dict(model=name,constant_vs_Ni_difference=float(dif),difference_CI95_low=ld,difference_CI95_high=hd,Ni_ratio_within_0p05_of_one=bool(near3),conclusion=judgment))
  # Match new inference to the same v2 execution statistics; energy differs only
  # by the harmless 180*c global gauge. This verifies the baseline and precision.
  old=np.load(V/'models'/name/'binned-statistics.npz');de=max(abs(z['energies'][:,0]+180*gauge['c']-old['window_energies'][:,2]));dt=max(abs(total-old['total_first_order']));assert de<2e-7 and dt<1e-8,(name,de,dt)
  verifications.append(dict(model=name,max_baseline_energy_difference_v2_after_gauge=float(de),max_first_order_difference_v2=float(dt),global_sensitivity_min=float(z['global_sensitivity'].min()),global_sensitivity_max=float(z['global_sensitivity'].max()),Ni_Sdd_identity_max_abs=gauge['Ni_Sdd_identity_max_abs']))
  vals=z['mae'].mean(0);sen=z['sensitivity'].mean(0);maerows.append(dict(model=name,Ni_d_diagonal_MAE=float(vals[0]),Ni_d_all_MAE=float(vals[1]),Br_p_MAE=float(vals[2]),all_matrix_MAE=float(vals[3]),Ni_d_mean_abs_sensitivity=float(sen[0]),Br_p_mean_abs_sensitivity=float(sen[1]),all_mean_abs_sensitivity=float(sen[2]),Ni_sensitivity_over_all=float(sen[0]/sen[2]),Ni_sensitivity_over_Br=float(sen[0]/sen[1])))
  offset=(mi-3)*.09;line=aj.plot(np.arange(5)+offset,rr[1:],'o',label=name)[0];aj.vlines(np.arange(5)+offset,np.quantile(ratios[:,1:],.025,axis=0),np.quantile(ratios[:,1:],.975,axis=0),color=line.get_color())
  np.savez_compressed(dest/'bootstrap-statistics.npz',J13=bj,a_b_c_J13=bs)
 fig.tight_layout();fig.savefig(E/'shift-distributions.png',dpi=150);plt.close(fig);fa.tight_layout();fa.savefig(E/'shift-by-atom.png',dpi=150);plt.close(fa)
 aj.axhline(1,color='black',ls='--');aj.set_xticks(np.arange(5),['constant crossfit','structure shift','Ni d replace','Br p replace','Ni d + Br p']);aj.set_ylabel('Exact J13 model / DFT');aj.legend(fontsize=7);fj.tight_layout();fj.savefig(E/'corrected-J-ratios.png',dpi=180);plt.close(fj)
 for filename,rows in [('shift-summary.csv',shiftrows),('shift-by-structure-atom.csv',atomrows),('correlations.csv',corrrows),('first-order-contributions.csv',contribrows),('corrected-J-ratios.csv',jrows),('matrix-MAE-sensitivity.csv',maerows),('global-gauge.csv',gaugerows),('baseline-verification.csv',verifications),('predefined-judgment.csv',judgments)]:csvout(E/filename,rows)
 finish_hashes()
 def short(m):return m.removeprefix('NiBr2-')
 longrow=next(r for r in shiftrows if r['model']=='NiBr2-G96-long');longj={r['correction']:r for r in jrows if r['model']=='NiBr2-G96-long'};lj=next(r for r in judgments if r['model']=='NiBr2-G96-long')
 first_answer=('按预设检验，G96 long seed42 的 Ni 3d 误差主要可用一个共同常数修正。' if lj['Ni_ratio_within_0p05_of_one'] and lj['constant_vs_Ni_difference']<=.05 else 'G96 long seed42 的 Ni 3d 误差不能简单说成所有结构偏同一个常数。')
 text=f"{first_answer}常数交叉修正后 J 比值为 {longj['constant_crossfit']['ratio']:.3f}，只修 Ni 3d 整块最多为 {longj['Ni_d_replace']['ratio']:.3f}（DFT=1）。{lj['conclusion']}\n\n"
 text+='7 个模型都用同一批 300 个训练结构，价带 109–288、16 k 点、纯方向 Huber。N3 fp64、bs=1、float64 磁矩、complex128、diffusion_iterations=2。每任务 CPU 4 核，数组无并发限制。\n\n'
 text+='先给每个模型拟合一个全局 c，使全部物理矩阵元的 delta 最接近 cS；所有结构共用一个 c。扣掉 cS 只把 180 条价带能量一起移常数，不改变 J。表中给出 c 和它解释的误差平方比例；逐结构全局 c 只作诊断，不拿来扣掉磁能差。\n\n'
 text+=table(gaugerows,['model','c','c_per_structure_std','error_squared_norm_explained_fraction'])
 text+='\nNi 只有一套 d，保存完整 10×10 自旋块；Br 有两套 p，各保存一个 6×6 自旋块，另存完整 12×12（含两套之间交叉块）；Br 修正替换两套 p 的完整块。Ni 平移按 h0 对 S_dd 最小二乘拟合，a=cS_dd，b=剩余对角，c=剩余非对角；S_dd 与 I 的偏差见 baseline-verification.csv。修正 1、2 减去 cS_dd，两自旋相同。\n\n'
 text+=table(shiftrows,['model','mean','std','mean_over_std'])
 text+='\n有符号的均值/标准差只描述偏置与变化量，不能单独说明 J 能修多少。分布图分别画所有原子的平移和逐结构平均平移；逐原子的全部数值也在 CSV。\n\n'
 text+=table(contribrows,['model','component','J13_contribution','CI95_low','CI95_high'])
 text+='\na、b、c 都是 h0 部分的一阶 J13 贡献，统一用 v2 全部误差的 Huber 权重。其他 Ni 自旋项和其他位置仍在总误差里，没有硬塞进这三项。\n\n'
 text+=table(corrrows,['model','feature','Spearman','CI95_low','CI95_high','status'])
 text+='\n磁构型指标是本原子与最近一壳 Ni（距离容差 0.02 Å）的夹角余弦平均，键长是最近一壳 Br 的平均距离。周期像按邻居逐个计数。若键长不变，Spearman 没有定义，不能填 0 或假造区间。\n\n'
 text+=table(jrows,['model','correction','ratio','CI95_low','CI95_high'])
 text+='\n常数交叉拟合按 seed=20261012 随机分为两个 150 结构半组，每半只使用另一半所有 Ni 原子的平均平移。五种修正统一作用在扣掉模型级全局 cS 的 H 上；DFT目标块保持原值。五种修正都实际重解 Hψ=ESψ，再按同一窗口拟合 J，不是一阶估计。配对结构 bootstrap 2000 次，seed=20261012；修正常数固定为本次交叉拟合值，区间不包含重新训练或重新拟合常数的额外不确定性。\n\n'
 text+=table(maerows,['model','Ni_d_diagonal_MAE','Ni_d_all_MAE','Br_p_MAE','all_matrix_MAE','Ni_sensitivity_over_all','Ni_sensitivity_over_Br'])
 text+='\nMAE 比较用未经全局平移处理的原始预测；全部矩阵元指存储的所有有向物理元素，不含 padding。敏感度是同一批元素上 |∂E/∂H| 的均值，用它与 MAE 一起判断 Ni d 是误差大还是 J 特别敏感。Ni d 对角 MAE 大于全部元素 MAE，说明局部误差确实偏大；Ni 的平均敏感度远大于全体或 Br，则同时说明这个位置对能量更敏感。能量敏感度的平均绝对值本身不等同于 J 敏感度，a/b/c 的回归贡献给出它实际随磁构型造成的 J 误差。所有 H、平移、MAE 和 J 都保持 v2 原生单位，不另行假定为 eV。\n\n'
 for r in judgments:text+=f"- {short(r['model'])}：常数与 Ni 整块的 J 比值差 {r['constant_vs_Ni_difference']:.3f}。{r['conclusion']}\n"
 text+='\n预设的“常数接近整块”阈值为差不超过 0.05；“拉近 1”另用距 1 不超过 0.05 作明确读表标准，原始比值和区间均保留，不能只按阈值忽略连续结果。\n\n'
 text+=f"/share 预计新增 {load(E/'submission-estimate.json')['estimated_share_GiB']:.3f} GiB（小于20 GiB）；推理只在节点本地保存临时原始 H，所有统计、小块和 SHA 校验通过后由 stats-only 入口删除。HANDOFF、7 个 checkpoint、输入图、v2 敏感度和结果开始/结束 SHA256 一致。结束 /share 可用 {shutil.disk_usage('/share').free/2**30:.2f} GiB。\n"
 (E/'results.md').write_text(text);save(E/'final-completion.json',dict(done=True,models=7,structures=300,bootstrap_n=2000,seed=20261012,all_unchanged=True,share_free_GiB=shutil.disk_usage('/share').free/2**30))
 print(text,flush=True)
if __name__=='__main__':main()
