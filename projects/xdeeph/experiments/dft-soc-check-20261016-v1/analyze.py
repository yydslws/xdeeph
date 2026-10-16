import os,sys,time,json,hashlib,csv,ast,traceback,socket,subprocess
from pathlib import Path
import numpy as np,h5py
O=Path(__file__).resolve().parent; ROOT=O.parent.parent; OLD=O.parent/'zenodo-xdeeph-dataset-check-20261015-v1'
sys.path.insert(0,str(ROOT/'code'))
from evaluation.physical_consistency import decode_graph_labels
START=time.time(); rows=[]; shells=[]; examples={}; first_im={}; variation={}; nstruct={}; sym={}; symbols={24:'Cr',53:'I',28:'Ni',35:'Br'}
paths=[Path('/data/home/deeph/work/xDeepH')/m/'graph'/f'{m}-mag.train-{t}.memory.npz' for m,t in [('CrI3','HwithM'),('NiBr2','HSwithM')]]
public=OLD/'sample/CrI3/100_1/hamiltonians.h5'
inputs=paths+([public] if public.exists() else [])
# Include every auxiliary scientific input used and the decoder in the integrity receipts.
inputs += [OLD/'comparison.json',OLD/'sample-inspection.json',ROOT/'code/evaluation/physical_consistency.py']
if public.exists(): inputs += [public.parent/'element.dat', public.parent/'orbital_types.dat']
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def dump(name,obj): (O/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False))
def hashes():return {str(p):{'bytes':p.stat().st_size,'sha256':sha(p)} for p in inputs}
def stat(a):return (float(np.max(abs(a.imag))),float(np.sum(a.imag*a.imag)),float(np.sum(a.real*a.real)),a.size)
def analyze(material,sid,keys,blocks,els,source):
 accum={}
 for key,b in zip(keys,blocks):
  i,j=map(int,key[3:]);el=int(els[i]);on=bool(np.all(np.asarray(key[:3])==0) and i==j); n,m=b.shape[0]//2,b.shape[1]//2
  cat=symbols[el]+'_onsite' if on else 'hopping'
  spins={'uu':b[:n,:m],'dd':b[n:,m:],'ud':b[:n,m:],'du':b[n:,:m]}
  groups={cat:spins}
  if on:
   # OpenMX order: s,s,s; px,py,pz; px,py,pz; dz2,dx2-y2,dxy,dxz,dyz (twice for halogens).
   for typ,inds in [('p',slice(3,9)),('d',slice(9,n))]:groups[symbols[el]+'_onsite_'+typ]={s:a[inds,inds] for s,a in spins.items()}
   for shell,sl in [('p1',slice(3,6)),('p2',slice(6,9))]+[('d'+str(k+1),slice(9+5*k,14+5*k)) for k in range((n-9)//5)]:
    u=spins['uu'][sl,sl].imag;d=spins['dd'][sl,sl].imag
    sk=(source,material,symbols[el],shell)
    ss=sym.setdefault(sk,{'antisymmetric_max_eV':0.,'opposite_spin_max_eV':0.,'max_imag_eV':0.})
    ss['antisymmetric_max_eV']=max(ss['antisymmetric_max_eV'],float(abs(u+u.T).max()),float(abs(d+d.T).max()))
    ss['opposite_spin_max_eV']=max(ss['opposite_spin_max_eV'],float(abs(u+d).max()))
    ss['max_imag_eV']=max(ss['max_imag_eV'],float(abs(u).max()),float(abs(d).max()))
    vk=(source,material,i,shell)
    if vk not in first_im:first_im[vk]=(u.copy(),d.copy())
    variation[sk]=max(variation.get(sk,0.),float(abs(u-first_im[vk][0]).max()),float(abs(d-first_im[vk][1]).max()))
    lz=np.zeros_like(u)
    if shell[0]=='p':lz[0,1]=-1;lz[1,0]=1
    else:lz[1,2]=-2;lz[2,1]=2;lz[3,4]=-1;lz[4,3]=1
    shells.append((source,material,sid,symbols[el],shell,u.copy(),lz))
   if source=='public' and el==53 and not examples:
    examples.update({'atom_1based':i+1,'order':['px','py','pz'],'uu_real':spins['uu'][3:6,3:6].real.tolist(),'uu_imag':spins['uu'][3:6,3:6].imag.tolist(),'dd_real':spins['dd'][3:6,3:6].real.tolist(),'dd_imag':spins['dd'][3:6,3:6].imag.tolist()})
  for category,sp in groups.items():
   for spin,a in sp.items():
    mx,im2,re2,count=stat(a);v=accum.setdefault((category,spin),[0.,0.,0.,0,0]);v[0]=max(v[0],mx);v[1]+=im2;v[2]+=re2;v[3]+=count;v[4]+=1
 for (cat,spin),(mx,im2,re2,count,nb) in accum.items():
  rows.append({'source':source,'material':material,'structure':str(sid),'block_type':cat,'spin_block':spin,'imag_max_abs_eV':mx,'imag_norm_over_real_norm':float(np.sqrt(im2/re2)) if re2 else (0. if im2==0 else None),'imag_frobenius_eV':float(np.sqrt(im2)),'real_frobenius_eV':float(np.sqrt(re2)),'matrix_elements':count,'blocks':nb})
def main():
 before=hashes();dump('sha256-before.json',before); print('initial hashes complete',flush=True)
 old=json.loads((OLD/'comparison.json').read_text())
 if public.exists():
  els=np.loadtxt(public.parent/'element.dat',dtype=int).ravel()
  with h5py.File(public,'r') as f:
   keys=[ast.literal_eval(k) for k in f]; blocks=[f[k][()] for k in f]
  keys=np.asarray(keys);keys[:,3:]-=1;analyze('CrI3','100_1',keys,blocks,els,'public')
 for material,path in zip(['CrI3','NiBr2'],paths):
  with np.load(path,allow_pickle=True) as z:
   ids=z['__info__:all_structure_id'].astype(str);nstruct[material]=len(ids);mp=z['__info__:elements_orbital_map'].item();common=int(z['__info__:common_orbital_num'])
   perm=old['materials'][material]['orbital_convention_audit']['per_element_permutation']
   inverses={int(e):np.argsort(v['graph_to_public_spinful_indices']) for e,v in perm.items()}
   for idx,sid in enumerate(ids):
    els=z[f'{idx}:x'];counts=np.array([sum(2*int(l)+1 for l in mp[int(e)]) for e in els]);keys=z[f'{idx}:edge_key']
    blocks=decode_graph_labels(z[f'{idx}:label'],z[f'{idx}:shape_mask'],keys,counts,common)
    blocks=[b[np.ix_(inverses[int(els[k[3]])],inverses[int(els[k[4]])])] for k,b in zip(keys,blocks)]
    analyze(material,sid,keys,blocks,els,'graph')
    if idx%100==0:print(material,idx,'/',len(ids),flush=True)
  print(material,'complete',flush=True)
 with (O/'soc-stats.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 summary=[]
 for k in sorted({(r['source'],r['material'],r['block_type'],r['spin_block']) for r in rows}):
  rr=[r for r in rows if (r['source'],r['material'],r['block_type'],r['spin_block'])==k]
  summary.append(dict(zip(['source','material','block_type','spin_block'],k),structures=len(rr),imag_max=max(r['imag_max_abs_eV'] for r in rr),imag_median=float(np.median([r['imag_max_abs_eV'] for r in rr])),ratio_max=max(r['imag_norm_over_real_norm'] for r in rr),ratio_median=float(np.median([r['imag_norm_over_real_norm'] for r in rr]))))
 dump('summary.json',summary);dump('public-p-example.json',examples)
 diagnostics=[dict(zip(['source','material','element','shell'],k),**v,structure_variation_max_eV=variation[k]) for k,v in sym.items()];dump('shell-diagnostics.json',diagnostics)
 fit=[]
 # Fits are only scientifically reported if halogen p imaginary parts exceed a conservative noise floor.
 for material,hal in [('CrI3','I'),('NiBr2','Br')]:
  signal=max(r['imag_max'] for r in summary if r['source']=='graph' and r['material']==material and r['block_type']==hal+'_onsite_p' and r['spin_block'] in ['uu','dd'])
  if signal>1e-5:
   for key in sorted({(s[0],s[1],s[3],s[4]) for s in shells if s[1]==material}):
    a=[]
    for s in shells:
     if (s[0],s[1],s[3],s[4])!=key:continue
     u,lz=s[5:];lam=2*float(np.sum(u*lz)/np.sum(lz*lz));res=u-lam*lz/2
     a.append((*s[:5],lam,float(np.linalg.norm(res)),float(np.linalg.norm(u)),float(abs(res).max())))
    l=np.array([s[5] for s in a]);res2=sum(s[6]**2 for s in a);im2=sum(s[7]**2 for s in a)
    fit.append(dict(zip(['source','material','element','shell'],key),lambda_median_eV=float(np.median(l)),lambda_min_eV=float(l.min()),lambda_max_eV=float(l.max()),residual_relative=float(np.sqrt(res2/im2)) if im2 else 0.,residual_max_eV=max(s[8] for s in a)))
 dump('lambda-fit.json',fit)
 after=hashes();dump('sha256-after.json',after);assert before==after,'input SHA256 mismatch'
 report(summary,diagnostics,fit)
 elapsed=time.time()-START
 receipt={'status':'complete','job_id':os.environ.get('SLURM_JOB_ID'),'node':socket.gethostname(),'elapsed_seconds':elapsed,'resources':{'cpus':4,'memory':'16G','time_limit':'02:00:00','gpus':0,'excluded_node':'qdd10nb24a01g1'},'structures':nstruct,'sha256_passed':before==after,'files_checked':len(inputs),'hashes_before':before,'hashes_after':after,'public_sample_present':public.exists(),'output_bytes':sum(p.stat().st_size for p in O.rglob('*') if p.is_file()),'no_inference_no_training_no_network':True}
 assert receipt['output_bytes']<50*1024*1024;dump('completion.json',receipt);print('COMPLETE',elapsed,flush=True)
def report(summary,diag,fit):
 lines=[];decisions={}
 for mat,hal in [('CrI3','I'),('NiBr2','Br')]:
  mx=max(r['imag_max'] for r in summary if r['source']=='graph' and r['material']==mat and r['block_type']==hal+'_onsite_p' and r['spin_block'] in ['uu','dd'])
  d=next(r for r in diag if r['source']=='graph' and r['material']==mat and r['element']==hal and r['shell']=='p1')
  f=next((r for r in fit if r['source']=='graph' and r['material']==mat and r['element']==hal and r['shell']=='p1'),None)
  confirmed=mx>1e-5 and f is not None and f['residual_relative']<1e-3 and d['antisymmetric_max_eV']<1e-8 and d['opposite_spin_max_eV']<1e-8 and d['structure_variation_max_eV']<1e-3
  decisions[mat]='开了自旋轨道耦合' if confirmed else ('没开自旋轨道耦合' if mx<=1e-8 else '不确定')
 lines += [f"结论：CrI3 {decisions['CrI3']}；NiBr2 {decisions['NiBr2']}。",'', '判断范围为指定数据中的原始 DFT Hamiltonian；没有读取 DFT 输入开关，不反推具体输入参数。CrI3 公开原始样本与全部本地图分别检查；NiBr2 由全部本地图及旧实验已验证的公开样本映射判断。', '',f"本次实际检查本地图 CrI3 {nstruct['CrI3']} 个、NiBr2 {nstruct['NiBr2']} 个结构，未使用 split 取子集。公开 CrI3 100_1 样本{'存在并已检查' if public.exists() else '已不存在，跳过'}。",'', '**计算原理与约定**','',
 'OpenMX 使用 px、py、pz 等实数轨道；旧实验对 NiBr2 overlaps.h5 的逐文件检查记录为 float64（sample-inspection.json），也支持实数轨道基组。NiBr2 原始 S 文件已由旧实验删除，本次只读该收据，不重新下载。', '',
 '在没有 SOC、实数势及沿 z 的交换场的前提下，H↑↑、H↓↓ 应为纯实数，虚部仅剩数值噪声。非共线交换场可使自旋非对角块为复数，因此 H↑↓、H↓↑ 虚部本身不是 SOC 证据。DFT+U 也可能使 Cr、Ni onsite d 块变复数，故将其单独列出，以 I、Br onsite p 及 hopping 同自旋块为主要证据。', '',
 'SOC 的 λL·S 中，λLzSz 为 H↑↑ 加 +λLz/2、H↓↓ 加 −λLz/2。实轨道中的 Lz 是纯虚数反对称矩阵，只连接同壳层的相应轨道；这一项本身不随磁矩方向改变。同一固定几何/基组下应出现近似不变的反对称、反号信号；若几何和自洽势变化，不能要求数值严格相同。', '',
 '量级参考（文献常识，不是本次结果）：I 5p λ 约 0.6 eV，Br 4p 约 0.3 eV，Cr、Ni 3d 为几十 meV；若存在，卤素 onsite p 虚部通常达到百 meV。', '',
 '自旋顺序为前 n 个 ↑、后 n 个 ↓（n=14 或 19），不是交错。依据：decode_graph_labels 明确把标签 reshape 为 (spin_row,spin_col,orbital_row,orbital_col)，再转成 (spin_row,orbital_row,spin_col,orbital_col)；shape_mask 逐边核验。旧实验固定轨道置换对公开原始矩阵与解码图逐块匹配，置换保持两个 n 维自旋扇区，最大误差约 3.8e-6 eV，与 float32 量化相符。', '',
 '本次仅复用旧实验最终验证的纯置换，不使用早期诊断拟合相位、不缩放、不厄米化。图→OpenMX 空间索引为 [0,1,2,4,5,3,7,8,6,11,13,9,12,10]，19 轨道再接 [16,18,14,17,15]；用逆置换恢复原始顺序。两种材料两个自旋相同。Hamiltonian 单位为 eV（旧实验已验证图与公开数据 1:1）。', '',
 'Cr/Ni 壳层为 [0,0,0,1,1,2]，I/Br 为 [0,0,0,1,1,2,2]。原始空间顺序为 s1,s2,s3；p1(px,py,pz)；p2(px,py,pz)；d1(dz²,dx²−y²,dxy,dxz,dyz)，卤素再接 d2。同壳层 p 的 Im(Lz)=[[0,−1,0],[1,0,0],[0,0,0]]（ℏ=1）；d 的非零元为 (dx²−y²,dxy)=−2、(dxy,dx²−y²)=2、(dxz,dyz)=−1、(dyz,dxz)=1。', '',
 '**统计定义与表**','',
 '虚部最大值 M=max|Im H_ab|：在同一结构、块类型、自旋块的全部矩阵元上取最大。范数比 R=√Σ(Im H_ab)² / √Σ(Re H_ab)²：将该类所有块合并后计算 Frobenius 范数比，不平均各块的比值；所有表中虚部最大值均为 eV，R 无量纲。', '',
 'onsite 指 R晶格=(0,0,0) 且原子 i=j；其余全部归 hopping，包括周期自身像。onsite_p/d 为该原子全部 p/d 轨道的子矩阵（含径向壳层之间的元）。全图表的“中位数”为各结构 M 或 R 的中位数，“最大”为各结构统计的最大值。CSV 同时保留 uu、dd、ud、du 的逐结构统计，以下重点列 uu、dd。', '',
 '|来源|材料|块类型|自旋|M 最大|M 中位数|R 最大|R 中位数|','|---|---|---|---|---:|---:|---:|---:|']
 for r in summary:
  if r['spin_block'] not in ['uu','dd']:continue
  lines.append('|'+ '|'.join([r['source'],r['material'],r['block_type'],r['spin_block']]+[f"{r[k]:.8e}" for k in ['imag_max','imag_median','ratio_max','ratio_median']])+'|')
 lines += ['','**公开 CrI3 中一个 I 原子的第一个 p 壳层**','']
 if examples:
  lines += [f"原子（1-based）{examples['atom_1based']}，行列均为 px,py,pz；单位 eV。"]
  for k in ['uu_real','uu_imag','dd_real','dd_imag']:lines += ['',k,'```text',np.array2string(np.array(examples[k]),precision=12,suppress_small=False),'```']
 else:lines+=['公开样本缺失，无可抄录矩阵。']
 lines += ['','**壳层形状与 λ**','',
 '反对称残差 A=max|Im Hσσ+(Im Hσσ)ᵀ|，反号残差 B=max|Im H↑↑+Im H↓↓|，均跨原子与结构取最大。结构变化 V 为同一原子同壳层相对第一个结构的逐元虚部最大差；这些量均为 eV。纯零矩阵同样满足这些条件，不能据此声称有 SOC。', '',
 '|来源|材料|元素/壳层|虚部最大|A|B|V|','|---|---|---|---:|---:|---:|---:|']
 for r in diag:lines.append('|'+ '|'.join([r['source'],r['material'],r['element']+'/'+r['shell']]+[f"{r[k]:.8e}" for k in ['max_imag_eV','antisymmetric_max_eV','opposite_spin_max_eV','structure_variation_max_eV']])+'|')
 if fit:
  lines+=['','λ 以 H↑↑ 同壳层虚部最小二乘拟合：λ=2⟨Im Lz,Im H↑↑⟩/||Im Lz||²。相对残差是所有拟合样本残差平方和开方除以虚部平方和开方；λ 的范围覆盖全部原子、结构。该值仅在信号符合 SOC 结构时可解释为有效 SOC 强度；DFT+U 的 d 块混入需谨慎。','','|来源|材料|元素/壳层|λ 中位数 eV|λ 最小|λ 最大|相对残差|残差最大 eV|','|---|---|---|---:|---:|---:|---:|---:|']
  for r in fit:lines.append('|'+ '|'.join([r['source'],r['material'],r['element']+'/'+r['shell']]+[f"{r[k]:.8e}" for k in ['lambda_median_eV','lambda_min_eV','lambda_max_eV','residual_relative','residual_max_eV']])+'|')
 else:lines+=['','I、Br 的 onsite p 同自旋虚部没有明显信号，不做 λ 拟合；Cr、Ni 的 p、d 壳层也不报告无物理意义的噪声拟合值。']
 lines += ['','**保护与执行收据**','',f"仅一个 CPU Slurm 作业 {os.environ.get('SLURM_JOB_ID')}，4 核、16G、2 小时上限、零 GPU，排除 qdd10nb24a01g1。全量文件 SHA256 在任何科学数据分析前及结束后各计算一次，全部一致，详见 completion.json 与 sha256-before/after.json。没有推理、训练或互联网访问；没有写入图、split、旧实验或 HANDOFF。所有新增文件只在本实验目录，实际字节数记录于 completion.json，低于 50 MB。"]
 (O/'report.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':
 try:main()
 except BaseException:
  dump('failure.json',{'job_id':os.environ.get('SLURM_JOB_ID'),'elapsed_seconds':time.time()-START,'traceback':traceback.format_exc()});raise
