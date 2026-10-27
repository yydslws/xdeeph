import sys
from pathlib import Path
R=Path('/share/lws/projects/xdeeph');sys.path.insert(0,str(R/'experiments/onsite-shift-train-vs-val-20261027-v1/control'))
from shared import *
from worker import update_handoff
from scipy.spatial.transform import Rotation
from scipy.linalg import expm
E=Path(__file__).resolve().parents[1];C=E/'control'

def selected(z,i):
 label=rd(z,f'{i}:label');keys=rd(z,f'{i}:edge_key');atoms=rd(z,f'{i}:x')
 edges=np.flatnonzero(np.all(keys[:,:3]==0,axis=1)&(keys[:,3]==keys[:,4])&(atoms[keys[:,3]]==28))
 return label,edges

def change(label,edges,w,dtype):
 a=label.astype(dtype).reshape(-1,2,2,19,19);new=a.copy();ix=np.arange(9,14)
 for e in edges:
  h=a[e][:,:,ix[:,None],ix].transpose(0,2,1,3).reshape(10,10)
  h=transform(h,w);new[e][:,:,ix[:,None],ix]=h.reshape(2,5,2,5).transpose(0,2,1,3)
 return new.reshape(label.shape)

def main():
 assert os.environ.get('SLURM_JOB_ID')
 setup(E);source=p.GRAPHS['NiBr2'];m=load(R/'experiments/onsite-shift-train-vs-val-20261027-v1/control/models.json')[0];ids=load(m['split'])['train']
 old=R/'experiments/ni3d-onsite-shift-20261012-v1/retry2/models/NiBr2-G96-long';target=0.;proof=[]
 for sid in ids:
  path=old/'onsite'/f'{sid}.npz'
  with np.load(path) as a:
   for pred,dft in zip(a['Ni_model'],a['Ni_DFT']):target+=float(abs(spinparts(pred-dft)[1]).sum())
  proof.append(dict(path=str(path),sha256=p.slim.sha(path)))
 stats=R/'experiments/j-error-decomposition-20261012-v2/models/NiBr2-G96-long/binned-statistics.npz'
 with np.load(stats) as a:assert set(map(str,a['structures']))==set(ids);total=float(a['position_abs_error_sum'].sum())
 f=target/total;w=int(2**max(1,int(np.ceil(np.log2((1-f)/f)))))
 save(C/'weight.json',dict(f=f,w=w,ideal_w=(1-f)/f,spin_vector_abs_error_sum=target,total_physical_abs_error_sum=total,structures=len(ids),baseline=m,sources=proof+[dict(path=str(stats),sha256=p.slim.sha(stats))]))
 result={str(np.dtype(dt)):dict(max_error=0.,changed_values=0,failed_structures=0,max_hermiticity_before=0.,max_hermiticity_after=0.,unchanged_slots=True) for dt in [np.complex64,np.complex128]};samples=[];fail=[]
 source_hash=p.slim.sha(source)
 with zipfile.ZipFile(source) as z:
  lookup={str(s):i for i,s in enumerate(rd(z,'__info__:all_structure_id'))}
  for sid in ids:
   label,edges=selected(z,lookup[sid]);assert label.dtype==np.complex64
   mask=np.zeros(label.reshape(-1,2,2,19,19).shape,bool);ix=np.arange(9,14)
   for e in edges:mask[e][:,:,ix[:,None],ix]=True
   mask=mask.reshape(label.shape)
   for dt in [np.complex64,np.complex128]:
    enc=change(label,edges,w,dt);dec=change(enc,edges,1/w,dt);delta=abs(dec-label);err=float(delta.max());d=result[str(np.dtype(dt))]
    d['max_error']=max(d['max_error'],err);d['changed_values']+=int(np.count_nonzero(dec!=label));d['failed_structures']+=int(err!=0);d['unchanged_slots'] &= bool(np.array_equal(enc[~mask],label[~mask]))
    for e in edges:
     a=label[e].reshape(2,2,19,19)[:,:,9:14,9:14].transpose(0,2,1,3).reshape(10,10)
     b=enc[e].reshape(2,2,19,19)[:,:,9:14,9:14].transpose(0,2,1,3).reshape(10,10)
     d['max_hermiticity_before']=max(d['max_hermiticity_before'],float(abs(a-a.conj().T).max()));d['max_hermiticity_after']=max(d['max_hermiticity_after'],float(abs(b-b.conj().T).max()))
    if dt==np.complex64 and err and len(fail)<5:
     pos=np.unravel_index(np.argmax(delta),delta.shape);fail.append(dict(structure=sid,index=list(map(int,pos)),original_real=float(label[pos].real),original_imag=float(label[pos].imag),decoded_real=float(dec[pos].real),decoded_imag=float(dec[pos].imag),error=err))
   if len(samples)<5:
    e=int(edges[0]);samples.append(label[e].reshape(2,2,19,19)[:,:,9:14,9:14].transpose(0,2,1,3).reshape(10,10).astype(np.complex128))
   print('CHECK',sid,flush=True)
 save(C/'roundtrip.json',dict(results=result,examples=fail,structures=len(ids),source=str(source),source_sha256=source_hash,source_unchanged=p.slim.sha(source)==source_hash))
 # Real-space SO(3) rotation and spin-1/2 representation from one axis-angle;
 # l=2 orbital unitary in spherical basis (any fixed real-orbital basis change conjugates both sides).
 rng=np.random.default_rng(20261027);sigma=np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]],complex);mm=np.arange(-2,3);lz=np.diag(mm);lp=np.zeros((5,5),complex)
 for j,mj in enumerate(mm[:-1]):lp[j+1,j]=np.sqrt(6-mj*(mj+1))
 L=np.array([(lp+lp.conj().T)/2,(lp-lp.conj().T)/(2j),lz]);rotation_errors=[];tr_errors=[];scalar_mix=[]
 T=np.kron(np.array([[0,1],[-1,0]]),np.eye(5))
 # orbital complex spherical basis needs m->-m time reversal with (-1)^m.
 To=np.zeros((5,5))
 for j,mj in enumerate(mm):To[4-j,j]=(-1.)**mj
 T=np.kron(np.array([[0,1],[-1,0]]),To)
 for h in samples:
  for j in range(5):
   rot=Rotation.random(random_state=rng);q=rot.as_rotvec();u=expm(-.5j*np.einsum('a,aij->ij',q,sigma));d=expm(-1j*np.einsum('a,aij->ij',q,L));U=np.kron(u,d)
   left=transform(U@h@U.conj().T,w);right=U@transform(h,w)@U.conj().T
   rotation_errors.append(float(np.linalg.norm(left-right)/np.linalg.norm(right)))
   sc,sp=spinparts(h);scalar_mix.append(float(np.linalg.norm(spinparts(U@sc@U.conj().T)[1])/np.linalg.norm(sc)))
  left=transform(T@h.conj()@T.conj().T,w);right=T@transform(h,w).conj()@T.conj().T;tr_errors.append(float(np.linalg.norm(left-right)/np.linalg.norm(right)))
 passed64=result['complex64']['max_error']==0
 symmetry=max(rotation_errors)<1e-12 and max(tr_errors)<1e-12
 save(C/'symmetry.json',dict(rotation_max_relative=max(rotation_errors),time_reversal_max_relative=max(tr_errors),scalar_to_spin_max_relative=max(scalar_mix),samples=len(samples),rotations_per_sample=5,passed=symmetry,orbital_basis='l=2 spherical, unitarily equivalent to real d basis; commutation basis independent',spin_major=True))
 gate=dict(passed=passed64 and symmetry,complex64_exact_roundtrip=passed64,symmetry=symmetry,w=w,f=f,small_training='not_started' if not passed64 else 'pending',formal_training_submitted=False)
 save(C/'pilot-gate.json',gate)
 if not passed64:
  txt=f"结论：pilot 硬门槛失败，尚不能判为物理上的有效/部分有效/无效；未提交正式训练，当前不建议扩展到 CrI3。complex64 自旋分解的加减舍入使编码再解码无法逐位还原。\n\n|检查|结果|\n|---|---|\n|训练结构|{len(ids)}|\n|误差份额 f|{f:.10g}|\n|理想 w / 实取 w|{(1-f)/f:.8g} / {w}|\n|complex64 最大还原误差 (eV)|{result['complex64']['max_error']:.12g}|\n|complex64 非零差值数 / 失败结构|{result['complex64']['changed_values']} / {result['complex64']['failed_structures']}|\n|complex128 诊断最大还原误差 (eV)|{result['complex128']['max_error']:.12g}|\n|旋转对易相对误差|{max(rotation_errors):.6g}|\n|时间反演对易相对误差|{max(tr_errors):.6g}|\n|Hermitian 编码前/后最大残差 (eV)|{result['complex64']['max_hermiticity_before']:.6g} / {result['complex64']['max_hermiticity_after']:.6g}|\n\n确定性全训练集代数检查，不涉及统计置信区间；物理指标及其95%区间未产生。完整证据见 control/roundtrip.json、symmetry.json、weight.json、pilot-gate.json。2的幂缩放本身精确，但自旋标量/矢量拆分再相加并不保持complex64逐位可逆。complex128仅作诊断，当前训练float_type=fp32不支持据此宣称同口径训练标签逐位可逆。未改宽容差、未用隐藏残差修复。\n\n按预声明在代数门槛失败处停止，因此小训练、正式训练、24结构转矩、K/J和傅里叶评估均未执行。模型、原图、split、配置及训练日志未修改；没有生成新训练图或checkpoint。\n"
  (E/'report.md').write_text(txt);update_handoff(E.name,f'pilot逐位还原门槛失败，w={w}、f={f:.6g}、complex64最大误差{result["complex64"]["max_error"]:.6g} eV，未训练/未扩展CrI3')
 else:
  raise RuntimeError('Exact gate passed: small-training stage must be implemented before formal training; no automatic gate bypass')
if __name__=='__main__':main()
