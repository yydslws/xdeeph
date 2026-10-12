from onsite_lib import *
from scipy import linalg
import shutil
rows=[];radial=[]
for m in load(E/'models.json'):
 dest=E/'retry2/models'/m['id'];g=load(dest/'global-gauge.json');cs=g['c'];brmae=[]
 for p in sorted((dest/'onsite').glob('*.npz')):
  with np.load(p) as z:
   for atom,pred,dft,ov,se in zip(z['Ni_atom'],z['Ni_model'],z['Ni_DFT'],z['Ni_Sdd'],z['Ni_sensitivity']):
    delta=pred-dft-cs*linalg.block_diag(ov,ov);h0=(delta[:5,:5]+delta[5:,5:])/2
    a=float(np.trace(h0).real/5);aa=a*np.eye(5);bb=np.diag(np.diag(h0-aa));cc=h0-aa-bb
    assert abs(np.trace(h0).imag)<1e-10 and np.max(abs(h0-aa-bb-cc))<1e-12
    r=dict(model=m['id'],structure=str(z['structure']),atom=int(atom),a=a,b_diagonal_MAE=float(abs(np.diag(bb)).mean()),c_offdiagonal_MAE=float(abs(cc)[~np.eye(5,dtype=bool)].mean()),b_frobenius=float(np.linalg.norm(bb)),c_frobenius=float(np.linalg.norm(cc)))
    for tag,b in [('a',aa),('b',bb),('c',cc)]:r[tag+'_first_order_energy']=float((se*linalg.block_diag(b,b)).real.sum())
    rows.append(r)
   brmae.append(abs(z['Br_radial_model']-z['Br_radial_DFT']).mean(axis=(0,2,3)))
 bm=np.array(brmae).mean(0);radial.append(dict(model=m['id'],Br_first_p_6x6_MAE=float(bm[0]),Br_second_p_6x6_MAE=float(bm[1]),Br_two_radial_6x6_mean_MAE=float(bm.mean())))
csvout(E/'onsite-decomposition-by-structure-atom.csv',rows);csvout(E/'Br-p-radial-MAE.csv',radial)
finish_hashes()
text=(E/'results.md').read_text();text+='\n逐结构逐原子的 b 对角误差、c 非对角误差大小及 a/b/c 一阶能量见 onsite-decomposition-by-structure-atom.csv；Br 两套 p 各自的 6×6 MAE 见 Br-p-radial-MAE.csv。小块和推理回执均在 retry2/models/<模型>/。\n'
(E/'results.md').write_text(text)
save(E/'supplement-completion.json',dict(done=True,Ni_atom_rows=len(rows),models=len(radial),all_unchanged=True,share_free_GiB=shutil.disk_usage('/share').free/2**30))
print('SUPPLEMENT COMPLETE',len(rows),flush=True)
