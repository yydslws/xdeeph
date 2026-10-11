from tasklib import *
import storage_slim as slim
s=module('slim_mechanism',R/'control/storage-slim-20261011/v2/mechanism-slim.py')
s.initialize();g=s.G
mapping=np.load(io.BytesIO(g['z'].read('__info__:elements_orbital_map.npy')),allow_pickle=True).item()
pos=npy(g['z'],f'{g["ix"][g["inp"]["train"][0]]}:pos');lat=g['lat'].reshape(3,3)
# exact minimum over nearby supercell images, including skew-cell cases
import itertools
translations=np.array(list(itertools.product(range(-2,3),repeat=3)))@lat
location=[];orbital=[];shell_info={}
orb={28:['Ni_semicore_s']+['Ni_valence_s']*2+['Ni_semicore_p']*3+['Ni_valence_p']*3+['Ni_3d']*5,35:['Br_s']*3+['Br_p']*6+['Br_d_polarization']*10}
assert all(len(orb[int(a)])==n for a,n in zip(g['atoms'],g['counts']))
# Cluster minimum-image distances per atom-pair with 0.02 Angstrom tolerance.
dist=[]
for key in g['keys']:
 a,b=key[3:];dist.append(float(np.linalg.norm(pos[b]-pos[a]+translations,axis=1).min()))
pairs=['-'.join(sorted('Ni' if g['atoms'][a]==28 else 'Br' for a in key[3:])) for key in g['keys']]
for pair in sorted(set(pairs)):
 centers=[]
 for d in sorted(dist[i] for i,p in enumerate(pairs) if p==pair):
  if not centers or d-centers[-1]>.02:centers.append(d)
 shell_info[pair]=centers
for e,key in enumerate(g['keys']):
 a,b=key[3:];na,nb=g['counts'][a],g['counts'][b];onsite=np.all(key[:3]==0) and a==b
 oo=np.array([' + '.join(sorted([orb[int(g['atoms'][a])][i%na],orb[int(g['atoms'][b])][j%nb]])) for i in range(2*na) for j in range(2*nb)])
 if onsite:
  if g['atoms'][a]==28:
   ii=np.isin(np.arange(2*na)%na,[0,3,4,5]);jj=np.isin(np.arange(2*nb)%nb,[0,3,4,5]);ll=np.where(ii[:,None]|jj[None,:],'Ni_onsite_semicore_touch','Ni_onsite_valence').ravel()
  else:ll=np.full(4*na*nb,'Br_onsite')
 else:
  sh=int(np.argmin(abs(np.array(shell_info[pairs[e]])-dist[e])));ll=np.full(4*na*nb,f'{pairs[e]}_hopping_MIC_shell{sh}')
 location.extend(ll);orbital.extend(oo)
labels={};tags={}
for name,values in [('position',location),('orbital',orbital)]:
 labs,idx=np.unique(values,return_inverse=True);labels[name]=labs.tolist();tags[name]=idx
np.savez_compressed(E/'layer-index.npz',**tags)
save(E/'layer-definitions.json',dict(position_labels=labels['position'],orbital_labels=labels['orbital'],spin_labels=['h0_I','hx_sigma_x','hy_sigma_y','hz_sigma_z'],elements_orbital_map={str(k):v for k,v in mapping.items()},spatial_index_labels={str(k):v for k,v in orb.items()},principal_quantum_numbers='map only stores l, not n: Ni semicore indices0,3:6 follow existing inferred3s/3p; Ni3d inferred; radial s/p functions grouped by l, Br d are polarization; no unsupported unique n assigned',Ni_semicore_rule='onsite either endpoint spatial index in [0,3,4,5]; mixed semicore-valence assigned semicore',distance_rule='minimum norm(pos_b-pos_a+T@lattice) for T in [-2,2]^3; Angstrom; cluster tolerance0.02; R=0,a=b onsite separately; translated self hopping has MIC distance0; directed edges counted exactly once as stored',shell_minimum_distance_A=shell_info,labels=labels,sensitivity_bands='existing occupied1:288, NOT valence109:288'))
formal=load(R/'results/summaries/basis-seeds-followup-20261010-v1/models-plan.json');seeds=load(M/'models.json');wanted=['NiBr2-G96-short','NiBr2-G96-long','NiBr2-G96-long-seed43','NiBr2-G96-long-seed44','NiBr2-G160-long','NiBr2-B16-long','NiBr2-B20-long'];models=[]
for n in wanted:
 m=next(m for m in formal+seeds if m['id']==n).copy();source=Path(m['source_model']);m['epoch']=m['epoch'] if m['epoch'] is not None else int(next((source/f'params/{m["kind"]}.pytree').glob('epoch_*')).name[6:]);models.append(m)
save(E/'models.json',models)
paths=[R/'results/summaries/basis-seeds-followup-20261010-v1/models-plan.json',R/'results/NiBr2/band-exchange-first-order-20261010-v1/analysis-data.npz']
for m in models:
 p=Path(m['source_model']);paths += [p/'train.toml',p/'variables.json']
 for kind in ['params','states']:paths+=list((p/kind/f'{m["kind"]}.pytree'/f'epoch_{m["epoch"]}').rglob('*'))
 paths+=list(p.parent.glob('dataset_split.json'))
track(paths)
# same conservative submission estimate as v2 submit.py, plus bin arrays/figures budget
size=load(R/'control/storage-slim-20261011/v2/measured-sizes.json')['NiBr2']['stats_only_bytes'];estimate=7*300*size+100*2**20
save(E/'submission-estimate.json',dict(mode='stats-only',models=7,structures_each=300,persistent_bytes=estimate,persistent_GiB=estimate/2**30,limit_GiB=20,allowed=estimate<=20*2**30,node_local_peak_per_task_GiB=14,source='v2/submit.py conservative measured per-structure estimate plus100MiB bins and plots',gpu_requested=0))
assert estimate<=20*2**30
print('prepared',[(m['id'],m['epoch']) for m in models],len(location),{k:len(v) for k,v in labels.items()},flush=True)
