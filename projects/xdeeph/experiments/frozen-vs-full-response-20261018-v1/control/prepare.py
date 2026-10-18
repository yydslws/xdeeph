from response_core import *
import itertools
paths=[Path('/share/lws/AGENTS.md'),R/'AGENTS.md',R/'HANDOFF.md',C/'predeclared.md',*GRAPHS.values(),LK/'models.json',LK/'selection.json']
paths+=list(LK.glob('*.py'))+list(OSC.glob('*.py'))+[C/'response_core.py',Path(p.slim.__file__)]
for m in MS:
 paths.append(Path(m['split']));paths.extend(f for f in Path(m['source_model']).rglob('*') if f.is_file())
paths+=list((R/'experiments/cri3-exchange-j-20261016-v1/overlap').glob('*.npz'))
save(C/'sha256-before.json',{str(q):sha(q) for q in sorted(set(paths))});save(C/'models.json',MS);save(C/'selection.json',SEL)
allpairs=[];summary=[];groupsout={}
for mat,src in GRAPHS.items():
 with zipfile.ZipFile(src) as z:
  ids=list(map(str,rd(z,'__info__:all_structure_id')));records=[];groups=[]
  for i,sid in enumerate(ids):
   rec={k:rd(z,f'{i}:{k}') for k in ['x','pos','lattice','magmom']};records.append(rec)
   for group in groups:
    ref=records[group[0]]
    if np.array_equal(ref['x'],rec['x']) and np.max(abs(ref['pos']-rec['pos']))<=1e-6 and np.max(abs(ref['lattice']-rec['lattice']))<=1e-6:group.append(i);break
   else:groups.append([i])
  bins=[0,5,20,60,120,180.00001];hist=[0]*5
  for gi,group in enumerate(groups):
   for a,b in itertools.combinations(sorted(group,key=lambda i:ids[i]),2):
    ua,ub=unit(records[a]),unit(records[b]);mag=np.isin(records[a]['x'],[24,28]);angles=np.rad2deg(np.arccos(np.clip(np.sum(ua[mag]*ub[mag],axis=1),-1,1)));rms=float(np.sqrt(np.mean(angles**2)));binidx=int(np.searchsorted(bins,rms,side='right')-1);hist[binidx]+=1
    allpairs.append(dict(material=mat,geometry=gi,id1=ids[a],id2=ids[b],index1=a,index2=b,angle_rms_deg=rms,angle_max_deg=float(max(angles)),magnitude_max_difference=float(np.max(abs(records[a]['magmom'][mag,1]-records[b]['magmom'][mag,1]))),angle_bin=binidx))
  groupsout[mat]=[[ids[i] for i in g] for g in groups];summary.append(dict(material=mat,structures=len(ids),geometry_groups=len(groups),groups_with_pairs=sum(len(g)>1 for g in groups),pairs=sum(hist),angle_bins=hist,confirmatory_eligible=sum(hist)>=20 and sum(len(g)>1 for g in groups)>=4))
csvout(E/'same-geometry-pairs.csv',allpairs);save(E/'geometry-inventory.json',dict(summary=summary,groups=groupsout,tolerance_A=1e-6));print(summary,flush=True)
save(E/'completion.json',dict(done=False,status='pilot_preparation',DFT_pairs_inventory=summary));print('PREPARED',flush=True)
