"""SOC direction features with periodic image enumeration; input only."""
import itertools
import numpy as np
GROUPS={'anisotropy':list(range(161,165)), 'dm':list(range(165,315)), 'chirality':[315], 'direction':list(range(161,316))}
def extra(rec,atoms):
 pos=np.asarray(rec['pos'],float);lat=np.asarray(rec['lattice'],float).reshape(3,3)
 mag=np.asarray(rec['magmom'],float);th,ph=np.deg2rad(mag[:,2]),np.deg2rad(mag[:,3]);u=np.c_[np.sin(th)*np.cos(ph),np.sin(th)*np.sin(ph),np.cos(th)]
 normal=np.cross(lat[0],lat[1]);normal/=np.linalg.norm(normal)
 magnetic=np.flatnonzero(np.isin(rec['x'],[24,28]));extent=np.ceil(7.5*np.linalg.norm(np.linalg.inv(lat),axis=0)).astype(int)+1
 shifts=np.array(list(itertools.product(*[range(-int(n),int(n)+1) for n in extent])))@lat
 rows=[]
 for atom in atoms:
  v=np.zeros(155)
  if rec['x'][atom]!=28:rows.append(v);continue
  vec=(pos[magnetic][None]+shifts[:,None]-pos[atom]).reshape(-1,3);directions=np.tile(u[magnetic],(len(shifts),1));d=np.linalg.norm(vec,axis=1);keep=(d>1e-7)&(d<=7.5+1e-9);vec,d,directions=vec[keep],d[keep],directions[keep]
  bins=np.clip(np.floor(d*10+.5).astype(int)-1,0,74);cross=np.cross(u[atom],directions);v[0]=(u[atom]@normal)**2
  # Retain three in-plane bond axes: sixfold averaging cancels cos2phi.
  near=d<=d.min()+.15;ip=u[atom]-(u[atom]@normal)*normal
  axes=np.array([lat[0],lat[1],lat[0]-lat[1]])
  axes=axes-(axes@normal)[:,None]*normal
  denom=np.linalg.norm(ip)*np.linalg.norm(axes,axis=1);good=denom>1e-12
  v[1:4][good]=2*(axes[good]@ip/denom[good])**2-1
  v[4:79]=np.bincount(bins,weights=np.einsum('ij,ij->i',cross,vec/d[:,None]),minlength=75)
  v[79:154]=np.bincount(bins,weights=cross@normal,minlength=75)
  nn=np.flatnonzero(near);values=[]
  for j,k in itertools.combinations(nn,2):
   if abs(np.linalg.norm(vec[j]-vec[k])-d.min())>.15:continue
   sign=np.sign(np.cross(vec[j],vec[k])@normal)
   if sign:values.append(sign*(u[atom]@np.cross(directions[j],directions[k])))
  v[154]=sum(values);rows.append(v)
 return np.asarray(rows)
