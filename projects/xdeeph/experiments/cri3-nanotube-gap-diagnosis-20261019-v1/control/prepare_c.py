from common import *
import sys,numpy as np,copy
from scipy.optimize import brentq
from analyze_ab import edgekeys
assert (E/'intermediate-conclusion.md').exists()
g=json.loads((O/'structure.json').read_text());pos=np.array(g['tube_pos_A']);x=np.array(g['tube_elements']);lat=np.array(g['tube_lattice_A']);center=np.diag(lat)[:2]/2;xy=pos[:,:2]-center;rad=np.linalg.norm(xy,axis=1);unit=xy/rad[:,None];layer=np.sign(rad-g['tube_radius_A']);layer[x==24]=0
flatx=np.array(g['primitive_elements']);flatp=np.array(g['primitive_pos_A']);flatlat=np.array(g['primitive_lattice_A']);flatlayer=np.sign(flatp[:,2]-g['Cr_layer_z_A'])
def shellmean(p,x,lat,mask):
 shifts=np.array([[a,b,c] for a in [-1,0,1] for b in [-1,0,1] for c in [-1,0,1]])@lat
 cr=np.concatenate([p[x==24]+sh for sh in shifts]);ds=np.linalg.norm(p[mask,None,:]-cr[None,:,:],axis=2);return float(np.sort(ds,axis=1)[:,:2].mean())
height=pos.copy();fits=[]
for side,sgn in [('inner',-1),('outer',1)]:
 mask=(x==53)&(layer==sgn);fm=(flatx==53)&(flatlayer==sgn);target=shellmean(flatp,flatx,flatlat,fm)
 def moved(delta):
  p=pos.copy();p[mask,:2]+=delta*unit[mask];return p
 delta=brentq(lambda d:shellmean(moved(d),x,lat,mask)-target,-.5,.5,xtol=1e-12);height[mask,:2]+=delta*unit[mask];fits.append(dict(layer=side,target_planar_mean_CrI_A=target,original_tube_mean_CrI_A=shellmean(pos,x,lat,mask),radial_delta_A=delta,final_tube_mean_CrI_A=shellmean(height,x,lat,mask)))
variants={'I-height-match':height}
for frac in [-.01,.01]:
 p=pos.copy();p[:,:2]+=g['tube_radius_A']*frac*unit;variants['radius-minus1pct' if frac<0 else 'radius-plus1pct']=p
# Include both original and DFT band edges, then evenly distributed old-grid points.
summary=list(csv.DictReader((O/'summary.csv').open()));r=next(r for r in summary if r['model']=='CrI3-G160-long-seed42' and r['magnetic_structure']=='radial');points=set([0,59,int(r['VBM_k_index']),int(r['CBM_k_index'])])
from analyze_ab import paper
p=paper()['radial-DFT'];points.update([int(np.argmax(p[:,2239])),int(np.argmin(p[:,2240]))]);must=sorted(points)
for i in np.rint(np.linspace(0,59,10)).astype(int):
 if len(points)<10:points.add(int(i))
for i in range(60):
 if len(points)>=10:break
 points.add(i)
for name,p in variants.items():
 v=E/'variants'/name;v.mkdir(parents=True,exist_ok=True);gg=copy.deepcopy(g);gg['tube_pos_A']=p.tolist();gg['diagnosis_variant']=name;save(v/'structure.json',gg)
 # These are read-only references; all output destinations are new variant directories.
 (v/'gates').symlink_to(O/'gates',target_is_directory=True)
save(C/'C-plan.json',dict(model='CrI3-G160-long-seed42',mag='radial',k_indices=sorted(points),mandatory_indices=must,pilot_variant='I-height-match',pilot_k_indices=[0,59],I_height_fits=fits,radius_rule='Cr radius ±1%; preserve signed I heights, azimuths, z and lattice',variants=list(variants),solver_source=str(O/'control/bands_workflow.py')))
print(json.dumps(dict(kpoints=sorted(points),fits=fits),indent=2))
