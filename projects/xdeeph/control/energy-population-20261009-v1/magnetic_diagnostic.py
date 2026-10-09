import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['JAX_PLATFORMS']='cpu'
import json,csv,zipfile,sys
from pathlib import Path
import numpy as np
ROOT=Path('/share/lws/projects/xdeeph');C=ROOT/'control/energy-population-20261009-v1';OUT=ROOT/'results/NiBr2/energy-population-20261009-v1/diagnostic';OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/'code'))
from evaluation.directional_benchmark_inputs import read_npy,to_cartesian
split=json.loads((ROOT/'checkpoints/NiBr2/capacity-scan-gaussian-n96/dataset_split.json').read_text())
with zipfile.ZipFile(ROOT/'datasets/NiBr2-graph/NiBr2-mag.train-HSwithM.memory.npz') as z:
    ids=read_npy(z,'__info__:all_structure_id.npy');index={str(s):i for i,s in enumerate(ids)}
    train=np.array([read_npy(z,f'{index[str(s)]}:magmom.npy').astype(np.float64) for s in split['train']]);x=read_npy(z,'0:x.npy')
    moments={s:read_npy(z,f'{index[s]}:magmom.npy').astype(np.float64) for s in ['181','265']}
tv=np.array([to_cartesian(m) for m in train]);tunit=tv/np.linalg.norm(tv,axis=2)[:,:,None]
rows=[];summary=[];anglepairs=[]
for sid,m in moments.items():
    v=to_cartesian(m);u=v/np.linalg.norm(v,axis=1)[:,None]
    dot=np.einsum('tai,ai->ta',tunit,u);angles=np.rad2deg(np.arctan2(np.linalg.norm(np.cross(tunit,u[None]),axis=2),dot))
    magnitude_out=0
    for a in range(len(x)):
        mag=train[:,a,1];q=np.quantile(mag,[0,.05,.25,.5,.75,.95,1]);value=float(m[a,1]);percentile=float((np.count_nonzero(mag<value)+.5*np.count_nonzero(mag==value))/len(mag)*100)
        if value<q[0] or value>q[-1]:magnitude_out+=1
        avalues=angles[:,a];near=int(np.argmin(avalues));far=int(np.argmax(avalues))
        row=dict(structure_id=sid,atom_0based=a,atomic_number=int(x[a]),magnetic_flag=int(m[a,0]),magnitude=value,training_percentile_rank=percentile,training_min=float(q[0]),training_p05=float(q[1]),training_p25=float(q[2]),training_median=float(q[3]),training_p75=float(q[4]),training_p95=float(q[5]),training_max=float(q[6]),angle_nearest_training_deg=float(avalues[near]),nearest_training_structure=str(split['train'][near]),angle_training_median_deg=float(np.median(avalues)),angle_training_p95_deg=float(np.quantile(avalues,.95)),maximum_angle_deg=float(avalues[far]),maximum_angle_training_structure=str(split['train'][far]))
        rows.append(row)
    nickel=(x==28);meanangles=angles[:,nickel].mean(axis=1);nearest=int(meanangles.argmin());maxangles=angles[:,nickel].max(axis=1);closest_max=int(maxangles.argmin())
    for ti,ts in enumerate(split['train']):
        anglepairs.append(dict(structure_id=sid,training_structure=str(ts),mean_Ni_angle_deg=float(meanangles[ti]),max_Ni_angle_deg=float(maxangles[ti]),Ni_magnitude_RMS_difference=float(np.sqrt(np.mean((train[ti,nickel,1]-m[nickel,1])**2)))))
    summary.append(dict(structure_id=sid,atoms_magnitude_outside_training_minmax=magnitude_out,Ni_mean_angle_nearest_training_structure=str(split['train'][nearest]),Ni_mean_angle_min=float(meanangles.min()),Ni_mean_angle_median=float(np.median(meanangles)),Ni_mean_angle_max=float(meanangles.max()),minimax_Ni_angle_training_structure=str(split['train'][closest_max]),minimax_Ni_angle_deg=float(maxangles.min()),maximum_angle_all_atoms_deg=float(angles.max())))
for name,data in [('magnetic-atom-comparison.csv',rows),('magnetic-config-vs-all-training.csv',anglepairs)]:
    with (OUT/name).open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
(OUT/'magnetic-summary.json').write_text(json.dumps(dict(training_count=300,summary=summary,definition='atom-index matched Cartesian angles; no global spin rotation alignment; percentile midrank; all original moment magnitudes retained'),ensure_ascii=False,indent=2)+'\n')
print(json.dumps(summary,ensure_ascii=False),flush=True)
