"""New CPU seed curves; import old analysis functions without invoking old writers."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''; os.environ['JAX_PLATFORMS']='cpu'
os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['OMP_NUM_THREADS']='1'
import sys, json, csv, importlib.util
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
ROOT=Path('/share/lws/projects/xdeeph')
spec=importlib.util.spec_from_file_location('oldenergy',ROOT/'control/energy-validation-20261009-v1/analyze_energy.py')
ae=importlib.util.module_from_spec(spec); sys.modules['oldenergy']=ae; spec.loader.exec_module(ae)
OUT=ROOT/'results/NiBr2/heisenberg-reference-20261009-v1'
def write(path,rows):
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main(seed):
    dest=OUT/'seeds'/f'G96-short-seed{seed}'; job=dest/'job'
    plan=json.loads((ROOT/'control/energy-validation-20261009-v1/energy-plan.json').read_text())
    runtime=json.loads((job/'runtime.json').read_text())
    assert runtime['jax_enable_x64'] and all('cpu' in d.lower() for d in runtime['devices'])
    index=ae.a.output_index(job,[r['state_id'] for r in plan['records']])
    tasks=[(i,r['state_id'],index[r['state_id']]) for i,r in enumerate(plan['records'])]
    eigen=np.empty((73,16,936));quality=[];provenance=[]
    with ProcessPoolExecutor(max_workers=4,initializer=ae.initialize_circle,initargs=(plan['circle_graph'],)) as pool:
        for i,e,q,p in pool.map(ae.circle_one,tasks):
            eigen[i]=e; quality.append(q); provenance.append(p)
            if i%12==0:print('seed',seed,'spectrum',i,flush=True)
    np.savez_compressed(dest/'eigenvalues.npz',eigenvalues=eigen,k_fractional=ae.POINTS,theta_deg=np.arange(73)*5)
    results=[]
    for sampling,bands in [('Gamma',eigen[:,:1]),('grid4x4',eigen)]:
        energies=bands[:,:,:288].sum(axis=2).mean(axis=1)
        gap=bands[:,:,288].min(axis=1)-bands[:,:,287].max(axis=1)
        centered=energies-energies[:72].mean(); coeff=np.fft.fft(centered[:72])/72
        k=np.rint(np.fft.fftfreq(72)*72).astype(int)
        assert abs(energies[-1]-energies[0])<1e-9
        write(dest/(sampling+'-energy.csv'),[dict(theta_deg=i*5,filling=288,E=float(e),E_centered=float(centered[i]),gap=float(gap[i]),gap_positive=bool(gap[i]>0)) for i,e in enumerate(energies)])
        results.append(dict(label=f'G96-short-seed{seed}',sampling=sampling,k1_amplitude=float(2*abs(coeff[1])),k2_amplitude=float(2*abs(coeff[2])),higher_absk_ge3_rms=float(np.sqrt(np.sum(abs(coeff[abs(k)>=3])**2))),gap_min=float(gap.min()),gap_max=float(gap.max()),all_angles_gap_positive=bool(np.all(gap>0)),closure_E=float(energies[-1]-energies[0])))
    write(dest/'prediction-provenance.csv',provenance)
    with (dest/'summary.json').open('x') as f:json.dump(dict(results=results,quality=quality,runtime=runtime,energy_unit='原始单位（推断为 eV）'),f,indent=2,ensure_ascii=False)
    print(json.dumps(results),flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
