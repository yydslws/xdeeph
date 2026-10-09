"""Read-only source comparisons and isolated final reports."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import numpy as np
from evaluation import a3_fp64 as a
from tools.fp64_x64in_followup import CONTROL,PROTOCOL

def precision_report():
    candidates=a.rows(a.ROOT/'results/summaries/basis-size-comparison/CrI3.csv')
    rows=[];directions=[]
    for row in candidates:
        run=row['run_id'];old=a.ROOT/'results/CrI3/se-taylor-v1-fp64'/run;out=a.ROOT/'results/CrI3'/PROTOCOL/run
        m=a.read(out/'manifest.json');summary=a.read(out/'summary.json')
        runtime=a.read(out/'job/runtime.json')
        assert runtime['jax_enable_x64'] and runtime['environment']['JAX_ENABLE_X64']=='1'
        config=a.tomllib.loads((out/'job/config.toml').read_text())
        assert config['system']['float_type']=='fp64' and config['data']['dataloader']['batch_size']==1
        assert a.file_sha256(m['combined_graph'])==m['combined_graph_sha256']
        assert a.file_sha256(score_path:=a.ROOT/'code/evaluation/smoothness/score.py')==m['scoring_code_sha256']
        raw=a.output_index(out/'job',[r['state_id'] for r in m['combined_records']])
        provenance=[]
        for sid,path in raw.items():
            with a.h5py.File(path) as h:assert str(h['entries'].dtype)=='complex128'
            provenance.append({'state_id':sid,'path':str(path),'sha256':a.file_sha256(path),'dtype':'complex128'})
        assert len(provenance)==84
        a.write_csv(out/'prediction-provenance.csv',provenance)
        olddetails=a.rows(old/'metrics-detail.csv');newdetails=a.rows(out/'metrics-detail.csv')
        oldmap={(r['structure_id'],r['direction'],r['partition']):r for r in olddetails}
        newmap={(r['structure_id'],r['direction'],r['partition']):r for r in newdetails}
        oldfull=[float(r['se']) for r in olddetails if r['direction'].startswith('tangent') and r['partition']=='full_canonical'];assert len(oldfull)==8
        oldsite=[float(r['se']) for r in olddetails if r['direction'].startswith('tangent') and r['partition']=='onsite']
        for key,new in newmap.items():
            if not key[1].startswith('tangent'):continue
            oldr=oldmap[key];directions.append({'run':run,'structure_id':key[0],'direction':key[1],'partition':key[2],'DTR_fp64':float(oldr['se']),'DTR_fp64_x64in':float(new['se']),'R_fp64':float(oldr['residual_norm']),'R_fp64_x64in':float(new['residual_norm']),'S_fp64':float(oldr['response_norm']),'S_fp64_x64in':float(new['response_norm'])})
        rows.append({'model':('G' if row['basis_type']=='gaussian' else 'B')+row['absolute_basis_num'],'stage':row['stage'],'run':run,'DTR_fp64':float(np.mean(oldfull)),'DTR_fp64_x64in':summary['full_canonical'],'onsite_fp64':float(np.mean(oldsite)),'onsite_fp64_x64in':summary['onsite'],'ratio_x64in_over_fp64':summary['full_canonical']/float(np.mean(oldfull)),'validation_mae':float(row['validation_mae'])})
    dest=a.ROOT/'results/summaries'/PROTOCOL;dest.mkdir(parents=True,exist_ok=True)
    a.write_csv(dest/'models.csv',rows);a.write_csv(dest/'directions.csv',directions)
    lines=['# CrI3 float64 magnetic inputs','', 'CPU pilot: 21 states of validation structure 84_4 using G96 short, fp64, batch_size=1 and JAX_ENABLE_X64=1. DeepH accepted the cache and produced complex128 HDF5. The installed DeepH Python source is PyArmor-protected; acceptance is established by the executed CPU test and full inference, not guessed from source.','', 'Protocol se-taylor-v1-fp64-x64in runs alongside se-taylor-v1-fp64. Same four structures, two tangent definitions, signed chord lengths, six samples/direction and scoring code. Spherical input storage and trigonometry are float64 from the unperturbed input onward; unperturbed recorded values are promoted exactly. Other atoms remain exactly at their original recorded moments. The tangent construction is unchanged, with its float32 roundoff removed. All twelve full runs use N3 GPU fp64, batch_size=1 and JAX_ENABLE_X64=1.','', '| Model | Stage | se-taylor-v1-fp64 full DTR | se-taylor-v1-fp64-x64in full DTR | Old onsite | New onsite |','|---|---|---:|---:|---:|---:|']
    for r in rows:lines.append(f"| {r['model']} | {r['stage']} | {r['DTR_fp64']:.9g} | {r['DTR_fp64_x64in']:.9g} | {r['onsite_fp64']:.9g} | {r['onsite_fp64_x64in']:.9g} |")
    diagnostics=[]
    for sid in {r['structure_id'] for r in directions}:
        for direction in ['tangent_1','tangent_2']:
            selected=[r for r in directions if r['structure_id']==sid and r['direction']==direction and r['partition']=='onsite']
            old=np.array([r['DTR_fp64'] for r in selected]);new=np.array([r['DTR_fp64_x64in'] for r in selected])
            diagnostics.append({'structure_id':sid,'direction':direction,'old_min':float(old.min()),'old_max':float(old.max()),'new_min':float(new.min()),'new_max':float(new.max()),'new_std':float(new.std()),'new_unique_rounded9':len(set(f'{x:.9e}' for x in new))})
    a.save_json(dest/'onsite-constancy.json',diagnostics)
    lines+=['','New onsite values are compared across all 12 models in onsite-constancy.json. They are near the fp64 numerical limit and should not be interpreted as physical onsite roughness. The disappearance of the old input-quantization floor does not by itself establish a mechanism for residual hopping roughness.','', 'Existing Hamiltonian validation MAE is retained; no model filtering or training was performed. The eight direction residuals remain an arithmetic mean.']
    (dest/'results.md').write_text('\n'.join(lines)+'\n')
    a.save_json(dest/'status.json',{'status':'complete','models':12,'protocol':PROTOCOL})
    print(json.dumps(rows),flush=True)

def physical_report():
    out=a.ROOT/'results/NiBr2/physical-scale-fp64-20261009'
    short=a.read(out/'G96-short/physical-summary.json');long=a.read(out/'G96-long/physical-summary.json')
    for stage in ['short','long']:
        with np.load(out/f'G96-{stage}'/'eigenvalues.npz') as archive:
            bands=archive['eigenvalues'];points=archive['k_fractional']
            direct=[]
            for ti,values in enumerate(bands):
                for ki,(kv,ev) in enumerate(zip(points,values)):
                    n=int(np.argmax(np.diff(ev)))+1
                    direct.append({'theta_deg':ti*5,'k_index':ki,'kx':float(kv[0]),'ky':float(kv[1]),'inferred_filling':n,'maximum_direct_gap_native':float(ev[n]-ev[n-1]),'E_below_direct_gap_native':float(ev[:n].sum()),'lower_edge_native':float(ev[n-1]),'upper_edge_native':float(ev[n])})
            a.write_csv(out/f'G96-{stage}'/'k-resolved-gaps.csv',direct)
    rows=[]
    for s,l in zip(short['summaries'],long['summaries']):
        assert s['sampling']==l['sampling']
        rows.append({'sampling':s['sampling'],'short':s,'long':l,'high_RMS_long_over_short':l['high_absk_ge10_rms_native']/s['high_absk_ge10_rms_native'],'low_RMS_long_over_short':l['low_k1to2_rms_native']/s['low_k1to2_rms_native']})
    a.save_json(out/'comparison.json',rows)
    lines=['# NiBr2 G96 physical scale: structure 256 first great circle','', 'One N3 fp64, batch_size=1 pass for short; long reuses the existing N3 fp64 pass. Exact same serialized 73-state circle input (retained float32 magmom), 72 distinct 5-degree angles and one closure. All band reconstruction and generalized diagonalization use CPU functions from code/evaluation/physical_consistency.py. Spatial overlap is lifted to both spins. No Fermi-level shift or unit conversion.','', 'At each theta the inferred filling is the index n of the largest gap. Gamma uses adjacent eigenvalues; the 4x4 fractional mesh uses the indirect gap min_k epsilon_(n+1) - max_k epsilon_n, with k=(i/4,j/4,0). E(theta) is the sum of the lowest n eigenvalues at Gamma or the equally weighted k average of that sum on the mesh. This is a band-energy diagnostic; no electron count or physical total-energy claim is assumed.','', '| Sampling | Stage | Inferred filling(s) | Mean E (native) | k=1 amplitude | k=2 amplitude | High abs(k)>=10 RMS | High/low RMS |','|---|---|---|---:|---:|---:|---:|---:|']
    for row in rows:
        for stage in ['short','long']:
            r=row[stage];lines.append(f"| {row['sampling']} | {stage} | {r['inferred_fillings']} | {r['E_mean_native']:.12g} | {r['k1_amplitude_native']:.9g} | {r['k2_amplitude_native']:.9g} | {r['high_absk_ge10_rms_native']:.9g} | {r['high_over_low']:.9g} |")
    lines+=['','Fourier amplitudes for k=1,2 are 2|c_k| (the -k partner has the same amplitude); k=0 is the signed mean energy. Low RMS=sqrt(sum_0<|k|<=2 |c_k|^2); high RMS=sqrt(sum_|k|>=10 |c_k|^2), including the single Nyquist mode. Closure is excluded from the FFT. All units are the original Hamiltonian energy units, whose conversion is unknown.','']
    for r in rows:lines.append(f"{r['sampling']}: long/short high RMS = {r['high_RMS_long_over_short']:.9g}; low RMS = {r['low_RMS_long_over_short']:.9g}.")
    for name,m in [('short',short),('long',long)]:lines.append(f"{name}: minimum S eigenvalue {m['minimum_S_eigenvalue']:.9g}, maximum normwise eigen residual {m['max_backward_error']:.3e}, maximum S orthogonality error {m['max_S_orthogonality_abs']:.3e}.")
    lines+=['','Per-angle inferred filling, gap edges and E: G96-{stage}/{sampling}-energy.csv. Maximum direct gap, inferred filling and sum below that gap for every individual k and theta: G96-{stage}/k-resolved-gaps.csv. Six bands around each inferred gap at every theta and k: G96-{stage}/{sampling}-near-gap-bands.csv. All 936 eigenvalues at all 16 k points and 73 angles: G96-{stage}/eigenvalues.npz. Full signed Fourier coefficients are also retained.']
    (out/'results.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    for j,sampling in enumerate(['Gamma','grid4x4']):
        for stage in ['short','long']:
            table=a.rows(out/f'G96-{stage}'/f'{sampling}-energy.csv');theta=np.array([float(r['theta_deg']) for r in table[:72]]);energy=np.array([float(r['E_native']) for r in table[:72]])
            axes[0,j].plot(theta,energy-energy.mean(),label=stage)
            coeff=np.fft.rfft(energy-energy.mean())/72
            axes[1,j].semilogy(np.arange(1,37),2*abs(coeff[1:]),label=stage)
        axes[0,j].set_title(sampling);axes[0,j].set_xlabel('theta (degree)');axes[0,j].set_ylabel('E - mean(E), native units');axes[0,j].legend()
        axes[1,j].set_xlabel('Fourier order');axes[1,j].set_ylabel('2|c_k|, native units');axes[1,j].axvline(10,color='gray',ls=':');axes[1,j].legend()
    fig.tight_layout();fig.savefig(out/'energy-fourier.png',dpi=180);fig.savefig(out/'energy-fourier.svg');plt.close(fig)
    print(json.dumps(rows),flush=True)

if __name__=='__main__':
    if sys.argv[1]=='precision':precision_report()
    elif sys.argv[1]=='physical':physical_report()
