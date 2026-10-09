"""CPU-only fixed-filling correction using retained fp64 generalized spectra."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['JAX_PLATFORMS'] = 'cpu'
import csv, hashlib, io, json, zipfile
from pathlib import Path
import numpy as np

ROOT = Path('/share/lws/projects/xdeeph')
SOURCE = ROOT/'results/NiBr2/physical-scale-fp64-20261009'
OUT = SOURCE/'fixed-filling-288'

def digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()

def write_csv(path, rows):
    with path.open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

def main():
    OUT.mkdir()
    protected = {str(p):digest(p) for stage in ('short','long') for p in [SOURCE/f'G96-{stage}/eigenvalues.npz', SOURCE/f'G96-{stage}/physical-summary.json']}
    for p in [SOURCE/'results.md', ROOT/'HANDOFF.md']:
        protected[str(p)] = digest(p)
    graph = Path(json.loads((SOURCE/'G96-short/manifest.json').read_text())['source']['graph'])
    with zipfile.ZipFile(graph) as archive:
        elements = np.load(io.BytesIO(archive.read('0:x.npy')))
    atomic_numbers, counts = np.unique(elements, return_counts=True)
    composition = {str(int(z)):int(n) for z,n in zip(atomic_numbers,counts)}
    assert composition == {'28':9, '35':18}
    results = []
    energies = {}
    for stage in ('short','long'):
        dest = OUT/f'G96-{stage}'; dest.mkdir()
        with np.load(SOURCE/f'G96-{stage}/eigenvalues.npz') as archive:
            eigen = archive['eigenvalues']; points = archive['k_fractional']; theta = archive['theta_deg']
        assert eigen.shape == (73,16,936)
        assert np.all(np.isfinite(eigen)) and np.all(np.diff(eigen,axis=-1)>=0)
        assert np.array_equal(theta,np.arange(73)*5)
        previous = json.loads((SOURCE/f'G96-{stage}/physical-summary.json').read_text())
        assert previous['runtime']['jax_enable_x64']
        for label,bands,kpoints in [('Gamma',eigen[:,:1],points[:1]), ('grid4x4',eigen,points)]:
            # Occupy precisely 288 spinor bands; no extra spin degeneracy factor.
            n = 288
            energy = bands[:,:,:n].sum(axis=2).mean(axis=1)
            lower = bands[:,:,n-1].max(axis=1)
            upper = bands[:,:,n].min(axis=1)
            gap = upper-lower
            assert np.all(gap>0)
            inferred = np.argmax(bands[:,:,1:].min(axis=1)-bands[:,:,:-1].max(axis=1),axis=1)+1
            assert np.all(inferred==72)
            rows = [{'theta_deg':int(t),'fixed_filling':n,'E_native':float(e),'E_centered_native':float(e-energy[:72].mean()),'lower_gap_edge_native':float(l),'upper_gap_edge_native':float(u),'gap_native':float(g),'largest_gap_inferred_filling':int(inf)} for t,e,l,u,g,inf in zip(theta,energy,lower,upper,gap,inferred)]
            write_csv(dest/f'{label}-energy.csv', rows)
            near = [{'theta_deg':int(theta[ti]),'k_index':ki,'kx':float(kv[0]),'ky':float(kv[1]),'band_1based':bi+1,'eigenvalue_native':float(bands[ti,ki,bi])} for ti in range(73) for ki,kv in enumerate(kpoints) for bi in range(n-3,n+3)]
            write_csv(dest/f'{label}-near-gap-bands.csv', near)
            centered = energy[:72]-energy[:72].mean()
            coeff = np.fft.fft(centered)/72
            k = np.rint(np.fft.fftfreq(72)*72).astype(int)
            low = float(np.sqrt(np.sum(abs(coeff[(abs(k)>0)&(abs(k)<=2)])**2)))
            high = float(np.sqrt(np.sum(abs(coeff[abs(k)>=10])**2)))
            # Independent trigonometric DFT, Parseval, and the cumulative-sum energy.
            independent = np.array([np.mean(centered*np.exp(-1j*order*np.arange(72)*2*np.pi/72)) for order in k])
            assert np.allclose(coeff,independent,rtol=1e-8,atol=1e-12)
            assert np.isclose(np.sum(abs(coeff)**2),np.mean(centered**2),rtol=1e-10)
            assert np.allclose(energy,np.cumsum(bands,axis=2)[:,:,n-1].mean(axis=1),rtol=0,atol=1e-9)
            write_csv(dest/f'{label}-fourier.csv',[{'k':int(order),'real':float(c.real),'imag':float(c.imag),'abs_coefficient_native':float(abs(c))} for order,c in zip(k,coeff)])
            old = next(r for r in previous['summaries'] if r['sampling']==label)
            results.append({'stage':stage,'sampling':label,'fixed_filling':n,'E_mean_native':float(energy[:72].mean()),'k1_amplitude_native':float(2*abs(coeff[1])),'k2_amplitude_native':float(2*abs(coeff[2])),'low_k1to2_rms_native':low,'high_absk_ge10_rms_native':high,'high_over_low':high/low,'peak_to_peak_native':float(np.ptp(energy[:72])),'gap_range_native':[float(gap.min()),float(gap.max())],'closure_E_native':float(energy[-1]-energy[0]),'old_n72_high_rms_native':old['high_absk_ge10_rms_native'],'old_n72_high_over_low':old['high_over_low'],'max_backward_error':previous['max_backward_error'],'max_S_orthogonality_abs':previous['max_S_orthogonality_abs']})
            energies[stage,label] = (centered,coeff)
    comparison = []
    for label in ('Gamma','grid4x4'):
        short,long = [next(r for r in results if r['stage']==s and r['sampling']==label) for s in ('short','long')]
        comparison.append({'sampling':label,'long_over_short_high_rms':long['high_absk_ge10_rms_native']/short['high_absk_ge10_rms_native'],'long_over_short_low_rms':long['low_k1to2_rms_native']/short['low_k1to2_rms_native']})
    assert all(digest(p)==h for p,h in protected.items())
    summary = {'filling_rule':'Fixed n=288 requested by user, occupying 288 spinor eigenvalues without extra factor 2. Largest-gap n=72 is a separate internal-gap diagnostic.', 'composition':composition,'electron_count_note':'n=288 is consistent with 9*18+18*7 if Ni/Br pseudopotentials have 18/7 valence electrons; pseudopotential files are not established here, so this is a fixed-filling check, not independent confirmation of DFT electron count.', 'energy_unit':'Original native Hamiltonian units; no conversion or Fermi shift.', 'data_note':'Reuses saved N3 fp64 batch_size=1 spectra (73 angles, 16 k points, 936 spinor bands); input magmom remained float32 in those predictions.', 'fourier_note':'72 distinct angles; closure excluded. Amplitudes=2|c_k| for positive k. Low RMS uses 0<|k|<=2; high RMS uses |k|>=10, including Nyquist once. DC is reported separately.', 'results':results,'comparison':comparison,'verification':{'cpu_only':True,'independent_DFT':True,'parseval':True,'cumulative_energy':True,'positive_gap_at_288_all_angles':True,'retained_sources_unchanged':True},'protected_sources_sha256':protected}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    lines = ['# NiBr2 G96 fixed-filling 288 correction','','Structure 256, first great circle. Fixed filling 288 occupies the lowest 288 spinor bands without an extra spin factor. The previously reported largest gap at n=72 is an internal gap and does not define the occupied-band count for this check. The composition is 9 Ni + 18 Br; 288 is consistent with 18/7 valence pseudopotentials, but those pseudopotential files have not been established here.','',summary['data_note'],summary['energy_unit'], 'This occupied-band sum is a band-energy diagnostic, not a DFT total energy.','','| Sampling | Stage | Mean E | k=1 amplitude | k=2 amplitude | High RMS | High/low (%) | Gap at 288 |','|---|---|---:|---:|---:|---:|---:|---|']
    for r in results:
        lo,hi = r['gap_range_native']
        lines.append(f"| {r['sampling']} | {r['stage']} | {r['E_mean_native']:.12g} | {r['k1_amplitude_native']:.9g} | {r['k2_amplitude_native']:.9g} | {r['high_absk_ge10_rms_native']:.9g} | {r['high_over_low']*100:.9g} | {lo:.9g}–{hi:.9g} |")
    lines += ['',summary['fourier_note'],'']
    for r in comparison:
        lines.append(f"{r['sampling']}: long/short high RMS = {r['long_over_short_high_rms']:.9g}; low RMS = {r['long_over_short_low_rms']:.9g}.")
    lines += ['','All 73 angles have a positive gap at filling 288 for both samplings and stages. The n=72 figures are preserved and must not be substituted for fixed-filling 288 anisotropy. Per-angle energies, band edges, six bands around 288, and full Fourier coefficients are saved alongside this report. Source hashes, independent DFT, Parseval and cumulative-energy checks passed.']
    (OUT/'results.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(2,2,figsize=(10,6),constrained_layout=True)
    for row,label in enumerate(('Gamma','grid4x4')):
        for stage in ('short','long'):
            centered,coeff = energies[stage,label]
            axes[row,0].plot(theta[:72],centered,label=stage)
            axes[row,1].semilogy(np.arange(1,37),2*abs(coeff[1:37]),label=stage)
        axes[row,0].set(xlabel='Angle (degrees)',ylabel='E − mean(E), native units',title=label+', filling 288')
        axes[row,1].set(xlabel='Fourier order',ylabel='2|c_k|, native units')
        axes[row,0].legend(); axes[row,1].legend()
    fig.savefig(OUT/'energy-fourier.png',dpi=180)
    print(json.dumps({'results':results,'comparison':comparison},indent=2))

if __name__ == '__main__':
    main()
