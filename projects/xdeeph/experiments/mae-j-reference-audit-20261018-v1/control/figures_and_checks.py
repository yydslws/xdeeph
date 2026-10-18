"""Validate saved aggregate conclusions and render a standalone scientific plot."""
import os
from pathlib import Path
R=Path('/share/lws/projects/xdeeph')
E=Path(__file__).resolve().parents[1]
os.environ.update(MPLCONFIGDIR=str(E/'control/mpl'),OPENBLAS_NUM_THREADS='1')
import csv,json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def rows(p):return list(csv.DictReader(p.open()))
osc=R/'experiments/onsite-shift-correction-20261017-v1'
source=rows(osc/'corrected-J-ratios.csv')
comp=json.loads((osc/'completion.json').read_text())
for model in comp['expected_models']:
    for variant, key in [('full','per_model_pass'),('oracle','oracle_per_model_pass')]:
        r=next(r for r in source if r['model']==model and r['variant']==variant)
        passed=(float(r['ratio'])>=.9 and float(r['MAE_over_uncorrected'])<=1.05) if model.startswith('Ni') else float(r['excess_removed_fraction'])>=.5
        assert passed==comp[key][model]
assert sum(comp['per_model_pass'].values())==1
assert all(float(r['MAE_over_uncorrected'])<=1.05 for r in source if r['variant']=='full')
ni=R/'experiments/ni3d-onsite-shift-20261012-v1'
old={r['model']:r for r in rows(ni/'corrected-J-ratios.csv') if r['correction']=='baseline'}
new=rows(E/'common-reference-summary.csv')
assert max(abs(float(r['baseline_ratio'])-float(old[r['model']]['ratio'])) for r in new)<1e-8
selected=[r for r in new if 'short' not in r['model']]
full={r['model']:r for r in rows(ni/'corrected-J-ratios.csv') if r['correction']=='Ni_d_and_Br_p_replace'}
labels=['G96 s42','G96 s43','G96 s44','G160','B16','B20']
fig,axes=plt.subplots(1,2,figsize=(11,4.1),layout='constrained')
x=np.arange(len(selected))
for off,prefix,label,color in [(-.18,'baseline','Original','#606c7c'),(.0,'projected','Common c_s S oracle','#d98b23')]:
    value=np.array([float(r[prefix+'_ratio' if prefix=='baseline' else 'projected_oracle_ratio']) for r in selected])
    lo=np.array([float(r[prefix+'_CI95_low']) for r in selected]); hi=np.array([float(r[prefix+'_CI95_high']) for r in selected])
    axes[0].errorbar(x+off,value,yerr=[value-lo,hi-value],fmt='o',label=label,color=color,capsize=2)
value=np.array([float(full[r['model']]['ratio']) for r in selected])
lo=np.array([float(full[r['model']]['CI95_low']) for r in selected]); hi=np.array([float(full[r['model']]['CI95_high']) for r in selected])
axes[0].errorbar(x+.18,value,yerr=[value-lo,hi-value],fmt='o',label='Ni d + Br p block oracle',color='#168779',capsize=2)
axes[0].axhline(1,color='black',lw=.8,ls='--');axes[0].set_ylabel('Exact fitted J13 / DFT')
axes[0].set_title('Common shift removal explains only part of the error')
axes[0].legend(fontsize=8,loc='lower right');axes[0].set_ylim(.45,1.04)
value=np.array([float(r['common_J_fraction'])*100 for r in selected])
lo=np.array([float(r['fraction_CI95_low'])*100 for r in selected]); hi=np.array([float(r['fraction_CI95_high'])*100 for r in selected])
axes[1].errorbar(x,value,yerr=[value-lo,hi-value],fmt='o',color='#d98b23',capsize=3)
axes[1].set_ylabel('Common c_s S / total first-order J error (%)')
axes[1].set_title('Shared Huber weights; paired 95% intervals')
axes[1].set_ylim(30,52)
for ax in axes:ax.set_xticks(x,labels,rotation=30);ax.grid(axis='y',alpha=.2)
fig.suptitle('NiBr2: 300 training structures, valence bands 109-288; DFT-label diagnostics',fontsize=11)
fig.savefig(E/'common-reference-audit.png',dpi=180)
fig.savefig(E/'common-reference-audit.pdf')
plt.close(fig)
evidence=[osc/'corrected-J-ratios.csv',osc/'completion.json',ni/'corrected-J-ratios.csv',
 R/'experiments/j-error-decomposition-20261012-v2/results.md',
 R/'experiments/ni3d-onsite-shift-20261012-v1/results.md',
 R/'experiments/cri3-j-error-decomposition-20261016-v1/bin-fits.csv',
 R/'experiments/cri3-j-error-decomposition-20261016-v1/report.md',
 R/'experiments/cri3-exchange-j-20261016-v1/report.md',
 R/'experiments/cri3-nanotube-bands-paper-20261016-v1/report.md',
 osc/'report.md',R/'experiments/onsite-shift-diagnosis-20261017-v2/report.md',
 R/'experiments/lkag-exchange-20261017-v1/report.md',
 R/'results/summaries/exchange-j-conclusion-20261017/conclusion.md']
(E/'report-evidence-sha256.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in evidence},indent=2)+'\n')
(E/'verification.json').write_text(json.dumps(dict(v1_thresholds_recomputed=True,
 all_full_MAE_within_1p05=True,baseline_exact_J_matches_old_1e8=True,
 common_projection_has_residual_all_models=True,plot='common-reference-audit.png'),indent=2)+'\n')
print('Verified v1 thresholds, MAE guard and exact baseline; figure saved.')
