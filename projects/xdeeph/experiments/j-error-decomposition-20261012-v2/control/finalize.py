from tasklib import *
from metrics import analyze
import subprocess
if not (E/'numerical-validation-summary.json').exists() or not load(E/'numerical-validation-summary.json')['quadratic_verified']:
 subprocess.run([sys.executable,'-B',str(E/'control/validate_realspace.py')],check=True)
subprocess.run([sys.executable,'-B',str(E/'control/aggregate.py')],check=True)
new=list(csv.DictReader((E/'bin-J13-contributions.csv').open()));old={(r['model'],r['decomposition'],r['bin']):r for r in csv.DictReader((OLD/'bin-J13-contributions.csv').open())};comparisons=[]
for r in new:
 o=old[(r['model'],r['decomposition'],r['bin'])];comparisons.append(dict(model=r['model'],decomposition=r['decomposition'],bin=r['bin'],new_value=r['J13_first_order_contribution_original_energy_unit'],new_CI95_low=r['CI95_low'],new_CI95_high=r['CI95_high'],old_value=o['J13_first_order_contribution_original_energy_unit'],old_CI95_low=o['CI95_low'],old_CI95_high=o['CI95_high']))
csvout(E/'all-bin-old-new-comparison.csv',comparisons)
closure,windows,onsite,paired=analyze(load(E/'models.json'),E)
from metrics import trajectory_gaps
more=[] if os.environ.get('J_ERROR_MAIN_ONLY')=='1' else trajectory_gaps([m for m in load(E/'all-models.json') if m['id'] not in {v['id'] for v in load(E/'models.json')}])
onsite+=more;csvout(E/'onsite-gap-comparison.csv',onsite)
trajectory=[r for r in onsite if r['trajectory'] in ['NiBr2-G96-long-seed43','NiBr2-G96-long-seed44']];csvout(E/'trajectory-onsite-gap-comparison.csv',trajectory)
reproduction=[dict(model=r['model'],quantity=r['quantity'],old_report_value=float(r['old_trajectory_report_value']),old_same_inference_value=r['old_same_inference_value'],difference=r['old_same_inference_value']-float(r['old_trajectory_report_value'])) for r in trajectory if r['old_trajectory_report_value']!=''];csvout(E/'old-gap-reproduction.csv',reproduction)
if os.environ.get('J_ERROR_MAIN_ONLY')!='1':assert len(trajectory)==88
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
main=load(E/'models.json');wanted={m['id'] for m in main};csvout(E/'main-model-closure.csv',[r for r in closure if r['model'] in wanted]);csvout(E/'main-window-stability.csv',[r for r in windows if r['model'] in wanted])
fig,ax=plt.subplots(figsize=(11,5))
for m in main:
 rr=[r for r in windows if r['model']==m['id']];v=np.array([r['ratio'] for r in rr]);ax.errorbar(range(7),v,yerr=[np.maximum(v-np.array([r['CI95_low'] for r in rr]),0),np.maximum(np.array([r['CI95_high'] for r in rr])-v,0)],marker='o',capsize=2,label=m['id'].replace('NiBr2-',''))
ax.axhline(1,color='k',ls='--');ax.set_xticks(range(7),[f'{lo}-{hi}' for lo,hi in WINDOWS]);ax.set_ylabel('Exact J13(model) / J13(DFT), paired 95% CI');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(E/'window-stability.png',dpi=160);plt.close(fig)
fig,ax=plt.subplots(figsize=(11,5));top=['Br_onsite','Ni_onsite_semicore_touch','Ni_onsite_valence']
for i,m in enumerate(main):
 rr=[next(r for r in paired if r['model']==m['id'] and r['bin']==b) for b in top];ax.plot(np.arange(3)+(i-3)*.08,[r['new_value'] for r in rr],'o',label=m['id'].replace('NiBr2-',''));ax.plot(np.arange(3)+(i-3)*.08,[r['old_value'] for r in rr],'x',alpha=.6)
ax.axhline(0,color='k',lw=.5);ax.set_xticks(range(3),top);ax.set_ylabel('J13 contribution (o corrected; x old window)');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(E/'onsite-old-new.png',dpi=160);plt.close(fig)
write_report=module("j_error_v2_report",E/"control/report.py").write_report
write_report(closure,windows,onsite,paired)
finish_hashes();save(E/('main-completion.json' if os.environ.get('J_ERROR_MAIN_ONLY')=='1' else 'final-completion.json'),dict(done=True,models=7 if os.environ.get('J_ERROR_MAIN_ONLY')=='1' else 27,all_protected_files_unchanged=load(E/'preservation-check.json')['all_unchanged']))
