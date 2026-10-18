"""Final scientific and preservation checks for this bounded extension."""
from pathlib import Path
import csv,hashlib,json
from datetime import datetime,timezone,timedelta
import numpy as np
E=Path(__file__).resolve().parents[1];S=E/'supplementary';O=S/'exclusion'
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
start=load(S/'sha256-extension-start.json')['files'];report=E/'report.md';marker=b'\n\n## \xe8\xbf\xbd\xe5\x8a\xa0\xef\xbc\x9a\xe5\xa4\xa7\xe5\xb0\x8f\xe6\x89\xab\xe6\x8f\x8f\xe4\xb8\x8e\xe5\x89\x94\xe9\x99\xa4\xe8\xb6\x8a\xe7\x95\x8c\xe6\x9e\x84\xe5\x9e\x8b\xe6\x95\x8f\xe6\x84\x9f\xe6\x80\xa7\n\n'
b=report.read_bytes();assert b.count(marker)==1;prefix=b.split(marker)[0];assert hashlib.sha256(prefix).hexdigest()==start[str(report)]
assert sha(E/'control/audit.py')==start[str(E/'control/audit.py')]
handoff=E.parents[1]/'HANDOFF.md';assert sha(handoff)==start[str(handoff)]
cp=load(E/'completion.json');assert cp['supplementary']['done'] and cp['supplementary']['scans_completed']==6
base=dict(cp);del base['supplementary'];assert hashlib.sha256((json.dumps(base,ensure_ascii=False,indent=2)+'\n').encode()).hexdigest()==start[str(E/'completion.json')]
checks=[]
for root in sorted((S/'scans').glob('*/*')):
 if not root.is_dir():continue
 d=load(root/'statistics.json');c=load(root/'completion.json');rd=load(root/'input-readback.json');receipt=load(root/'run/receipt.json');prot=load(root/'protection/sha256-after.json')
 assert c['done'] and len(d['rows'])==22 and len(rd['rows'])==22
 assert prot['all_unchanged'] and receipt['scratch_deleted'] and receipt['status']=='done'
 assert d['cpu'] and d['float_type']=='fp64' and d['batch_size']==1 and abs(d['original_control_difference_eV'])<1e-8
 assert all(r['only_target_magnitude_changed'] for r in rd['rows'])
 mag=np.array([r['magnitude_muB'] for r in d['rows'][1:]]);assert np.allclose(np.diff(mag),.0002,atol=1e-15,rtol=0) and abs(mag[10]-d['training_lower_muB'])<1e-15
 assert abs(d['rows'][11]['energy_minus_original_eV']-d['clipped_energy_change_eV'])<1e-10
 assert all(np.isfinite(r['gap_eV']) and np.isfinite(r['band_energy_eV']) for r in d['rows'])
 if d['atomic_number']==35:assert d['magnetic_flag']==0 and d['max_adjacent_energy_change_eV']==0 and d['max_adjacent_scalar_change_eV']==0 and d['clipped_energy_change_eV']==0
 checks.append(dict(structure=d['structure'],model=d['model'],clip_delta_eV=d['clipped_energy_change_eV'],max_step_eV=d['max_adjacent_energy_change_eV'],raw_scratch_deleted=True,input_checks_pass=True,original_control_error_eV=d['original_control_difference_eV']))
assert len(checks)==6
end=load(O/'sha256-end.json');assert end['all_unchanged'];assert sha(E/'control/exclusion_metrics.py')==end['files'][str(E/'control/exclusion_metrics.py')]
metrics=load(O/'metrics.json');assert len(metrics)==cp['supplementary']['metrics']
for r in metrics:
 assert np.isclose(r['change'],r['after_exclusion']-r['original'],atol=1e-12)
 if r['original_CI95_width'] is not None and r['original_CI95_width']>0:assert r['exceeds_10percent_original_CI_width']==(abs(r['change'])>.1*r['original_CI95_width'])
 if r['experiment']=='mae-j-reference-audit' or r['model'].startswith('CrI3'):assert abs(r['change'])<1e-8
assert all(d['retained_pairs']==493 and len(d['removed_pairs'])==7 for d in load(O/'removed-pairs.json').values())
assert load(O/'live-source-snapshot-check.json')['used_NiBr2_diagnostics_identical']
passrows=load(O/'onsite-pass-checks.json');assert sum(r['after_pass'] for r in passrows if r['variant']=='full')==1
usage=sum(p.stat().st_size for p in E.rglob('*') if p.is_file());assert usage<2*2**30
paths=[report,E/'completion.json',E/'control/predeclared.md',E/'control/scan_moments.py',E/'control/exclusion_metrics.py',E/'control/publish_extension.py',E/'control/verify_extension.py',O/'metrics.csv',O/'metrics.json',O/'main-tables.md',S/'moment-scans.png',S/'moment-band-energy.png',handoff]
for root in sorted((S/'scans').glob('*/*')):paths.extend([root/'statistics.json',root/'input-readback.json',root/'run/receipt.json',root/'protection/sha256-after.json'])
result=dict(time=datetime.now(timezone(timedelta(hours=8))).isoformat(),done=True,original_audit_report_prefix_byte_identical=True,original_audit_completion_fields_unchanged=True,HANDOFF_unchanged=True,read_only_reaggregation_inputs_hashes_unchanged=True,metrics=len(metrics),scan_checks=checks,onsite_full_pass_count=1,share_added_upper_bound_bytes=usage,share_limit_bytes=2*2**30,files={str(p):sha(p) for p in paths})
(S/'sha256-extension-end.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ['files','scan_checks']},ensure_ascii=False,indent=2))
