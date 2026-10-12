from pathlib import Path
import json, difflib
R=Path('/share/lws/projects/xdeeph');old=R/'experiments/j-error-decomposition-20261011-v1';E=R/'experiments/j-error-decomposition-20261012-v2';C=E/'control'
for name in ['tasklib.py','worker.py','aggregate.py']:
 text=(old/'control'/name).read_text().replace('j-error-decomposition-20261011-v1','j-error-decomposition-20261012-v2')
 if name=='tasklib.py':
  text=text.replace("os.environ['MPLCONFIGDIR']", "OLD=R/'experiments/j-error-decomposition-20261011-v1'\nWINDOWS=[(99,288),(104,288),(109,288),(114,288),(119,288),(109,278),(109,283)]\nos.environ['MPLCONFIGDIR']")
 if name=='worker.py':
  text=text.replace("slim.BASE=E", "slim.BASE=E;slim.CACHE=E/'control/unused-readonly-cache';slim.POLICY.update(mode='stats-only',models=[],structures=[])")
  text=text.replace("m=load(E/'models.json')[index]", "m=load(E/'all-models.json')[index]")
  text=text.replace("M/'sensitivities'/f'{sid}.npy'", "E/'sensitivities'/f'{sid}.npy'")
  text=text.replace(";total=[];quality=[]", ";total=[];quality=[];window_energies=[];old_parts=[]\n  geometry=s.energy.geometry(g['inp']['source'],g['ix'][ids[0]])")
  text=text.replace("tot=float(prod.sum());total.append(tot)","tot=float(prod.sum());total.append(tot)\n   old_sens=np.load(M/'sensitivities'/f'{sid}.npy');old_parts.append(np.bincount(indices['position'],weights=(old_sens*delta).real,minlength=len(defs['labels']['position'])))\n   hb=s.pc.read_hdf5_blocks(pred[sid],g['keys'],g['counts']);ev,q=s.energy.eigens(hb,geometry,verify=ti==0);window_energies.append([float(ev[:,lo-1:hi].sum(1).mean()) for lo,hi in WINDOWS])")
  text=text.replace("closure_abs=np.array(quality)", "closure_abs=np.array(quality),window_energies=np.array(window_energies),old_position_contribution=np.array(old_parts)")
  text=text.replace("sensitivity_bands='occupied1:288'", "sensitivity_bands='valence109:288'")
 if name=='aggregate.py':
  text=text.replace("occupied1-288; approximate for valence109-288", "valence109-288").replace('Approximate occupied-sensitivity','Corrected valence-sensitivity')
  text=text.replace('finish_hashes();save(', 'save(')
 (C/name).write_text(text)
for n in ['models.json','layer-definitions.json','layer-index.npz','bootstrap-structure-indices.npy']:
 (E/n).write_bytes((old/n).read_bytes())
ms=json.loads((E/'models.json').read_text());traj=json.loads((R/'results/summaries/basis-seeds-followup-20261010-v1/mechanism/models.json').read_text());extra=[m for m in traj if m.get('trajectory') in ['NiBr2-G96-long-seed43','NiBr2-G96-long-seed44'] and m['id'] not in {v['id'] for v in ms}]
(E/'all-models.json').write_text(json.dumps(ms+extra,indent=2));print('Models',len(ms),'trajectory additions',len(extra))
source=(R/'control/basis-seeds-followup-20261010-v1/mechanism.py').read_text();a=source.index('def sensitivity_one(');b=source.index('\ndef sensitivities(',a);original=source[a:b];modified=original.replace('density=c@c.conj().T','density=c[:,108:288]@c[:,108:288].conj().T')
(E/'sensitivity-window.diff').write_text(''.join(difflib.unified_diff(original.splitlines(True),modified.splitlines(True),fromfile='old/mechanism.py',tofile='new/valence_sensitivity.py')))
(C/'sensitivity_core.py').write_text('from tasklib import *\ns=module("retained_mechanism",R/"control/basis-seeds-followup-20261010-v1/mechanism.py")\nfrom scipy import linalg\npc=s.pc;w=s.w;G=None\ndef initialize():\n global G\n G=s.sensitivity_module()\n'+modified.replace("M/'sensitivities'", "E/'sensitivities'"))
