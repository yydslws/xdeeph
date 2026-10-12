from tasklib import *
def rows(name):
 out=list(csv.DictReader((E/name).open()))
 for r in out:
  for k,v in r.items():
   if v in ['True','False']:r[k]=v=='True'
   elif k not in ['model','trajectory','quantity','bin','window','decomposition','closure_usable']:
    try:r[k]=float(v)
    except (ValueError,TypeError):pass
 return out
report=module('j_error_v2_report',E/'control/report.py');report.write_report(rows('first-order-closure.csv'),rows('window-stability.csv'),rows('onsite-gap-comparison.csv'),rows('position-old-new-comparison.csv'))
finish_hashes();v=load(E/'preservation-check.json');assert v['all_unchanged'];save(E/'final-completion.json',dict(done=True,models=27,all_protected_files_unchanged=True,report_import_fix=True));print('COMPLETE',flush=True)
