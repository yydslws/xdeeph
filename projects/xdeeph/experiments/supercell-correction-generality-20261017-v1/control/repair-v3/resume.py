import sys,importlib.util,json,csv
from pathlib import Path
F=Path(__file__).resolve().parent;E=F.parent.parent
spec=importlib.util.spec_from_file_location('repair',E/'control/repair-v2/run.py');r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
# Separate atomic reservation ledger: no writers from prior completed attempts.
source=(E/'control/archive.py').read_text().replace("E=Path(__file__).resolve().parents[1]",'E=Path('+repr(str(E))+')').replace("'audit-reservations.json'","'audit-reservations-v3.json'").replace("'audit-quota.lock'","'audit-quota-v3.lock'")
source=source.replace('reg.write_text(json.dumps(reservations))',"atomic_save(reg,reservations)")
ns={'__file__':str(E/'control/archive.py')}
exec(source,ns)
def atomic_save(path,value):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value));tmp.replace(path)
ns['atomic_save']=atomic_save;r.old.archive=ns['archive'];r.old.migrate=ns['migrate']
prior=r.oldrows
def rows(m):
 result=prior(m);p=E/'repaired-full'/m['id']/'rows.csv'
 if p.exists():result+=list(csv.DictReader(p.open()))
 return result
r.oldrows=rows;r.run(8,'repaired-tail-v3')
v=json.loads((E/'repaired-tail-v3'/r.old.MODELS[8]['id']/'completion.json').read_text());assert v['passed']
