import os
os.environ['PYTHONDONTWRITEBYTECODE']='1'
from pathlib import Path
import sys,json,hashlib,shutil,ast
C=Path(__file__).resolve().parent;E=C.parent
# Preserve the stopped attempt and input protection baseline.
A=C/'attempt-22895';A.mkdir(exist_ok=True)
for name in ['pilot-metrics.json','pilot-submission.json','pilot.sbatch','workflow.py','analyze.py']:
 if (C/name).exists() and not (A/name).exists():shutil.copy2(C/name,A/name)
for name in ['report.md','completion.json','checks.json']:
 if not (A/name).exists():shutil.copy2(E/name,A/name)
before=json.loads((C/'sha256-before.json').read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
 return h.hexdigest()
changed=[p for p,h in before.items() if sha(p)!=h];assert not changed,changed
(C/'resume-preservation-check.json').write_text(json.dumps(dict(unchanged=True,file_count=len(before)),indent=2))
p=C/'workflow.py';s=p.read_text().replace('threshold=1e-10,passed=rel<=1e-10','threshold=1e-8,passed=rel<=1e-8').replace('FM relative difference exceeds 1e-10','FM relative difference exceeds 1e-8')
s=s.replace("for m in MODELS:\n    model=model_copy", "for m in MODELS:\n    previous=next((r for r in load(C/'attempt-22895/checks.json') if r['model']==m['id']),None)\n    if previous is not None:\n     row=dict(previous,threshold=1e-8,passed=previous['relative_Frobenius']<=1e-8,measurement_job_id='22895',reused_measurement=True);checks.append(row);save(E/'checks.json',checks)\n     if not row['passed']:raise RuntimeError('STOP_PRECONDITION: reused FM measurement exceeds 1e-8')\n     continue\n    model=model_copy")
s=s.replace("row=dict(model=m['id'],relative_Frobenius=rel", "row=dict(model=m['id'],measurement_job_id=os.environ['SLURM_JOB_ID'],reused_measurement=False,relative_Frobenius=rel")
s=s.replace("index=2\n  m=MODELS", "index=2\n   report_checks(checks)\n  m=MODELS")
insert='''def report_checks(checks):
 text=['# 结论','','前置检查四模型均通过用户更新后的相对差≤1e-8，继续CPU螺旋能带试点；正式能带与最终对比尚未完成。','','相对差为114原子FM与3×3 FM按几何边配对的全部复数Hamiltonian矩阵元差值Frobenius范数，除以3×3参考范数。前两模型复用作业22895已完成的实测，其余模型由续跑试点实测。','','|模型|实测相对差|阈值|测量作业|','|---|---:|---:|---|']
 for r in checks:text.append(f"|{r['model']}|{r['relative_Frobenius']:.12e}|1e-8|{r['measurement_job_id']}|")
 text+=['','论文源数据已取得，论文DFT带隙1.291052eV；论文xDeepH相对DFT的中点对齐MAE=5.434985meV，最大误差23.576667meV。详细源数据与零点说明见control/attempt-22895/report.md，最终报告将保留并整合这些说明。']
 (E/'report.md').write_text('\\n'.join(text)+'\\n')

'''
s=s.replace('def run(pilot,index):',insert+'def run(pilot,index):')
p.write_text(s);ast.parse(s)
p=C/'analyze.py';s=p.read_text().replace('≤1e−10','≤1e−8')
s=s.replace("report +=", "report +=")
# Add actual values directly to final report, not only a reference to checks.json.
s=s.replace("(E/'report.md').write_text", "report+=['','## 四模型FM开跑前实测检查','','|模型|相对差|阈值|测量作业|','|---|---:|---:|---|']\n for check in load(E/'checks.json'):report.append(f\"|{check['model']}|{check['relative_Frobenius']:.12e}|1e-8|{check['measurement_job_id']}|\")\n (E/'report.md').write_text")
p.write_text(s);ast.parse(s)
print('Resume input hashes verified; threshold 1e-8; first two measurements reused')
