import json,csv,collections
from pathlib import Path
import numpy as np
E=Path(__file__).resolve().parents[1];C=E/'control'
def save(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False))
def main():
 models=json.loads((C/'models.json').read_text());rows=[];states={};pilots={}
 for m in models:
  p=E/'full'/m['id']
  if (p/'completion.json').exists():states[m['id']]=json.loads((p/'completion.json').read_text())
  if (p/'rows.csv').exists():rows+=list(csv.DictReader((p/'rows.csv').open()))
 for p in (E/'pilot').glob('*/completion.json'):pilots[p.parent.name]=json.loads(p.read_text())
 for r in rows:
  for k in ['H_relative_Frobenius','hopping_relative_MAE_change','hopping_MAE_u_eV']:r[k]=float(r[k])
  r['passed']=r['passed']=='True'
 failures=[r for r in rows if not r['passed']];groups=collections.defaultdict(list)
 for r in rows:groups[r['reference_source'],r['shape'],r['batch']].append(r)
 expected=sum(len(m['validation_ids'])*5*3*5 for m in models);complete=len(rows)==expected and len(states)==9 and all(x['passed'] for x in states.values())
 conclusions={s:bool(complete and all(r['passed'] for r in rows if r['reference_source']==s)) for s in 'bc'}
 first=('无需被测结构参考的方案(b)/(c)均通过全部组合。' if all(conclusions.values()) else '无需被测结构参考的方案(b)/(c)未通过通用性门槛；失败维度见主表与失败清单。') if complete else '实验尚未完成，不能判定无需参考的方案(b)/(c)是否通用。'
 text=[first,'',f'完成组合 {len(rows)}/{expected}；失败 {len(failures)}。金标准和阈值见 control/predeclared.md。CrI3基准为来源原始2×2（32原子），NiBr2为3×3（27原子）。','', '|参考来源|形状|batch|n|最大H相对差|通过率|p50|p90|p95|p99|','|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
 for (s,shape,b),rs in sorted(groups.items()):
  vals=[r['H_relative_Frobenius'] for r in rs];q=np.quantile(vals,[.5,.9,.95,.99]);text.append(f'|{s}|{shape}|{b}|{len(rs)}|{max(vals):.9g}|{sum(r["passed"] for r in rs)/len(rs):.2%}|'+ '|'.join(f'{v:.7g}' for v in q)+'|')
 text+=['','失败清单：failures.csv（全部保留，无剔除）；全部组合：all-rows.csv。逐层E/O、真实/填充边数及c_real：各模型 *-receipt.json。','', '旧C异常结构为NiBr2-G160-short/95，旧hopping MAE=3642.1039750873133 μeV；其batch=[99,92,95,89]，旧程序使用容量8而真实结构只有4。新程序按真实边数，不按容量计算c_real。','', '训练校准与验证严格隔离：(b)训练16结构、(c)全部训练结构。混合batch仍使用全batch逐扇区归一化，故校准常数并不能保证每个不同结构的归一化统计相同；此点须以测量失败清单验证。','', '只用CPU/fp64/complex128、无训练、无DFT、不改旧结果、不更新HANDOFF。原始H统计后删除，每模型保留一个审计结构；各模型deletion-manifest.json记录删除路径、大小、SHA256和统计文件。开始/结束SHA256见各模型目录。']
 (E/'report.md').write_text('\n'.join(text)+'\n')
 for name,rs in [('all-rows.csv',rows),('failures.csv',failures)]:
  if rows:
   with (E/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rs)
 save(E/'completion.json',dict(status='complete' if complete else 'incomplete',completed_combinations=len(rows),expected_combinations=expected,failures=len(failures),no_reference_universal=conclusions,models=states,pilots=pilots,share_bytes=sum(p.stat().st_size for p in E.rglob('*') if p.is_file()),share_cap_bytes=20*2**30))
if __name__=='__main__':main()
