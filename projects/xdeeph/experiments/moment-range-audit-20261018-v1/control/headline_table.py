"""Format saved results only: no fitting, bootstrap, inference or eigensolve."""
import csv, hashlib, io, json
from datetime import datetime
from pathlib import Path
P=Path('/share/lws/projects/xdeeph'); E=P/'experiments/moment-range-audit-20261018-v1'; O=E/'supplementary/headlines'
paths=[E/'supplementary/exclusion/metrics.json',E/'supplementary/exclusion/onsite-pass-checks.json',P/'experiments/mae-j-reference-audit-20261018-v1/common-reference-contributions.csv',P/'experiments/mae-j-reference-audit-20261018-v1/common-reference-summary.csv',P/'HANDOFF.md']
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
assert not (O/'sha256-start.json').exists(), 'Do not overwrite historical receipts'
report=E/'report.md'; old=report.read_bytes(); (O/'report-before.md').write_bytes(old)
start={str(p):sha(p) for p in paths}; dump(O/'sha256-start.json',dict(time=datetime.now().astimezone().isoformat(),sources=start,report=sha(report)))
a=json.loads(paths[0].read_text()); checks={(r['model'],r['variant']):r for r in json.loads(paths[1].read_text())}
models=['NiBr2-G96-long','NiBr2-G96-long-seed43','NiBr2-G96-long-seed44','NiBr2-G160-long','NiBr2-B16-long','NiBr2-B20-long']
rows=[]
def add(label,r,change=False,status=None):
 rows.append(dict(label=label,original=r['original'],after_exclusion=r['after_exclusion'],change=r['after_exclusion']-r['original'],original_CI95=[r['original_CI95_low'],r['original_CI95_high']],after_CI95=[r['after_CI95_low'],r['after_CI95_high']],conclusion_changed='是' if change else '否',status=status))
def find(**kw):
 rr=[r for r in a if all(r[k]==v for k,v in kw.items())]; assert len(rr)==1,(kw,len(rr));return rr[0]
for m in models:
 add(f'LKAG · {m} · (J1+J3)/DFT',find(experiment='lkag-exchange',model=m,metric='J_over_DFT',variant='model',coefficient='J13'))
for m in models:
 for v in ['uncorrected','full','without_magnetic','without_bond','without_onsite','oracle']:
  c=checks[m,v]; s=[c['old_pass']=='True',c['after_pass']]
  add(f'onsite · {m} · {v} J/DFT',find(experiment='onsite-shift-correction',model=m,variant=v,metric='J_over_DFT'),s[0]!=s[1],s)
contrib=list(csv.DictReader(paths[2].open())); summaries=list(csv.DictReader(paths[3].open()))
for m in ['NiBr2-G96-short']+models:
 cc={r['component']:float(r['J']) for r in contrib if r['model']==m}
 f=cc['Ni_scalar']/cc['total']
 rows.append(dict(label=f'MAE/J · {m} · Ni d 标量/总一阶 δJ',original=f,after_exclusion=f,change=0.,original_CI95=None,after_CI95=None,conclusion_changed='否',status=None))
 add(f'MAE/J · {m} · c_s S/总一阶 δJ',find(experiment='mae-j-reference-audit',model=m,metric='common_J_fraction'))
for m in [models[0],models[-1]]:
 for metric in ['relax_slope','relax_R2','net_slope','net_R2']:
  r=find(experiment='frozen-vs-full-response/pairs-500',model=m,metric=metric)
  if metric.endswith('slope'):
   changed=(r['original_CI95_high']<1)!=(r['after_CI95_high']<1)
  else: changed=True
  add(f'frozen/full · {m} · {metric}',r,changed)
assert len(rows)==64
fmt=lambda x:f'{x:.6f}'
def ci(x): return '未保存份额区间' if x is None else '['+', '.join(fmt(v) for v in x)+']'
lines=['## 头条数字对照','', '本表仅整理已保存结果，属于看到越界审计与剔除结果后的事后补充，不改变原预设判读。差值＝剔除后−原值；全表比值及份额均用无量纲小数（0.385691＝38.5691%）。', '', '剔除口径沿用全部原子越界 ID 4、129、171、264：LKAG 4→3 个参考构型，onsite validation 100→98 个构型，frozen/full 500→493 对；MAE/J 的 300 个训练构型无越界。剔除与截断是不同诊断，本表没有用截断后的新能量替换旧结果。frozen/full 两列区间均为已有的按构型 bootstrap；其它区间沿用各原表方法。', '', '“结论改变”按实际判读填写：LKAG 是否仍接近 DFT、onsite 原点估计通过门槛、斜率区间是否严格低于 1，以及 frozen/full 的低相关描述是否仍成立；不以“变化超过原区间宽度 10%”直接代替结论改变。onsite 列出 full、基线及所有已有消融/oracle，数值后括号为通过/不通过；Ni 门槛仍是 J/DFT≥0.9 且 MAE/uncorrected≤1.05。', '', '|实验 / 模型 / 指标|原值|剔除越界构型后的值|两者之差|原 95% 区间|新 95% 区间|结论是否改变|','|---|---:|---:|---:|---|---|:---:|']
for r in rows:
 vals=[fmt(r['original']),fmt(r['after_exclusion'])]
 if r['status'] is not None:
  vals=[v+('（通过）' if s else '（不通过）') for v,s in zip(vals,r['status'])]
 lines.append('|'+ '|'.join([r['label'],*vals,f"{r['change']:+.6f}",ci(r['original_CI95']),ci(r['after_CI95']),r['conclusion_changed']])+'|')
lines += ['', 'Ni d 份额定义为未扣共同方向的 Ni d onsite 自旋无关标量 δJ / 总一阶 δJ；不是 Ni d 矩阵 MAE 的份额，也不是扣 c_s S 后的剩余份额。源表只保存该项贡献和总贡献各自的区间，没有保存两者比值的联合抽样区间，故明确标为“未保存份额区间”，不将两个边际区间端点相除冒充 95% 区间；c_s S 份额的联合区间已保存并原样列出。两项允许相互重叠，不能相加当作互斥贡献。', '', '推理输入规则：推理前将每个 Ni/Cr 原子的磁矩大小截断到对应模型实际训练集、同元素的 [min,max] 范围，保持方向及其它输入不变；配体不需要截断，保留原输入。本审计中 Ni 范围为 [1.3788100481, 1.3879599571] μB，Cr 为 [3.3031001091, 3.5973999500] μB。该规则用于后续推理，本轮只写明规则，未修改推理程序或旧结果；Ni 大小扫描支持避免训练下界外的陡变，Cr 没有越界样本可作同类实证，配体“不需要”对应本次 Br/I flag=0 输入及已保存 Br 扫描，不能推广到其它配体模型。', '', '来源：[逐指标已保存对照](supplementary/exclusion/metrics.csv)、[onsite 通过检查](supplementary/exclusion/onsite-pass-checks.json)、[Ni d 贡献原表](../mae-j-reference-audit-20261018-v1/common-reference-contributions.csv)、[共同项份额原表](../mae-j-reference-audit-20261018-v1/common-reference-summary.csv)；[本表 CSV](supplementary/headlines/table.csv)。', '']
conclusion='需要改写的是 frozen/full 在剔除越界构型条件下的低相关描述及净差斜率不能判定小于 1 的判断（现为高相关且净差斜率显著小于 1），以及 onsite 的 without_onsite 消融中 G96 seed42/G160/B16 的通过结论；LKAG 接近 DFT、full 仍仅 1/10 通过及 relax 斜率仍显著小于 1 只需更新数值，MAE/J 训练归因份额不变。'
lines += [conclusion,'']
heading,body=old.decode().split('\n',1)
report.write_text(heading+'\n\n'+'\n'.join(lines)+'\n'+body+'\n\n'+conclusion+'\n')
dump(O/'table.json',rows)
s=io.StringIO(); w=csv.DictWriter(s,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows);(O/'table.csv').write_text(s.getvalue())
amend=E/'control/predeclared.md'
with amend.open('a') as f:
 f.write('\n\n## Amendment：头条数字对照与后续输入规则\n\n'+datetime.now().astimezone().isoformat()+'。在已看到越界审计、大小扫描和剔除主表后，事后整理64行头条对照；只读保存结果，不新增拟合/抽样/推理/对角化，不改变原预设判读。结论改变按原通过门槛、斜率CI与相关性描述判断，不等同于10%区间宽度阈值。Ni d份额没有保存联合CI，明确留缺；后续推理采用Ni/Cr大小截断到各自训练范围、配体不截断的输入规则，本次仅写入报告，不改程序或旧结果。\n')
completion=E/'completion.json'; j=json.loads(completion.read_text());j['supplementary']['headline_comparison']={'done':True,'rows':len(rows),'saved_results_only':True,'inference':False,'table':str(O/'table.csv'),'Ni_d_fraction_CI':'not saved; no new bootstrap','conclusion':conclusion};dump(completion,j)
assert report.read_text().split('\n'+body,1)[1]=='\n\n'+conclusion+'\n', 'Original report body must remain byte-for-byte'
assert all(sha(p)==v for p,v in start.items())
assert sum(r['conclusion_changed']=='是' for r in rows)==9
end=dict(time=datetime.now().astimezone().isoformat(),sources={str(p):sha(p) for p in paths},sources_unchanged=True,original_report_body_preserved=True,rows=len(rows),conclusion_changes=9,report=sha(report),artifacts={str(p):sha(p) for p in [O/'table.csv',O/'table.json',amend,completion]})
dump(O/'sha256-end.json',end)
print(json.dumps(end,ensure_ascii=False,indent=2))
