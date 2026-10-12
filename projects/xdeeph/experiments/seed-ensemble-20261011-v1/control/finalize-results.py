from pathlib import Path
import csv,json,datetime
D=Path('/share/lws/projects/xdeeph/experiments/seed-ensemble-20261011-v1');C=D/'control'
rows=list(csv.DictReader((D/'summary.csv').open()));assert len(rows)==14
lines=['全量完成：14个组合、280个wide结构、NiBr2 short/long各300个训练结构的物理量。全部CPU，N3 fp64、bs1、float64磁矩、complex128，stats-only。本地原始输出统计后删除。',
'先定的标准没有完全满足：CrI3各basis的long比值都比short低，但long仍为0.77–0.88，明显高于独立噪声预期0.577，说明平均只能消掉一部分残差，仍有共享部分或seed幅度不均。NiBr2反而short比值0.649低于long的0.692；不能说long新增毛刺主要是独立随机噪声。',
'各组合R降幅与DTR几乎一致，S比值全部在0.999979–0.999992，响应基本不变。比值的分母按预设使用三个seed几何平均；seed幅度差异大时比值可能超过1，这不等于平均残差超过最大单seed，也不能直接把比值换算成共享噪声比例。',
'以下DTR/R/S均按相同wide方向统计几何汇总；完整各seed数值见summary.csv与各组合-statistics.csv。',
'|材料/basis|stage|平均模型DTR|DTR比值|R比值|S比值|\n|---|---|---:|---:|---:|---:|']
for q in rows:lines.append('|%s %s|%s|%.6g|%.4f|%.4f|%.6f|'%(q['material'],q['basis'],q['stage'],*[float(q[k]) for k in ['ensemble_DTR','DTR_ratio','R_ratio','S_ratio']]))
lines+=['NiBr2物理量定义是train300 Huber全量纯方向价带109–288 J13模型/DFT；不是背景中的validation Huber比值。J与onsite gap由平均后的H重新计算。',
'|stage|J seed42/43/44|平均H的J|seed J算术均值|平均H减seed均值|Br gap seed42/43/44 → 平均H|Ni gap seed42/43/44 → 平均H|\n|---|---|---:|---:|---:|---|---|']
for stage in ['short','long']:
 rr=list(csv.DictReader((D/'mechanism'/('NiBr2-G96-'+stage)/'physics.csv').open()));j=[float(q['J13_ratio']) for q in rr];gaps=[]
 for key in ['Br_onsite_gap','Ni_onsite_gap']:
  v=[abs(float(q[key])) for q in rr];gaps.append(' / '.join('%.6f'%x for x in v[:3])+' → %.6f'%v[3])
 lines.append('|%s|%s|%.6f|%.6f|%+.6f|%s|%s|'%(stage,' / '.join('%.6f'%x for x in j[:3]),j[3],sum(j[:3])/3,j[3]-sum(j[:3])/3,*gaps))
lines+=['NiBr2 long平均H的J=0.6511，seed均值0.6496，差0.00145；short为0.04488，对应均值0.04093，差0.00394。DTR分别下降约31%和35%，J保留在seed总体水平，onsite gap也接近各seed均值。支持平均消掉的残差对本轮J没有明显损害；不是统计等价性检验，也不代表所有物理量。',
'CrI3平均后DTR从小到大：short G128 < G96 < G160 < B12 < B20 < B16（单seed几何均值最后两名为B16 < B20）；long G160 < G128 < G96 < B12 < B20 < B16（排序不变）。NiBr2只有G96，平均后short仍优于long。',
'6组pilot全部通过，共5400项与既有wide逐项完全相等；平均残差线性误差最大2.972e-14，低于1e-12。',
'提交：pilot18760、门控18761(afterok:18760)，全量数组18851–18858，报告18859。全量提交时18235已完成，先核验当前训练completion、best metadata和最终epoch日志后无依赖启动；未挂旧wide链。持久空间估算0.830130 GiB，通过20 GiB门槛。4节点每节点最多4并行，启动检查本地空间，无/share原始输出回退。详细命令见control/full-submission.json。',
'早期pilot状态报告18769曾与门控报告并发写同一临时JSON而报错；后续最终报告已成功，全部科学统计完整。864份推理回执均done、输入未变、节点临时目录已删除。']
h=json.loads((D/'preservation-check.json').read_text());assert h['all_unchanged'] and h['before']==h['after'];lines.append('保护校验：1550份初始关键输入前后SHA256完全一致；运行时新增checkpoint和输入另由864份回执校验。HANDOFF未更新，旧结果和checkpoint未修改。')
(D/'results.md').write_text('\n\n'.join(lines).replace('|\n\n|','|\n|')+'\n')
(C/'final-completion.json').write_text(json.dumps(dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),combinations=14,wide_structures=280,mechanism_structures_per_stage=300,pilot_all_equal=True,max_linearity_abs_error=2.971928259043466e-14,preservation_unchanged=True),indent=2)+'\n')
print('FINAL_RESULTS_WRITTEN')
