from tasklib import *
def rr(name):return list(csv.DictReader((E/name).open()))
rows=rr('bin-J13-contributions.csv');errors=rr('bin-matrix-errors.csv');models=load(E/'models.json');defs=load(E/'layer-definitions.json');by={(r['model'],r['decomposition'],r['bin']):r for r in rows};eb={(r['model'],r['decomposition'],r['bin']):r for r in errors}
def val(m,k,l):return float(by[m,k,l]['J13_first_order_contribution_original_energy_unit'])
def fmt(r):return f'{float(r["J13_first_order_contribution_original_energy_unit"]):+.6f} [{float(r["CI95_low"]):+.6f}, {float(r["CI95_high"]):+.6f}]'
def table(h,rs):return '\n'.join(['| '+' | '.join(h)+' |','|'+'|'.join(['---']*len(h))+'|']+['| '+' | '.join(map(str,r))+' |' for r in rs])
# Paired differences use exactly the same stored structure resamples.
labels=[('position',l) for l in defs['labels']['position']]+[('orbital',l) for l in defs['labels']['orbital']]+[('spin',l) for l in defs['spin_labels']];boots={m['id']:np.load(E/'models'/m['id']/'bin-bootstrap.npz')['contribution'] for m in models};contrasts=[]
for aa,bb in [('NiBr2-G96-short','NiBr2-G96-long'),('NiBr2-G96-long','NiBr2-G96-long-seed43'),('NiBr2-G96-long','NiBr2-G96-long-seed44'),('NiBr2-G96-long','NiBr2-G160-long'),('NiBr2-G96-long','NiBr2-B16-long'),('NiBr2-G96-long','NiBr2-B20-long')]:
 for i,(kind,label) in enumerate(labels):
  d=boots[bb][:,i]-boots[aa][:,i];lo,hi=np.quantile(d,[.025,.975]);contrasts.append(dict(model_a=aa,model_b=bb,decomposition=kind,bin=label,J13_contribution_b_minus_a=val(bb,kind,label)-val(aa,kind,label),paired_CI95_low=lo,paired_CI95_high=hi,bootstrap_n=2000))
csvout(E/'paired-bin-model-differences.csv',contrasts)
# Compare MAE and sensitivity with all bins within the same partition, avoiding spin counts.
rankrows=[]
for m in models:
 for kind in ['position','orbital']:
  ls=defs['labels'][kind];major=sorted(ls,key=lambda l:-abs(val(m['id'],kind,l)))[:5];maes=sorted(ls,key=lambda l:-float(eb[m['id'],kind,l]['MAE_abs_complex_error']));sens=sorted(ls,key=lambda l:-float(eb[m['id'],kind,l]['mean_abs_sensitivity']))
  for l in major:
   er=eb[m['id'],kind,l];rankrows.append(dict(model=m['id'],decomposition=kind,bin=l,MAE_rank_descending=maes.index(l)+1,sensitivity_rank_descending=sens.index(l)+1,total_bins=len(ls),MAE=float(er['MAE_abs_complex_error']),relative_L1_error=float(er['relative_L1_error']),mean_abs_sensitivity=float(er['mean_abs_sensitivity']),J13_contribution=val(m['id'],kind,l)))
csvout(E/'major-bin-error-sensitivity-ranks.csv',rankrows)
lines=['', '实测结论（仅限既有占据态一阶近似）：','']
lines += [table(['模型','Ni valence onsite贡献及95%CI','Ni semicore onsite贡献及95%CI','Br onsite贡献及95%CI','h0贡献及95%CI','自旋相关合计及95%CI'],[[m['id'].replace('NiBr2-',''),fmt(by[m['id'],'position','Ni_onsite_valence']),fmt(by[m['id'],'position','Ni_onsite_semicore_touch']),fmt(by[m['id'],'position','Br_onsite']),fmt(by[m['id'],'spin','h0_I']),fmt(by[m['id'],'spin_summary','hx_hy_hz_combined'])] for m in models]),'']
short='NiBr2-G96-short';long='NiBr2-G96-long';br1=val(short,'position','Br_onsite');br2=val(long,'position','Br_onsite');ni1=val(short,'position','Ni_onsite_valence');ni2=val(long,'position','Ni_onsite_valence');se1=val(short,'position','Ni_onsite_semicore_touch');se2=val(long,'position','Ni_onsite_semicore_touch')
lines += [f'short→long：Br onsite由{br1:+.6f}降到{br2:+.6f}，这是最大改善；Ni valence只由{ni1:+.6f}到{ni2:+.6f}，Ni semicore由{se1:+.6f}到{se2:+.6f}，并未同步大幅消失。轨道上主要对应Br p–p和s–s改善，Ni d–d及semicore p–p残留。精确价带误差不能与这些数直接相加比较，因为敏感度包含低带。','']
seedids=[long,'NiBr2-G96-long-seed43','NiBr2-G96-long-seed44'];basisids=[long,'NiBr2-G160-long','NiBr2-B16-long','NiBr2-B20-long']
for name,ids in [('三个G96 long seed',seedids),('long不同basis',basisids)]:
 ranges=[]
 for label in ['Ni_onsite_valence','Ni_onsite_semicore_touch','Br_onsite']:
  vs=[val(m,'position',label) for m in ids];ranges.append(f'{label} {min(vs):+.6f}到{max(vs):+.6f}')
 lines += [name+'：'+ '；'.join(ranges)+'。这是描述性跨模型范围；逐箱结构配对差异区间在paired-bin-model-differences.csv，不能把结构bootstrap当成更多独立训练seed。','']
spin=[(m['id'],val(m['id'],'spin','h0_I'),val(m['id'],'spin_summary','hx_hy_hz_combined')) for m in models];lines += ['自旋：各模型h0和hx+hy+hz数值见表。h0是主导项，不能假设“交换误差一定主要在显式自旋项”。h0乘I只表示矩阵对自旋指标相同，它仍可随输入磁矩方向变化；所以标量Hamiltonian误差也能改变方向回归J。这次敏感度又包含全部占据态，结论只针对该近似。','']
lines += ['矩阵元误差：Ni onsite在位置分箱中通常MAE较大；Ni d–d和semicore p–p也有较高敏感度。但MAE下降不等于J改善：G96 long的Ni onsite MAE约减半，Ni semicore的J贡献仍几乎不变。short的Br onsite MAE比Ni valence onsite小，却贡献更大；这说明误差随磁方向的排列比单一平均MAE更关键。主要箱的MAE、相对误差和敏感度排名在major-bin-error-sensitivity-ranks.csv，完整其它箱在bin-matrix-errors.csv。不能把“平均敏感度高”单独当成因果证明。','']
valid=rr('new-inference-first-order-validity.csv');lines += [table(['模型','一阶/精确价带误差','一阶/占据态差值回归','占据态相对L2余项'],[[r['model'].replace('NiBr2-',''),f'{float(r["first_order_over_exact_valence_error"]):.3f}',f'{float(r["first_order_over_occupied_delta_J13"]):.3f}',f'{100*float(r["relative_L2_remainder_vs_occupied"]):.2f}%'] for r in valid]),'', '同一窗口的占据态能量误差与一阶较一致；价带误差不一致主要受窗口口径影响。另一个差别是Huber非线性：分别拟合模型和DFT再相减，不严格等于拟合逐结构误差；new-inference-first-order-validity.csv把两者分开列出。','']
p=E/'results.md';text=p.read_text();text=text.replace('这份占据态一阶拆解的主要位置/轨道箱分别是', '这份占据态一阶拆解主要来自onsite：short是Br，long残留Ni价层和semicore；轨道主要是Br p/s、Ni d和semicore p，自旋无关h0占主导。全部仍是近似；按跨模型贡献排名，位置/轨道箱分别是');text=text+'\n'.join(lines)
p.write_text(text)
save(E/'conclusions-complete.json',dict(done=True,paired_difference_rows=len(contrasts),major_error_rank_rows=len(rankrows)))
