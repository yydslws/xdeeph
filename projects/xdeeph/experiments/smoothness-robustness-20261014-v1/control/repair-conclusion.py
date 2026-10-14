from workflow import *
rows=list(csv.DictReader((E/'model-scan-summary.csv').open()));diags=load(E/'energy-diagnostics.json');energies={(d['model'],d['scan']):d for d in diags}
for r in rows:
 r['onsite_spectrum_descends_to_floor']=bool(r['onsite_floor_order'] and int(r['onsite_floor_order'])<=119)
 r['energy_spectrum_smoothly_descends']=not energies[(r['model'],int(r['scan']))]['above_floor_rebound_bins'] if r['material']=='NiBr2' else ''
csvout(E/'model-scan-summary.csv',rows)
fail=[r for r in rows if float(r['hopping_max_high9_to_validation_error'])>.05]
ident=lambda rr:'；'.join(f'{r["material"]} {r["model_description"]}，位置{r["scan"]}（结构{r["structure_id"]}，原子{r["rotated_atom_0based"]}，{r["rotation_plane_axis"]}轴，{float(r["hopping_max_high9_to_validation_error"])*100:.3f}%）' for r in rr)
conclusion='换位置、换平面后：onsite高阶远小于模型误差且谱降到数值底的结论成立，五个位置高阶最多为验证误差的0.601%，全部在第20–37阶降到原定义数值底。跳跃项停在低平台、约为验证误差5%这一量级判断仍成立，但5%不是严格上界：'+ident(fail)+'；新扫描最高5.228%，旧扫描最高5.522%。NiBr2四个模型、五个位置的能带能量谱分箱幅度均持续下降，没有明显高阶回升，平滑下降这一结论成立；360点谱未通过“第119阶之前落到底”的额外严格检验，不能声称能量谱已经降到真正数值底。本次只代表所选五个位置。'
p=E/'figure-notes.md';parts=p.read_text().split('\n\n');parts[-1]=conclusion+'\n';s='\n\n'.join(parts);s=s.replace('说谱降到数值底还检查','另对NiBr2能量谱的下降趋势检查').replace('并要求到第119阶之前落到底。这是','；到第119阶之前落到底另记为更严格的检验，不能将其不通过等同于谱不平滑。onsite只沿用旧图的降底阶数，不对前几阶强加下降要求，因为第一、二阶的相对大小可以不同。这是');p.write_text(s)
c=load(E/'completion.json');c.update(onsite_exception_locations=[],energy_spectrum_exception_locations=[],energy_spectrum_smooth_descent_all=True,energy_reaches_floor_before_order120_all=False,conclusion_paragraph=conclusion,summary_criterion_correction='onsite uses old floor-crossing definition; energy decay and arrival at numerical floor reported separately',share_added_bytes=tree_bytes(E));save(E/'completion.json',c)
print(conclusion)
