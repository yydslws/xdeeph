from response_core import *
from fvf_aggregate import local_summary
from sampled_pair_aggregate import aggregate
from amendment_protection import source_audit
from pilot_recovery import root_for

def fmt(x,interval=None):
 if x is None:return 'NA'
 s=f'{x:.6g}'
 if interval is not None:s+=f' [{interval[0]:.6g}, {interval[1]:.6g}]'
 return s

def finish(status='complete'):
 locals_=local_summary();dfts=aggregate();localok=all(r['complete'] for r in locals_);dftok=all(r['complete'] for r in dfts);before=json.loads((C/'sha256-before.json').read_text());after,authorized,changes=source_audit(before);save(C/'sha256-after.json',dict(all_unchanged=not changes,changed=changes,authorized_amendments=authorized,files=after))
 pilot=[]
 for mi in [0,8]:
  for si in [0,1]:
   sid=SEL[MS[mi]['material']]['selected'][si]['id'];root=root_for('pilot',MS[mi]['id'],sid);entry=dict(model=MS[mi]['id'],structure=sid)
   for name in ['zero-check','k-check','resources','completion']:
    path=root/(name+'.json');entry[name]=json.loads(path.read_text()) if path.exists() else None
   globalroot=E/'pilot-global'/MS[mi]['id']/sid;has_corrected=(globalroot/'completion.json').exists() and json.loads((globalroot/'completion.json').read_text())['done'];originalstats=root/'statistics.json';has_native=originalstats.exists() and json.loads(originalstats.read_text())['meta'].get('global_full_rotates_ligand_moments',False);entry['global_input_verified']=has_corrected or has_native
   if has_corrected and entry['k-check'] is not None:
    entry['corrected_global_k_check']=json.loads((globalroot/'k-check.json').read_text());entry['k-check']['passed']=all(r['passed'] for r in entry['k-check']['rows'] if r['kind']=='pair_K') and entry['corrected_global_k_check']['passed']
   pilot.append(entry)
 save(E/'pilot-summary.json',pilot);gate=all(r['zero-check'] and r['zero-check']['passed'] and r['k-check'] and r['k-check']['passed'] and r['completion'] and r['completion']['done'] and r['global_input_verified'] for r in pilot);usage=sum(q.stat().st_size for q in E.rglob('*') if q.is_file());free=__import__('shutil').disk_usage('/share');scientific_complete=localok and dftok and gate and not changes and usage<10*2**30;done=scientific_complete and not (C/'import-side-effect-incident.json').exists()
 header=[]
 from datetime import datetime,timezone,timedelta
 checked_at=datetime.now(timezone(timedelta(hours=8))).isoformat()
 if localok and any(r.get('ratio') is not None for r in locals_):
  ratios=[r['ratio'] for r in locals_ if r.get('ratio') is not None];dominants=sorted(set(r['dominant_block'] for r in locals_));header.append(f'模型完整磁构型响应与冻结场的有效K比值为 {min(ratios):.4g}–{max(ratios):.4g}，各模型主导块见主表（{", ".join(dominants)}）。')
 elif localok:header.append('冻结有效曲率分母不稳定，无法给出可靠的完整/冻结比值；绝对曲率与块贡献见下表。')
 else:header.append('模型完整磁构型响应与冻结场预测的差异及主导块尚不能给出全模型结论：'+('pilot完整数值门槛尚未确认（含仍在计算或已失败的项，详见pilot表）。' if not gate else '正式计算尚未全部完成。'))
 if dftok:
  header.append('与DFT同几何结构对的自洽响应检验结果为：'+'；'.join(m['model']+' '+m['judgement'] for m in dfts if m.get('included'))+'。')
 else:header.append('与DFT同几何结构对相比，模型自洽响应是否正确尚未完成检验，不能据已有onsite误差斜率替代本次响应斜率。')
 text='\n'.join(header)+'\n\n'
 text+=f'状态：**{('scientific_complete_with_execution_deviation' if scientific_complete else status) if not done else "complete"}**。CPU / fp64 / bs=1；不训练、不运行DFT；全部结果为固定电子数占据能带能量，**没有DFT总能量，不等于真实磁能量差**。\n\n'
 text+='第4步已按用户在配对结果产生前授权的amendment修订（control/predeclared.md末段）：每材料先500对，若任一指定模型斜率或R²的95%区间宽度>0.1则扩至预选2000对；仅每材料两个指定模型及共享DFT。完整构型能量按来源/构型缓存，第1–3步仍覆盖全部10模型。\n\n'
 sampling=json.loads((C/'pair-sampling.json').read_text());text+='| 材料 | 四档库存容量 | 首阶段500对各档数量 | 最大2000对各档数量 |\n|---|---|---|---|\n'
 for mat,d in sampling['materials'].items():text+='| '+' | '.join([mat,str(d['capacity']),str(d['stages']['500']['stratum_counts']),str(d['stages']['2000']['stratum_counts'])])+' |\n'
 text+='\n四档为[0,60)、[60,90)、[90,120)、[120,180]°；不足档全取并按预设顺序重新分配剩余名额。随机种子2026101804，嵌套抽样及SHA256见control/pair-sampling.json和pairs-sampled-*.csv；这是分层样本上的回归，不将其冒称全库存均匀加权回归。\n\n'
 decisionfile=C/'pair-stage-decision.json'
 if decisionfile.exists():
  text+='扩样决定（保留500对版DFT-summary-500.json及对应响应CSV）：\n\n'
  for mat,d in json.loads(decisionfile.read_text()).items():text+=mat+'：'+('扩展到2000对' if d['expand'] else '停止于500对')+'；依据 '+json.dumps(d['evidence'],ensure_ascii=False)+'。\n\n'
 text+='| 材料 | 模型 | K_full/K_frozen（95% CI） | 10–20°比值 | ΔK一阶闭合份额（95% CI） | 主导块 | DFT斜率（95% CI） | R²（95% CI） |\n|---|---|---|---|---|---|---|---|\n'
 for row,df in zip(locals_,dfts):
  r=df.get('regression') or {};ci95=df.get('CI95') or {};text+='| '+ ' | '.join([row['material'],row['model'],fmt(row.get('ratio'),row.get('ratio_CI')),fmt(row.get('ratio_10_20')),fmt(row.get('first_order_closure'),row.get('closure_CI')),row.get('dominant_block','NA'),fmt(r.get('slope'),ci95.get('slope')),fmt(r.get('R2'),ci95.get('R2'))])+' |\n'
 text+='\n以下六类能量块份额按固定(+20°,+20°)、第一切向基路径的ΔE_relax归一；主表曲率闭合按ΔK=K_full−K_frozen归一；有符号份额可超出[0,1]，表示抵消，线性未闭合部分单独保留。\n\n'
 text+='| 材料×模型 | onsite标量/spin0 | onsite标量/spin1 | onsite非标量/spin0 | onsite非标量/spin1 | hopping/spin0 | hopping/spin1 |\n|---|---|---|---|---|---|---|\n'
 for row in locals_:
  vals=[]
  for name in ['onsite_scalar/spin0','onsite_scalar/spin1','onsite_nonscalar/spin0','onsite_nonscalar/spin1','hopping/spin0','hopping/spin1']:
   block=row.get('energy_blocks',{}).get(name,{});vals.append(fmt(block.get('share'),block.get('share_CI')))
  text+='| '+' | '.join([row['material']+' '+row['model'],*vals])+' |\n'
 text+='\n| 模型 | 固定20°路径 ΔE_relax (meV,95% CI) | 能量一阶闭合份额 (95% CI) | ΔE主导块 |\n|---|---|---|---|\n'
 for row in locals_:text+='| '+' | '.join([row['model'],fmt(row.get('delta_E_relax_20_meV'),row.get('delta_E_relax_20_CI')),fmt(row.get('energy_closure'),row.get('energy_closure_CI')),row.get('energy_dominant_block','NA')])+' |\n'
 text+='\n| 模型 | J_frozen (meV,95% CI) | J_full (meV,95% CI) | J_full−J_frozen (meV,95% CI) |\n|---|---|---|---|\n'
 for row in locals_:
  def neg_half_interval(x):return [-x[1]/2,-x[0]/2] if x else None
  text+='| '+' | '.join([row['model'],fmt(row.get('J_frozen_meV'),neg_half_interval(row.get('K_frozen_CI'))),fmt(row.get('J_full_meV'),neg_half_interval(row.get('K_full_CI'))),fmt(-row['delta_K_meV']/2 if 'delta_K_meV' in row else None,neg_half_interval(row.get('delta_K_CI')))])+' |\n'
 text+='\n| 模型 | 冻结场原始能量拟合RMSE (meV) | 完整响应原始能量拟合RMSE (meV) |\n|---|---|---|\n'
 for row in locals_:text+='| '+' | '.join([row['model'],fmt(row.get('raw_frozen_RMSE_mean_meV')),fmt(row.get('raw_full_RMSE_mean_meV'))])+' |\n'
 text+='\n| 模型 | 全局+20° ΔE_full (meV,95% CI) | ΔE_frozen (meV,95% CI) | ΔE_relax (meV,95% CI) | 全局各角最大 abs ΔE_full (meV) |\n|---|---|---|---|---|\n'
 for row in locals_:
  vals=[]
  for key in ['delta_full_meV','delta_frozen_meV','relax_meV']:
   item=row.get('global_20',{}).get(key,{});vals.append(fmt(item.get('mean'),item.get('CI')))
  text+='| '+' | '.join([row['model'],*vals,fmt(row.get('global_full_max_abs_meV'))])+' |\n'
 text+='\n局部计算沿用lkag v1的非共线冻结onsite奇交换场、完整SOC H、S及电子数。每结构固定一个磁性位点及其最近不同磁性位点，含两切向基/四混合分量。周期像随胞内位点一起转动，J=−Keff/2是该胞周期扰动的有限角有效系数，不能冒称周期键分辨LKAG J，亦不能与旧构型回归J直接相减。J_full−J_frozen=−ΔK/2的量化解释采用相同投影的一阶块贡献与结构bootstrap区间。\n\n'
 text+='5/10/15/20°主拟合与10/15/20°对照，保留单点一阶转矩。逐结构单点K、完整2×2 K、扭矩、混合及原能量拟合残差见各任务fit.json、local-by-structure.csv；混合曲率块贡献和区间见block-contributions.csv，固定20°实际能量的元素/壳层块贡献、有符号份额及绝对L1份额见energy-block-contributions.csv。全局y轴共同转动原能量差见global-rotation.csv。两材料均有SOC。完整模型的全局输入同时转动Ni/Cr及非零Br/I配体磁矩；冻结H仍沿用lkag仅转Ni/Cr onsite交换场、固定其余onsite及hopping的定义，故冻结基线还含该近似的误差，不能将非零值仅归于SOC，也不把它冒称无SOC SU(2)精确检验。最初pilot的仅Ni/Cr全局路径不纳入最终全局表，补算及核验见control/global-input-clarification.md。\n\n'
 inv=json.loads((E/'geometry-inventory.json').read_text());text+='同几何容差1e-6 Å，匹配元素顺序、晶格及对应原子位置，不作置换/旋转；无序对按ID确定m1→m2，磁差按Ni/Cr原子角差RMS，完整m2推理仍读取原始配体磁矩。\n\n| 材料 | 结构 | 几何组 | 同几何对 | [0,5)° | [5,20)° | [20,60)° | [60,120)° | [120,180]° |\n|---|---|---|---|---|---|---|---|---|\n'
 for row in inv['summary']:text+='| '+' | '.join(map(str,[row['material'],row['structures'],row['geometry_groups'],row['pairs'],*row['angle_bins']]))+' |\n'
 text+='\n第4步按amendment从全数据集分层随机抽样，最多每材料2000对，先500对按预设区间宽度规则决定是否扩样；仅指定四模型有DFT对照，其余主表该项NA为未安排。抽样可包含模型训练结构，不能视作独立测试集泛化证明。DFT比较量为 E[H(m2)]−E[frozen H(m1)→m2]，完整原磁矩模输入，冻结保留m1交换场幅。OLS含截距，bootstrap按结构对2000次；NiBr2只有1个几何组，结构对共享端点，结构对区间不代表独立几何泛化，按预注册不作跨几何确认性结论。CrI3另有按几何组bootstrap敏感性区间。Ni旧0.63–0.74是能级随构型变化的斜率，本实验能带响应斜率是另一统计量，不能直接替代。\n\n'
 text+='Pilot：\n\n| 模型 | 结构 | 0° max ΔH (eV) | 0° abs ΔE (eV) | k门槛 |\n|---|---|---|---|---|\n'
 for row in pilot:
  z=row['zero-check'] or {};k=row['k-check'];text+='| '+' | '.join([row['model'],row['structure'],fmt(z.get('max_H_difference_eV')),fmt(abs(z['energy_difference_eV']) if 'energy_difference_eV' in z else None),'PASS' if k and k['passed'] else 'FAIL/尚未完成'])+' |\n'
 text+='\n冻结场/能量/电子数方法复用来源与原保护文件见control/sha256-before.json、sha256-after.json；每任务也独立核验实际读取文件。小体系无SOC全局不变性、固定填充一阶密度导数及块闭合见method-checks.json。\n\n'
 text+=f'保护核验：旧输入与模型SHA256 {"一致" if not changes else "存在变化，见清单"}；实验新增 {usage/2**30:.4f} GiB（上限10 GiB）；本次核验快照/share可用 {free.free/2**30:.2f} GiB。原始中间H仅节点本地，完成任务在统计及hash核验后删除，路径/大小/SHA256永久保留于各run/receipt.json；未完成任务不宣称已清理。HANDOFF未修改。旧纳米管实验派生文件曾因导入冲突被误写；5份PDF及旧sha256-after.json已按历史SHA256精确恢复，5张PNG与3份CSV也与历史哈希一致。bands.csv无历史完整哈希，已核对旧行数/样本，未宣称其完整字节校验。详见control/import-side-effect-incident.json。\n'
 if not done:text+='\n未完成项明确保留NA；completion.json的done=false，不把已提交或已完成pilot当作全实验完成。\n'
 text+='\n执行偏差：一次泛名aggregate导入误命中旧纳米管脚本。已改用唯一模块名并验证导入路径；5份PDF及旧SHA清单已逐字节恢复，PNG与可核对CSV保持历史SHA，较大的bands.csv缺少历史完整SHA但行数/样本一致。旧report/completion、原始数据与checkpoint未被改写。恢复证据与剩余校验局限见control/import-side-effect-incident.json。\n'
 (E/'report.md').write_text(text)
 save(E/'completion.json',dict(checked_at=checked_at,done=done,scientific_complete=scientific_complete,execution_constraints_satisfied=not (C/'import-side-effect-incident.json').exists(),status='complete' if done else 'scientific_complete_with_execution_deviation' if scientific_complete else status,pilot_gate=gate,local_models_completed=sum(r['complete'] for r in locals_),DFT_models_completed=sum(r['complete'] and r.get('included',False) for r in dfts),source_hashes_unchanged=not changes,share_added_bytes=usage,share_limit_bytes=10*2**30,share_free_bytes=free.free,training=False,new_DFT=False,device='cpu',float_type='fp64',batch_size=1,report=str(E/'report.md'),coordinator_manifest=str(C/'amended-coordinator-submission.json'),predeclared_amendment=str(C/'predeclared-amendment.json'),pair_sampling=str(C/'pair-sampling.json'),DFT_models_planned=4,pair_stage_decision=str(C/'pair-stage-decision.json'),pilot_manifest=str(C/'pilot-submission.json'),global_correction_manifest=str(C/'global-correction-submission.json'),execution_deviations=['legacy_derived_figures_and_CSVs_rewritten_by_import_side_effect'],incident=str(C/'import-side-effect-incident.json')))
 return done
if __name__=='__main__':finish(sys.argv[1] if len(sys.argv)>1 else 'incomplete')
