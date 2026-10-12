from tasklib import *
def write_report(closure,windows,onsite,paired):
 wanted={m['id'] for m in load(E/'models.json')};cc=[r for r in closure if r['model'] in wanted];ww=[r for r in windows if r['model'] in wanted];usable=all(r['usable_0p8_to_1p2'] for r in cc);stable=all(r['CI95_high']<1 for r in ww if 'short' not in r['model']);pp=[r for r in paired if r['model'] in wanted];rank=sorted(pp,key=lambda r:-abs(r['new_value']))
 semicore=[r for r in pp if r['bin']=='Ni_onsite_semicore_touch'];semi_change=np.median([abs(r['new_value'])/max(abs(r['old_value']),1e-30) for r in semicore]);major=sorted({r['bin'] for r in pp},key=lambda k:-sum(abs(r['new_value']) for r in pp if r['bin']==k))[:3]
 onsite_sentence=f'新位置分箱里绝对值最大的三项是 {", ".join(major)}；Ni semicore 贡献绝对值的新/旧中位数为 {semi_change:.3f}。'
 text=[('修正后，七个模型的一阶近似都通过了 0.8–1.2 的闭合门槛。' if usable else '修正后，仍有模型的一阶近似没通过 0.8–1.2 的闭合门槛；这些模型不能靠一阶分箱硬解释真实误差，还需要检查二阶项和窗口边界混合。'),(onsite_sentence if usable else '闭合未通过的模型只能把分箱当诊断，不能确认真实 J 误差主要来自哪里。'+onsite_sentence),('所有 long 模型在七个窗口下的区间都低于 1，“模型 J 偏小”是稳定结论。' if stable else '至少一个 long 模型/窗口的区间没有完全低于 1；“模型 J 偏小”尚不能视为跨窗口稳定结论。'),'', '所有数值沿用原始 Hamiltonian 能量单位；分箱贡献带符号。DFT 的 J13 为负；比值低于 1 指 |J| 偏小，正误差贡献让 J 向零移动，负贡献让 J 更负。置信区间按结构配对 bootstrap（2000 次），每次重拟合 Huber；所有分箱共享总一阶误差的 Huber 权重。','']
 gaps=load(E/'boundary-gap-summary.json');text+=['## 窗口边界能隙','']
 for k,v in gaps.items():text.append(f"- {k}: 最小 {v['minimum']:.6g}；分位数 {v['quantiles']}；小于 1e-5 的 k 点共 {v['near_degenerate_count']} 个。")
 text+=['','近简并的结构列在 near-degenerate-boundaries.csv。边界能隙小会放大二阶项；边界恰好简并时，固定排序窗口可能不可微，不能把单个投影当成可靠的一阶导数。','', '## 数值验证','']
 tests=list(csv.DictReader((E/'numerical-validation-realspace.csv').open()));amps=np.array([float(t['amplitude']) for t in tests]);errs=np.array([float(t['abs_remainder']) for t in tests]);slope=float(np.polyfit(np.log(amps[:3]),np.log(np.maximum(errs[:3],1e-30)),1)[0]);text.append(f'固定一个结构、16 个 k 点平均，对实空间原子对块加同一个随机厄米扰动（反向边取共轭转置），直接收缩保存的新敏感度，取五个幅度；前三个幅度的余项 log-log 斜率 {slope:.3f}（二阶应约为 2）。最小幅度的舍入误差需单独看。')
 text+=['','|幅度|精确变化|一阶变化|余项|余项/幅度²|','|---|---|---|---|---|']
 for t in tests:text.append('|'+ '|'.join(f"{float(t[k]):.8g}" for k in ['amplitude','exact_energy_change','first_order_change','remainder','remainder_over_amplitude_squared'])+'|')
 text+=['','## 闭合','', '|模型|新一阶/精确误差|95% 区间|旧一阶/精确误差|可用|','|---|---|---|---|---|']
 for r in cc:text.append(f"|{r['model']}|{r['linear_over_exact']:.4f}|[{r['CI95_low']:.4f}, {r['CI95_high']:.4f}]|{r['old_linear_over_exact']:.4f}|{r['usable_0p8_to_1p2']}|")
 text+=['','## 分箱和上一轮对比','','旧窗口的数值用本次同一套推理输出再乘旧敏感度，避免重推理差异混入比较。位置分箱全表在 position-old-new-comparison.csv；轨道和自旋新分箱在 bin-J13-contributions.csv，逐项新旧比较（位置、轨道、自旋）在 all-bin-old-new-comparison.csv；旧表位置保持只读。闭合失败的行仅供诊断。','', '|模型|分箱|新贡献|95% 区间|旧贡献|新−旧|','|---|---|---|---|---|---|']
 for m in load(E/'models.json'):
  rows=[r for r in pp if r['model']==m['id']];top=sorted(rows,key=lambda r:-abs(r['new_value']))[:5];selected=[r for r in rows if r['bin'] in ['Br_onsite','Ni_onsite_semicore_touch','Ni_onsite_valence']];selected+= [r for r in top if r not in selected]
  for r in selected:text.append(f"|{r['model']}|{r['bin']}|{r['new_value']:.6g}|[{r['new_CI95_low']:.6g}, {r['new_CI95_high']:.6g}]|{r['old_value']:.6g}|{r['new_minus_old']:.6g}|")
 text+=['','各模型 Br 与总 Ni onsite 的相对大小（带符号贡献仍以上表为准）：','']
 for m in load(E/'models.json'):
  r={p['bin']:p for p in pp if p['model']==m['id']};br=r['Br_onsite'];ni=r['Ni_onsite_semicore_touch']['new_value']+r['Ni_onsite_valence']['new_value'];oni=r['Ni_onsite_semicore_touch']['old_value']+r['Ni_onsite_valence']['old_value'];text.append(f"- {m['id']}: |Br|/|Ni| 从 {abs(br['old_value'])/max(abs(oni),1e-30):.3f} 变为 {abs(br['new_value'])/max(abs(ni),1e-30):.3f}；Ni semicore 从 {r['Ni_onsite_semicore_touch']['old_value']:.6g} 变为 {r['Ni_onsite_semicore_touch']['new_value']:.6g}。")
 text+=['','## 各窗口精确 J 比值','','|模型|窗口|模型/DFT|95% 区间|','|---|---|---|---|']
 for r in ww:text.append(f"|{r['model']}|{r['window']}|{r['ratio']:.4f}|[{r['CI95_low']:.4f}, {r['CI95_high']:.4f}]|")
 if not stable:text+=['','物理上更明确的候选：按 Ni d 投影权重选带或定义平滑投影权重的交换响应（要报告投影规则和混合带）；或者直接用总能量随磁方向变化的交换参数。总能量方案还需处理自洽、双计数和非 Heisenberg 项，不能把单粒子本征值和当成总能量。']
 text+=['','## 轨迹 onsite gap','','seed43/44 的新值、旧同推理值、旧 trajectory-report 原值及差值在 trajectory-onsite-gap-comparison.csv（完整汇总各 11 个 checkpoint）；semicore 和 valence 分开。旧 J13 比值由本征值精确得到，不受敏感度修正影响。','', '## 两倍长附加任务','']
 sub=load(E/'submission.json');d=sub['jobs']['double_long'];text.append(f"CPU 作业 {d['job_id']}，依赖 {d['dependency']}，只读 19002 生成的 checkpoint 清单；输出 double-long/。原 19004–19014 链不改动。提交空间估算 {sub['estimated_persistent_GiB']:.3f} GiB。")
 text+=['','## 保护校验','','preservation-check.json 保存开始和结束 SHA256；推理每点的 receipt.json 也包含源 checkpoint 哈希和节点本地原始输出清理回执。所有新持久文件只在本实验目录。']
 if os.environ.get('J_ERROR_MAIN_ONLY')=='1':text+=['','运行状态：七模型分析已完成；seed43/44 的另外 20 个轨迹点仍在计算，11-checkpoint 对比尚未齐全，待 19448 写入最终版本。']
 (E/'results.md').write_text('\n'.join(text)+'\n')
