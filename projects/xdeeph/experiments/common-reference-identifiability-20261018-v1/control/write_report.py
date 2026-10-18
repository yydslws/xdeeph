from ref_tasklib import *
import csv,shutil

def read(name):return list(csv.DictReader((E/name).open()))
def fmt(r,key,pct=False):
 if r[key]=='':return '缺失'
 factor=100 if pct else 1;digits=2 if pct else 4
 return f"{float(r[key])*factor:.{digits}f} [{float(r[key+'_low'])*factor:.{digits}f}, {float(r[key+'_high'])*factor:.{digits}f}]"+('%' if pct else '')
def table(headers,rows):return '| '+' | '.join(headers)+' |\n|'+'|'.join(['---']*len(headers))+'|\n'+''.join('| '+' | '.join(map(str,row))+' |\n' for row in rows)
# Keep the task's scheduler logs with its permanent execution record.
logdir=C/'execution-logs';logdir.mkdir(exist_ok=True)
for log in Path('/share/lws/slurm').glob('common-ref-*'):
 if log.is_file():shutil.copy2(log,logdir/log.name)
save(C/'execution-log-manifest.json',{str(log):log.stat().st_size for log in Path('/share/lws/slurm').glob('common-ref-*') if log.is_file()})
main=read('main-table.csv');res=read('Ni-selective.csv');cv=read('ridge-CV.csv');drift=read('DFT-drift.csv');supp=read('deep-band-supplement.csv');jud=json.loads((E/'judgments.json').read_text())
methods={'full':'全矩阵（旧audit对照）','Br_onsite':'(a) 全部Br onsite','hopping':'(b) 全部hopping','Br_s':'(c) Br s onsite','deep_bands_1_108':'(c) 1–108带均值'}
short={'NiBr2-G96-long':'G96 seed42','NiBr2-G96-long-seed43':'G96 seed43','NiBr2-G96-long-seed44':'G96 seed44','NiBr2-G160-long':'G160','NiBr2-B16-long':'B16','NiBr2-B20-long':'B20'}
ind=[r for r in main if r['model'] in ['NiBr2-G96-long','NiBr2-G96-long-seed43'] and r['method']!='full' and r['status']=='available'];lo=min(float(r['fraction']) for r in ind);hi=max(float(r['fraction']) for r in ind)
sig=[r for r in drift if r['reference']=='Br_s' and r['CI_excludes_zero']=='True']
first='独立参考没有给出一致可识别的共同份额：G96 seed42/43的hopping参考仅扣除0.70%–1.70%，Br onsite为37.27%–63.32%，Br s为26.93%–63.80%，按预设只能报告区间，不能确认audit的约40%是共同参考偏差。'
second='DFT的Br s与1–108带参考均显著随磁构型漂移，按它们对齐会将DFT J从−0.09417变为−0.04635或+0.05941；原带和DFT J对参考明显敏感，但尚不能唯一归因于势零点错误。'
text=first+'\n\n'+second+'\n\n'
text+='日期：2026-10-18。预声明见[control/predeclared.md](control/predeclared.md)。这是原300训练结构的oracle归因，不是held-out校正或真实总能量交换的验证。全矩阵对照六模型齐备；seed44的(c)复用保存深带均值，seed42/43的(c)使用Br s；授权新增推理仅G96 seed42/43，其他四模型不扩大推理范围。\n\n'
text+='## 四种参考 × 六模型主表\n\n'
text+='扣除份额分母为原总一阶δJ，采用其共享Huber权重，保留负值和大于100%的抵消项；J/DFT是保存精确价带和减180c_s后独立重拟合，DFT分母仍用原始DFT。方括号为2000次结构配对bootstrap的95%百分位区间。缺失项不能估计区间。\n\n'
text+=table(['模型','c_s估计','扣除的一阶误差份额 [95%]','扣除后J/DFT [95%]'],[(short[r['model']],methods[r['method']],fmt(r,'fraction',True),fmt(r,'J_DFT')) for r in main])
text+='\n## c_s与全矩阵参考的一致性\n\nPearson相关跨300结构计算；斜率是独立c_s作为因变量、全矩阵c_s作为自变量的带截距OLS，均为点估计。这里的“独立”指不使用Ni d onsite来拟合参考，并非三个估计在统计上独立；相关不表示共同误差来源已被因果识别。\n\n'
text+=table(['模型','参考','相关r','斜率'],[(short[r['model']],methods[r['method']],f"{float(r['c_correlation']):.4f}",f"{float(r['c_slope']):.4f}") for r in main if r['status']=='available'])
text+='\n按预设阈值对点估计逐模型判读（未另加95%区间越阈条件）：\n\n'+table(['模型','独立参考数量','判读'],[(short[j['model']],j['independent_available'],j['judgment']) for j in jud])
text+='\n两个seed都既不满足三估计均≥30%，也不满足均<10%，因此两种强判读都不成立。hopping扣除份额的95%上限仅2.86%（seed42）和1.26%（seed43），与onsite参考差异明显；这些结果不支持把约四成统一解释为对所有块一致的c_s S偏差，也不能据此把所有差额判给Ni d。\n\n'
text+='\n还需要限定“40%是上界”的说法：全矩阵Frobenius投影只在该矩阵范数下最优，J是另一个带符号回归泛函；38%–46%并非任意独立参考扣除J份额的数学上界。因此Br onsite/Br s得到63%–64%不违反投影恒等式，也不单独证明有这么多纯参考偏差。\n\n'
text+='\n## DFT自身的内部参考漂移\n\n(a)和(c)分别以全部Br onsite、Br s的自旋对角两份S为投影方向，(b)以全部非onsite有向块为方向；均用Re〈S,δH〉/〈S,S〉，没有用I替代S。(c)的Br s采用原基组空间轨道0–2（三套径向s）完整子块，不包含Br p或Ni d。DFT的同一参考取Re〈S_Brs,H_DFT,Brs〉/〈S_Brs,S_Brs〉。\n\n'
text+='DFT回归包括截距、shell1/3与shell2平均方向余弦两个原J特征；表中是多变量OLS斜率及结构bootstrap 95%区间，另列原Huber斜率作为敏感性检查。能量单位沿用旧数据原生单位，不能无证据重新命名为meV。\n\n'
text+=table(['参考','磁构型特征','OLS斜率 [95%]','Huber斜率','95%排除0'],[(r['reference'],r['feature'],f"{float(r['OLS_slope']):.8g} [{float(r['CI95_low']):.8g}, {float(r['CI95_high']):.8g}]",f"{float(r['Huber_slope']):.8g}",r['CI_excludes_zero']) for r in drift])
for method in ['Br_s','deep_bands_1_108']:
 a=json.loads((E/f'DFT-{method}-J.json').read_text());text+=f"\n用{method}对DFT自身减180×参考变化，J13从{a['original_J13']:.8g} [{a['original_CI95'][0]:.8g}, {a['original_CI95'][1]:.8g}]变为{a['aligned_J13']:.8g} [{a['aligned_CI95'][0]:.8g}, {a['aligned_CI95'][1]:.8g}]。\n"
text+='\n本数据中两种深参考均未通过“磁构型几乎不敏感”的假设，而且参考响应斜率明显不同。不能把深参考对齐自动视为无物理影响的规范修正。\n\n如果把这种内部参考漂移解释为势零点，原带和口径的DFT J也包含相应参考项，模型/DFT比值不能独立于对齐口径解释；上面列出的对齐DFT J显示其数值影响。但当前缺少原始自洽势参考/总能量，不能排除真实深带响应、轨道杂化或相对能级变化；因此仅能识别“内部参考随磁构型变化”，不能直接宣称DFT有纯规范错误。\n\n'
text+='## 深带参考的只读交叉检查\n\nG96 seed43/44另有与v2价带和逐结构一致的完整300结构1–72、73–108能量和；用两者之和/108减DFT对应均值作为c_s，完全不新增求谱。它是(c)的替代定义，与Br s子块参考并列交叉检查；seed44据此补齐主表(c)，但仍缺(a)(b)，不能完成三参考联合判读。\n\n'
text+=table(['模型','深带扣除份额 [95%]','J/DFT [95%]','与全矩阵c_s相关','斜率'],[(short[r['model']],fmt(r,'fraction',True),fmt(r,'J_DFT'),f"{float(r['c_correlation']):.4f}",f"{float(r['c_slope']):.4f}") for r in supp])
text+='\nseed43改用深带均值后的一阶份额达到105.8%，也不同于Br s的63.8%；seed44深带份额为68.3%，但区间跨0。即便精确J/DFT接近1，也不能据此宣布修复了物理交换。第一阶份额冻结原总误差Huber权重，而精确J独立重拟合；大参考扣除会改变Huber权重，不能直接由份额换算精确比值。\n'
text+='\n## 扣参考后Ni d选择性残差\n\n扣三种独立参考后，seed42的Ni d选择性项仍占原误差72.3%–87.8%，seed43仍占36.9%–64.3%；固定ridge的R²仅0.039–0.052，没有显示扣参考后变得容易预测。Ni d只取原逐原子spin-scalar标量系数a_i，残差为a_i−c_s；通过原DFT价带敏感度收缩，沿用总误差共享权重。下表份额以原总一阶δJ为分母，因此可与主表相加比较；选择性项可因其他项抵消而超过剩余总误差。原完整Ni d内部对角分裂/非对角误差不在本节新增归因范围。\n\n'
text+=table(['模型','独立参考','Ni d残差J份额 [95%]','占扣参考后总残差'],[(short[r['model']],methods[r['method']],f"{100*float(r['fraction_of_original']):.2f} [{100*float(r['fraction_low']):.2f}, {100*float(r['fraction_high']):.2f}]%",f"{100*float(r['fraction_of_remaining']):.2f}%") for r in res if r['method']!='full'])
text+='\nCV只复用v1保存的161维特征，使用原结构GroupKFold五折，折内特征/目标标准化，固定v1已选Ni_d ridge alpha；没有新超参数搜索或新特征。标签为DFT−model+c_s，原预测H特征保持不变；c_s使用该结构DFT，仅为oracle标签诊断。OOF R²区间对固定OOF预测按结构bootstrap，未在bootstrap中重拟合，不应当作学习流程全不确定性。旧0.060–0.188是v1 full跨算法选择的嵌套CV范围，不是ridge范围。\n\n'
text+=table(['模型','独立参考','残差ridge OOF R² [95%]','原标签同协议ridge R²','v1嵌套ridge R²','v1 full R²','固定alpha'],[(short[r['model']],methods[r['method']],f"{float(r['residual_ridge_R2']):.4f} [{float(r['R2_low']):.4f}, {float(r['R2_high']):.4f}]",f"{float(r['raw_fixed_ridge_R2']):.4f}",f"{float(r['v1_nested_ridge_R2']):.4f}",f"{float(r['v1_nested_full_R2']):.4f}",r['fixed_v1_alpha']) for r in cv if r['method']!='full'])
text+='\n## 覆盖、复核与资源\n\n旧audit和v2保存了总误差、能量、Ni d/Br p小块，但没有全部Br onsite或hopping的S投影分子，绝对误差统计与敏感度收缩不能恢复这一量。G160/B16/B20的现成完整能谱仅120个旧population结构，不是本任务300训练结构；不得偷换样本或补成完整表。G96 seed44另有深带替代参考，但不具备全部三参考，仍不能完成阈值裁决。候选NiBr2-existing-G96-epoch661保存谱与目标seed42的v2价带和逐结构最大差0.101934、差值标准差0.0271084，不能作为该目标的深带参考，已排除；不是可以忽略的统一常数差。来源兼容性明细见control/spectral-compatibility.json。\n\n'
for name in ['NiBr2-G96-long','NiBr2-G96-long-seed43']:
 a=json.loads((E/'pilot'/name/'comparison.json').read_text());text+=f"{short[name]}：20训练结构pilot的J与v2同子集差{a['J_absolute_difference']:.3g}，通过1e−8门槛；逐结构价带能量亦要求差≤1e−8。随后CPU/fp64/bs=1处理原300训练结构，全部一阶总误差与保存值差<1e−8、全矩阵c_s差<1e−10。\n\n"
text+='六模型全矩阵对照重新计算，与audit份额及精确比值均在1e−8内一致，见audit-reproduction.csv。源数据读取前SHA256和结束复核见control/*sha256.before.json、*.after.json及推理receipt；只读旧数据，不改HANDOFF。中间H只在本任务独占节点本地scratch产生，统计验证后已删除，清单在receipt.raw；不存在/share原始H副本。\n\n'
size=sum(p.stat().st_size for p in E.rglob('*') if p.is_file());free=shutil.disk_usage('/share').free
text+=f"本目录结束前大小{size/2**20:.2f} MiB，新增预算5 GiB；/share剩余{free/2**30:.2f} GiB。统计不确定性不包含J窗口、DFT能量定义和参考选择的系统误差。\n"
(E/'report.md').write_text(text)
# End verification of every source recorded by every phase, including checkpoints.
combined={}
for p in C.glob('*sha256.before.json'):
 for k,v in json.loads(p.read_text()).items():
  if k in combined:assert combined[k]==v
  combined[k]=v
for phase in ['pilot','full']:
 for p in (E/phase).glob('*/receipt.json'):
  receipt=json.loads(p.read_text());assert receipt['status']=='done' and receipt['scratch_deleted'];combined.update({k:v for k,v in receipt['source_hashes'].items() if not k.startswith(receipt['scratch']+'/')})
after={p:sha(p) for p in combined};assert after==combined
save(C/'final-source-verification.json',dict(all_unchanged=True,source_files=len(combined),before=combined,after=after))
size=sum(p.stat().st_size for p in E.rglob('*') if p.is_file());external_log_bytes=sum(p.stat().st_size for p in Path('/share/lws/slurm').glob('common-ref-*') if p.is_file());assert size+external_log_bytes<5*2**30
outputs={str(p.relative_to(E)):sha(p) for p in E.glob('*') if p.is_file() and p.name!='completion.json'}
save(E/'completion.json',dict(analysis_done=True,requested_six_model_matrix_complete=False,status='completed_with_explicit_source_coverage_limits',models_total=6,models_with_all_independent_references=2,main_table_rows=24,main_table_available_rows=len([r for r in main if r['status']=='available']),missing_rows=len([r for r in main if r['status']!='available']),reason='Other four models lack complete independent references (seed44 has saved deep-band alternative); reinference authorization limited to G96 seed42/43.',inference_models=['NiBr2-G96-long','NiBr2-G96-long-seed43'],training=False,Hamiltonian_training=False,statistical_fixed_ridge_CV_fit=True,DFT=False,hyperparameter_search=False,new_features=False,HANDOFF_modified=False,old_results_modified=False,all_source_SHA256_unchanged=True,source_files=len(combined),bootstrap_replicates=2000,share_added_bytes=size+external_log_bytes,experiment_bytes=size,external_log_bytes=external_log_bytes,share_limit_bytes=5*2**30,share_free_bytes=shutil.disk_usage('/share').free,raw_H_scratch_deleted=True,outputs_sha256=outputs))
print(first,second,flush=True)
