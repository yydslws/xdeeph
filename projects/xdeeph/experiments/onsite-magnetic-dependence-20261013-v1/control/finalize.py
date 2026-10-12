import os
os.environ.update(PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import json,csv,hashlib,sys
from pathlib import Path
import numpy as np
R=Path('/share/lws/projects/xdeeph');E=R/'experiments/onsite-magnetic-dependence-20261013-v1';O=R/'experiments/ni3d-onsite-shift-20261012-v1'
def read(name):return list(csv.DictReader((E/name).open()))
def table(rows,cols):return '|'+ '|'.join(c[1] for c in cols)+'|\n|'+ '|'.join('---' for c in cols)+'|\n'+'\n'.join('|'+ '|'.join(str(r[c[0]]) for c in cols)+'|' for r in rows)+'\n'
def writecsv(name,rows):
 with (E/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
amp=[r for r in read('DFT-amplitude.csv') if r['atom']=='pooled'];sl=[r for r in read('model-slopes.csv') if r['atom']=='pooled'];rs=[r for r in read('regression-R2.csv') if r['target']=='DFT'];best=json.loads((E/'selected-descriptors.json').read_text())['best_by_DFT_crossfit_R2'];cs=[r for r in read('regression-coefficients.csv') if r['combination']==best[r['element']]];js=read('first-order-contributions.csv')
# Retain actual common Huber weights and site intercepts for independent audit.
sys.path.insert(0,str(O/'control'));import onsite_lib as old
M=R/'results/summaries/basis-seeds-followup-20261010-v1/mechanism';ref=np.load(M/'reference.npz');x=ref['X'];ids=list(map(str,ref['structures']));models=json.loads((O/'models.json').read_text());weights=[]
for m in models:
 total=np.load(O/'retry2/models'/m['id']/'statistics.npz')['total'];b,a,info=old.regress(x,total[:,None],huber=True);res=total-x@b[0,:,0]-a[0,0];w=np.minimum(1,old.DELTA*info['scale'][0][0]/np.maximum(abs(res),1e-30))
 for sid,wi in zip(ids,w):weights.append(dict(model=m['id'],structure=sid,common_Huber_weight=float(wi)))
writecsv('shared-Huber-weights.csv',weights)
z=np.load(E/'energy-levels-descriptors.npz');inter=[]
for el in ['Ni','Br']:
 f=z[el+'_features'];y=z[el+'_levels'];b=np.array([float(r['coefficient']) for r in cs if r['element']==el and r['target']=='DFT'])
 if el=='Ni':f=np.stack([(f[:,:,0]+f[:,:,2])/2,f[:,:,1],(f[:,:,3]+f[:,:,5])/2,f[:,:,4]],-1)
 for ti,target in enumerate(['DFT']+[m['id'] for m in models]):
  bb=np.array([float(r['coefficient']) for r in cs if r['element']==el and r['target']==target]);aa=y[:,:,ti].mean(0)-f.mean(0)@bb
  for ai,aa0 in enumerate(aa):inter.append(dict(element=el,atom=ai if el=='Ni' else ai+9,target=target,combination=best[el],site_intercept=float(aa0)))
writecsv('site-intercepts.csv',inter)
text='DFT 的 Ni d 能级波动标准差约0.00529，Br p约0.00187（均为原生H单位）；Ni主要随第1+3层磁夹角变化，第2层较小，Br成键Ni指标只能解释约38%的变化。模型学到的总变化斜率：Ni约0.63–0.74，Br short约0.38、long约0.87–0.92；G96长训练有改善。可是这些简单描述量只解释约−7.5%到7.6%的总一阶J误差，不能解释大部分，剩余依赖更复杂。当前没有查到可指定这些onsite块权重的公开配置；完整子空间标签缩放、预测后反缩放在对称性上可行，但不是保证有效的原参数化加权训练。\n\n'
# Actual Br amplitude is substituted from calculation.
text=text.replace('0.00187',f"{float(amp[1]['std_site_centered']):.6g}")
text+='300个训练结构；CPU只读分析，无推理、无本征值重解、无训练。L=Re<S,h0>/<S,S>，h0为两自旋对角块平均。Ni用5×5 Sdd对应完整10×10自旋d块；Br用含两径向p交叉的6×6 Spp对应完整12×12自旋p块。所有数值沿用v2原生H/J单位，不擅自标成eV。结构均分150/150交叉验证，seed=20261013；每位点独立常数项，磁系数在同元素所有位点间共享。系数、斜率、相关和波动区间为2000次结构bootstrap，结构内原子一起抽样；各原子斜率完整见model-slopes.csv。\n\n'
text+='几何核验：300结构位置和晶格差<1e-10 Å。Ni前三层距离约3.701、6.411、7.403 Å，每层6个周期像；第2层6像只对应2个独立Ni。第1+3层合并12像，按6+6加权平均；因3×3周期磁构型，两层描述量完全相同，不能判断究竟哪一层，只有合并系数可识别。严格每对最小像只有两层，已按用户补充采用物理周期像。Br每原子成键3个Ni像，pair_cos是3个Ni对的平均，sum_norm是3单位磁矩和的模长；sum_norm²=3+6pair_cos，二者不是独立磁信息，只提供非线性函数形状。详细像与距离在shell-definitions.json。\n\n'
text+='DFT回归：\n\n'
rr=[]
for r in rs:rr.append({'element':r['element'],'combination':r['combination'],'CV':f"{float(r['R2_crossfit']):.6f}",'fit':f"{float(r['R2_in_sample']):.6f}"})
text+=table(rr,[('element','元素'),('combination','描述量组合'),('CV','交叉验证R²'),('fit','全样本R²')]);text+='\nNi四种组合严格保留；1+2与1+2+3等价不是“第3层无效”，而是不可分辨。最佳为加平方项，但相对1+2只提升0.0021，没有大幅提升。Br没有虚构远层，分别比较成键pair、sum、二者组合，最高选pair+sum（只比pair高0.00012，不认为有明确增益）。\n\n'
text+=table([dict(element=r['element'],std=f"{float(r['std_site_centered']):.6g}",ci=f"[{float(r['CI95_low']):.6g}, {float(r['CI95_high']):.6g}]") for r in amp],[('element','元素'),('std','去位点均值后的标准差'),('ci','95%区间')])
text+='\n最佳描述量的DFT系数（Ni1+3定义为12像平均的系数，不是每层各分一半；正号表示磁矩更平行时L更高）：\n\n'
text+=table([dict(element=r['element'],term=r['term'],coef=f"{float(r['coefficient']):.6g}",ci=f"[{float(r['CI95_low']):.6g},{float(r['CI95_high']):.6g}]") for r in cs if r['target']=='DFT'],[('element','元素'),('term','描述量'),('coef','DFT系数'),('ci','95%区间')])
text+='\n模型对DFT的斜率（先逐位点去均值，合并位点计算；1为变化全学到，0为没学到；不能把这一数值当成回归R²）：\n\n'
rr=[]
for m in models:
 a=[r for r in sl if r['model']==m['id']];rr.append(dict(model=m['id'].removeprefix('NiBr2-'),**{r['element']:f"{float(r['slope']):.3f} [{float(r['slope_CI95_low']):.3f},{float(r['slope_CI95_high']):.3f}]" for r in a},**{r['element']+'_rho':f"{float(r['Pearson']):.3f}" for r in a}))
text+=table(rr,[('model','模型'),('Ni','Ni斜率[95%区间]'),('Ni_rho','Ni相关'),('Br','Br斜率[95%区间]'),('Br_rho','Br相关')])
text+='\nshort/long只对同basis、同seed的G96做配对预算比较；Ni斜率增加0.062，Br增加0.538，两者配对区间均排除0（short-long-slope-difference.csv）。不同basis/seed只做描述比较。\n\n每一项学到的比例（模型系数/DFT系数；区间与DFT系数显著性在regression-coefficients.csv，接近0的DFT系数或强相关项的比例可能不稳，不用它归因）：\n\n'
terms=[('Ni',t) for t in ['cos1_plus3','cos2','cos1_plus3_sq','cos2_sq']]+[('Br',t) for t in ['bonded_pair_cos','bonded_sum_norm']];rr=[]
for m in models:
 row={'model':m['id'].removeprefix('NiBr2-')}
 for el,t in terms:row[el+t]=f"{float(next(r['learned_fraction'] for r in cs if r['element']==el and r['term']==t and r['target']==m['id'])):.3f}"
 rr.append(row)
text+=table(rr,[('model','模型')]+[(el+t,el+' '+t) for el,t in terms]);text+='\n主要线性Ni1+3项已学到接近全部，这与总变化Ni只学到约七成不矛盾：欠缺主要不落在这几个简单项里。Br pair与sum强相关，不把二者系数比当成两个独立机制的学会程度。\n\n'
text+='J13一阶核对与判读：敏感度按原代码直接sum(Re[sensitivity·deltaH])收缩，无复共轭替换；总误差Huber权重使用原onsite_lib.contribution，和v2一致。Ni减模型级全局c后的平移贡献复现上一轮，最大差<1.4e-15；逐结构能量收缩差<9e-14。全局常数只用于核对，不扣逐结构全局漂移。下面全部Ni+Br能级误差使用原L差，解释部分包含拟合位点常数（其敏感度随结构变，不能偷偷删掉）；同时给出全样本投影和另一半结构拟合的交叉修正。\n\n'
rr=[]
for m in models:
 def get(c):return next(r for r in js if r['model']==m['id'] and r['component']=='Ni+Br_'+c)
 a=get('all');b=get('explained_crossfit');c=get('residual_crossfit');d=get('explained_in_sample');rr.append(dict(model=m['id'].removeprefix('NiBr2-'),all=f"{float(a['J13_contribution']):.6g}",cv=f"{float(b['J13_contribution']):.6g}",res=f"{float(c['J13_contribution']):.6g}",pct=f"{float(b['fraction_of_total_first_order'])*100:.2f}%",inpct=f"{float(d['fraction_of_total_first_order'])*100:.2f}%",actualpct=f"{float(b['fraction_of_actual_error'])*100:.2f}%"))
text+=table(rr,[('model','模型'),('all','全部能级J误差'),('cv','描述量交叉修正'),('res','剩余能级贡献'),('pct','占总一阶误差'),('inpct','全样本解释比例'),('actualpct','占实际基线J误差')])
text+='\n比例是有符号J误差之比，负数表示修正反而扩大原误差；超过100%表示其他块抵消，不能截断成100%。全部能级误差对long的一阶贡献约为总误差95%–106%，但可描述部分仅−7.5%到7.6%；不能支持“主要缺近邻夹角依赖”。这几个描述量虽解释不少DFT的L方差，却没有捕捉决定J误差的剩余相关性。Ni残差仍很大，也可能与更复杂非线性、多原子环境、绝对磁方向/自旋轨道耦合、结构整体磁关联及磁矩大小变化有关，本轮未区分这些候选原因。训练几何固定不等于磁矩模长固定；描述量按单位方向，未使用模长。\n\n'
text+='一阶不是重新解本征值；Ni+Br标量L修正也不是换全部onsite块，尤其short仍有Br非标量/其他块误差，不能和上轮整块替换等同。first-order-contributions.csv保存Ni、Br分项、95%区间、总一阶和实际误差两个分母、预计修正后J比值。J区间条件于本次固定描述量投影和crossfit划分；bootstrap重新计算总误差Huber权重，但不重选描述量/重拟合能级模型，不包括训练不确定性。回归系数本身的区间每次结构bootstrap均重新拟合。\n\n'
text+='训练加权检查与方案见training-weighting-check.md：枚举有weighted_mae等名称，未找到可指定这些块的配置映射，加密实现限制了内部核验。方案为复制完整训练图、完整旋转子空间标签乘正数w、推理预测反除w，保留overlap/图元数据/split，必须batch_size=1；建议从w=2试起。原G96 long单GPU训练11.30小时，同配置同硬件fp32新long粗估11–14 GPU小时，fp64不沿用此估算。本轮只写方案，没有改DeepH、标签、checkpoint或提交训练。\n\n'
# Final read-only preservation pass.
pres=json.loads((E/'preservation-check.json').read_text())
for p,d in pres['files'].items():
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for chunk in iter(lambda:f.read(8*2**20),b''):h.update(chunk)
 d['end_sha256']=h.hexdigest();d['unchanged']=d['start_sha256']==d['end_sha256']
pres['all_unchanged']=all(d['unchanged'] for d in pres['files'].values());pres['phase']='end';assert pres['all_unchanged'];(E/'preservation-check.json').write_text(json.dumps(pres,indent=2)+'\n')
text+=f"保存核对：{len(pres['files'])}个原文件开始/结束SHA256全部一致，包括HANDOFF、2100份小块、两个输入图、v2结果与统计；新文件仅在本实验目录。没有修改HANDOFF、原有实验、checkpoint或正在运行/排队作业。图为DFT-model-level-scatter.png与shell-coefficients.png；代码、日志、抽样索引均保留。\n"
(E/'results.md').write_text(text);print(text)
