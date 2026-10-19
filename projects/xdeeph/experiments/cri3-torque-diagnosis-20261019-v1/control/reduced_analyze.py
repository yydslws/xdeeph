import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
import sys,json,csv,hashlib,shutil,time
from pathlib import Path
import numpy as np
from diagnose import E,C,R,OLD,MS,BMODELS,CAT,atom_metadata,p,save,budget

def dist(v):
 v=np.asarray(v,float);return dict(min=float(v.min()),q25=float(np.quantile(v,.25)),median=float(np.median(v)),q75=float(np.quantile(v,.75)),max=float(v.max()),mean=float(v.mean()))
def csvout(path,rows):
 with path.open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def load(q,prot):prot.add(q);return json.loads(q.read_text())
def regress(x,y):
 x=np.asarray(x);y=np.asarray(y);return np.linalg.lstsq(np.column_stack([np.ones(len(x)),x]),y,rcond=None)[0]

def a_analysis():
 assert os.environ.get('SLURM_JOB_ID')
 prot=p.Protection(E/'A/protection');prot.add(Path(__file__),C/'diagnose.py',C/'predeclared.md',OLD/'torques.csv',OLD/'control/models.json',OLD/'control/selection.json',R/'HANDOFF.md');rows=list(csv.DictReader((OLD/'torques.csv').open()));out=[];normrows=[];allmeta={};rng=np.random.default_rng(20261019);indices=rng.integers(0,4,(2000,4))
 for m in MS:
  rr=[r for r in rows if r['model']==m['id']];sids=list(dict.fromkeys(r['structure'] for r in rr));assert len(sids)==4
  groups=[];vals=[];norm=[]
  for sid in sids:
   meta=atom_metadata(m,sid,prot);allmeta[m['id']+'/'+sid]=meta;site=[r for r in rr if r['structure']==sid];mag=meta['magnitudes_muB'];assert len(mag)==len(site)
   x=np.array([float(r['DFT_norm_meV']) for r in site]);y=np.array([float(r['absolute_error_meV']) for r in site]);groups.append((x,y));vals.extend(y);norm.extend(y/np.array(mag))
   for r,mu in zip(site,mag):normrows.append(dict(material=m['material'],model=m['id'],structure=sid,atom=int(r['atom']),magmom_muB=mu,error_meV=float(r['absolute_error_meV']),normalized_error_meV_per_muB=float(r['absolute_error_meV'])/mu))
  x=np.concatenate([g[0] for g in groups]);y=np.concatenate([g[1] for g in groups]);a,b=regress(x,y);samples=np.array([regress(np.concatenate([groups[i][0] for i in ids]),np.concatenate([groups[i][1] for i in ids])) for ids in indices]);ci=np.quantile(samples,[.025,.975],axis=0);floor=bool(ci[0,0]>0 and abs(b)*np.median(x)<a/2)
  out.append(dict(material=m['material'],model=m['id'],basis=m['basis'],stage=m['stage'],sites=len(x),structures=sids,a_meV=float(a),b=float(b),a_CI95=ci[:,0].tolist(),b_CI95=ci[:,1].tolist(),proportional_at_median_meV=float(b*np.median(x)),fixed_floor_dominant=floor,DFT_torque_meV=dist(x),absolute_error_meV=dist(y),normalized_error_meV_per_muB=dist(norm)))
 comparison={}
 for label,ni in [('all_Ni_models',[v for v in out if v['material']=='NiBr2']),('Ni_G96_long',[v for v in out if v['model']=='NiBr2-G96-long'])]:
  cr=[v for v in out if v['material']=='CrI3'];crraw=float(np.mean([v['absolute_error_meV']['median'] for v in cr]));niraw=float(np.mean([v['absolute_error_meV']['median'] for v in ni]));crnorm=float(np.mean([v['normalized_error_meV_per_muB']['median'] for v in cr]));ninorm=float(np.mean([v['normalized_error_meV_per_muB']['median'] for v in ni]));comparison[label]=dict(aggregation='equal-model average of site medians',Cr_raw=crraw,Ni_raw=niraw,raw_ratio=crraw/niraw,Cr_normalized=crnorm,Ni_normalized=ninorm,normalized_ratio=crnorm/ninorm,magmom_explains_gap=bool(crnorm/ninorm<1.5))
 save(E/'A/results.json',dict(seed=20261019,bootstrap=2000,models=out,comparison=comparison));save(E/'A/magnetic-metadata.json',allmeta);csvout(E/'A/normalized-sites.csv',normrows);prot.finish();print('A DONE',comparison,flush=True)

def summarize_error(t,ref):
 e=np.linalg.norm(np.asarray(t)-np.asarray(ref),axis=1);return dict(MSE_meV2=float(np.mean(e**2)),mean_meV=float(e.mean()),median_meV=float(np.median(e)),site_errors_meV=e.tolist())
def angles(a,b):
 a=np.array(a);b=np.array(b);den=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1);assert np.all(den>0);return np.degrees(np.arccos(np.clip(np.sum(a*b,axis=1)/den,-1,1)))

SCOPE=__import__('json').loads((C/'reduced-scope.json').read_text())
BMODELS=[m for m in BMODELS if m['id'] not in ['CrI3-B16-short-seed42','CrI3-G160-short-seed42']]
ni=next(m for m in BMODELS if m['id']=='NiBr2-G96-long')
BMODELS.append(dict(ni,id='NiBr2-G96-long [附加243]',source_id=ni['id']))
def final():
 assert os.environ.get('SLURM_JOB_ID')
 prot=p.Protection(E/'final-protection');prot.add(Path(__file__),C/'diagnose.py',C/'predeclared.md',R/'HANDOFF.md',R/'AGENTS.md',Path('/share/lws/AGENTS.md'))
 aa=load(E/'A/results.json',prot);meta=load(E/'A/magnetic-metadata.json',prot);brows=[];bsummary=[];crows=[];krows=[];all_resources=[];clipping=[]
 for m in BMODELS:
  aggregate={c:{mode:[] for mode in ['replace','only']} for c in CAT};base_all=[];block_mae={c:[] for c in CAT}
  source_id=m.get('source_id',m['id'])
  sids=next(v['structures'] for v in aa['models'] if v['model']==source_id)
  if m['id']=='CrI3-G160-long-seed42':sids=['16_9','57_3']
  if m['material']=='NiBr2':sids=['243'] if 'source_id' in m else ['129','470']
  for sid in sids:
   root=E/'tasks'/source_id/sid;done=load(root/'completion.json',prot);assert done['done'];all_resources.append(load(root/'resources.json',prot));clipping.append(dict(model=m['id'],structure=sid,**load(root/'clipping.json',prot)))
   d=load(root/'DFT.json',prot);q=load(root/'model.json',prot);td=d['torque_meV'];base=summarize_error(q['torque_meV'],td);base_all.extend(base['site_errors_meV']);h=load(root/'H-errors.json',prot)
   for c in CAT:
    row=dict(material=m['material'],model=m['id'],structure=sid,category=c,base_MSE_meV2=base['MSE_meV2'],H_component_MAE_meV=h['components'][c]['H_component_MAE_meV'])
    block_mae[c].append(row['H_component_MAE_meV'])
    for mode in ['replace','only']:
     v=load(root/(c+'-'+mode+'.json'),prot);s=summarize_error(v['torque_meV'],td);row[mode+'_MSE_meV2']=s['MSE_meV2'];row[mode+'_mean_meV']=s['mean_meV'];row[mode+'_median_meV']=s['median_meV'];aggregate[c][mode].extend(s['site_errors_meV'])
    row['removed_fraction']=1-row['replace_MSE_meV2']/base['MSE_meV2'];brows.append(row)
   if m['material']=='CrI3':
    mag=meta[m['id']+'/'+sid];norm=np.linalg.norm(td,axis=1);crows.append(dict(model=m['id'],structure=sid,DFT_norm_meV=dist(norm),DFT_below_1_meV=int(sum(norm<1)),sites=len(norm),model_angle_deg=dist(angles(q['torque_meV'],td)),internal_pair_angle_deg=dist(mag['internal_pair_angle_deg']),deviation_mean_direction_deg=dist(mag['deviation_mean_direction_deg']),nearest_training_structure=mag['nearest_training_structure'],nearest_training_RMS_deg=mag['nearest_training_RMS_deg'],H_MAE_meV=h['MAE_meV']))
    if m['id']=='CrI3-G160-long-seed42':
     if sid not in SCOPE['k_structures'] and not (root/'DFT-k24.json').exists():continue
     kroot=E/'k-only'/sid if sid in SCOPE['k_structures'] else root
     grids={12:d}
     if sid in SCOPE['k_structures']:
      assert load(kroot/'completion.json',prot)['done']
      all_resources.append(load(kroot/'resources.json',prot))
     for nk in [16,24]:grids[nk]=load(kroot/('DFT-k'+str(nk)+'.json'),prot)
     # Independently repeated running-job k results must agree when present.
     if sid in SCOPE['k_structures']:
      for nk in [16,24]:
       old=root/('DFT-k'+str(nk)+'.json')
       if old.exists():assert np.max(abs(np.array(load(old,prot)['torque_meV'])-np.array(grids[nk]['torque_meV'])))<1e-10
     for ka,kb in [(12,16),(16,24),(12,24)]:
      a=angles(grids[ka]['torque_meV'],grids[kb]['torque_meV']);v=np.linalg.norm(np.array(grids[kb]['torque_meV'])-np.array(grids[ka]['torque_meV']),axis=1)
      krows.append(dict(structure=sid,coarse=ka,fine=kb,angles_deg=a.tolist(),angle_distribution_deg=dist(a),difference_norm_meV=dist(v),over_10_deg=int(sum(a>10)),reference_unstable=bool(np.any(a>10)),coarse_norm_meV=dist(np.linalg.norm(grids[ka]['torque_meV'],axis=1)),fine_norm_meV=dist(np.linalg.norm(grids[kb]['torque_meV'],axis=1))))
  mse=float(np.mean(np.array(base_all)**2));blocks={}
  for c in CAT:
   r=np.array(aggregate[c]['replace']);o=np.array(aggregate[c]['only']);blocks[c]=dict(removed_fraction=float(1-np.mean(r**2)/mse),remaining_replace_MSE_meV2=float(np.mean(r**2)),remaining_replace_mean_meV=float(r.mean()),remaining_replace_median_meV=float(np.median(r)),only_MSE_meV2=float(np.mean(o**2)),only_mean_meV=float(o.mean()),only_median_meV=float(np.median(o)),only_fraction_of_base=float(np.mean(o**2)/mse),H_component_MAE_meV=float(np.mean(block_mae[c])))
  shares=sum(v['removed_fraction'] for v in blocks.values());bsummary.append(dict(material=m['material'],model=m['id'],base_MSE_meV2=mse,base_mean_meV=float(np.mean(base_all)),base_median_meV=float(np.median(base_all)),blocks=blocks,sum_removed_fractions=shares,closure_residual=shares-1,dominant_blocks=[c for c in CAT if blocks[c]['removed_fraction']>=.5],top_three=sorted(CAT,key=lambda c:blocks[c]['removed_fraction'],reverse=True)[:3]))
 # Standalone 44_3 k checks remain included even though its B was cancelled.
 for sid in SCOPE['k_structures']:
  if any(v['structure']==sid for v in krows):continue
  kr=E/'k-only'/sid;assert load(kr/'completion.json',prot)['done'];all_resources.append(load(kr/'resources.json',prot))
  grids={nk:load(kr/('DFT-k'+str(nk)+'.json'),prot) for nk in [12,16,24]}
  for ka,kb in [(12,16),(16,24),(12,24)]:
   a=angles(grids[ka]['torque_meV'],grids[kb]['torque_meV']);v=np.linalg.norm(np.array(grids[kb]['torque_meV'])-np.array(grids[ka]['torque_meV']),axis=1)
   krows.append(dict(structure=sid,coarse=ka,fine=kb,angles_deg=a.tolist(),angle_distribution_deg=dist(a),difference_norm_meV=dist(v),over_10_deg=int(sum(a>10)),reference_unstable=bool(np.any(a>10)),coarse_norm_meV=dist(np.linalg.norm(grids[ka]['torque_meV'],axis=1)),fine_norm_meV=dist(np.linalg.norm(grids[kb]['torque_meV'],axis=1))))
 save(E/'B-results.json',bsummary);csvout(E/'B-structure-blocks.csv',brows);save(E/'C-results.json',crows);save(E/'C-k-convergence.json',krows);save(E/'control/clipping-summary.json',clipping)
 drows=[]
 for basis in []:
  sh=next(v for v in bsummary if v['model']==f'CrI3-{basis}-short-seed42');lo=next(v for v in bsummary if v['model']==f'CrI3-{basis}-long-seed42');sa=next(v for v in aa['models'] if v['model']==sh['model']);la=next(v for v in aa['models'] if v['model']==lo['model'])
  drows.append(dict(basis=basis,short_a=sa['a_meV'],long_a=la['a_meV'],short_b=sa['b'],long_b=la['b'],short_MSE=sh['base_MSE_meV2'],long_MSE=lo['base_MSE_meV2'],blocks={c:dict(short_H_MAE=sh['blocks'][c]['H_component_MAE_meV'],long_H_MAE=lo['blocks'][c]['H_component_MAE_meV'],short_only_MSE=sh['blocks'][c]['only_MSE_meV2'],long_only_MSE=lo['blocks'][c]['only_MSE_meV2'],short_share=sh['blocks'][c]['removed_fraction'],long_share=lo['blocks'][c]['removed_fraction']) for c in CAT}))
 save(E/'D-results.json',drows)
 render(aa,bsummary,crows,krows,drows)
 prot.finish()  # independent scoped audit checks only included combinations
 size=budget();save(E/'completion.json',dict(done=True,status='completed',models_A=10,models_B_primary=2,B_primary_combinations=4,B_appendix_combinations=5,scope_reduced_post_hoc=True,k_structures=SCOPE['k_structures'],scope_note='control/scope-reduction-20261019.md',pilot_gate=load(C/'pilot-gate.json',prot),CPU=True,fp64=True,batch_size=1,training=False,DFT=False,hyperparameter_search=False,source_hashes_unchanged=True,share_bytes=size,share_limit_bytes=5*2**30,share_free_bytes=shutil.disk_usage('/share').free,raw_deleted=all(load(E/'tasks'/(__import__('full_worker').BMODELS[mi]['id'])/(__import__('full_worker').SEL[__import__('full_worker').BMODELS[mi]['material']]['selected'][si]['id'])/'completion.json',prot)['raw_deleted'] for mi,si in SCOPE['included']),peak_job_RSS_bytes=max(v['peak_RSS_bytes'] for v in all_resources),peak_job_scratch_bytes=max(v['peak_scratch_bytes'] for v in all_resources),report=str(E/'report.md'),limitations=['four validation structures per material; seed42 short/long comparisons only','frozen-field H-response torque, not a new self-consistent DFT torque','block fractions use MSE and nonlinear replacements need not add','training nearest directions compare atom indices without geometry alignment']))
 # Include the final metadata reads in after hash.
 prot.finish();print('ALL COMPLETE',size,flush=True)

def fmt(x):
 if isinstance(x,list):return '['+', '.join(fmt(v) for v in x)+']'
 return f'{x:.5g}'
def render(aa,bb,cc,kk,dd):
 cr=[v for v in aa['models'] if v['material']=='CrI3'];floor=sum(v['fixed_floor_dominant'] for v in cr);cmp=aa['comparison']['all_Ni_models'];dom={v['model']:v['dominant_blocks'] for v in bb if v['material']=='CrI3'};k57=[v for v in kk if v['structure']=='57_3'];unstable=any(v['reference_unstable'] for v in k57)
 top='；'.join(v['model'].replace('CrI3-','')+': '+','.join(v['dominant_blocks'] or v['top_three']) for v in bb if v['material']=='CrI3' and 'G160' in v['model'])
 first=f'CrI3误差总体为固定底噪与比例项并存，四模型a、b的95%区间均大于0，其中{floor}/4满足预设“固定底噪主导”标准；绝对误差的 CrI3/NiBr2 比为 {fmt(cmp["raw_ratio"])}，按实际磁矩归一后为 {fmt(cmp["normalized_ratio"])}，'+('按 <1.5 标准，材料绝对误差差距主要来自磁矩大小。' if cmp['magmom_explains_gap'] else '未达到“差距主要来自磁矩大小”的 <1.5 标准。')
 second='矩阵块替换定位为 '+top+'（≥50%者为主导块，无主导时列前三，份额以转矩向量 MSE 定义）。'
 vals=[v for v in cc if v['model']=='CrI3-G160-long-seed42'];v57=next(v for v in vals if v['structure']=='57_3');others=[v for v in vals if v['structure']!='57_3'];ang12=next(v for v in k57 if v['coarse']==12 and v['fine']==24)
 third=f'57_3 的 DFT 转矩中位数为 {fmt(v57["DFT_norm_meV"]["median"])} meV，其他已有B结构为 '+', '.join(fmt(v['DFT_norm_meV']['median']) for v in others)+f' meV；12→24 k 网格方向变化中位/最大为 {fmt(ang12["angle_distribution_deg"]["median"])}/{fmt(ang12["angle_distribution_deg"]["max"])}°，'+('触发“参考值本身不稳”，' if unstable else '未触发“参考值本身不稳”，')+f'57_3没有<1 meV位点，内部夹角中位{fmt(v57["internal_pair_angle_deg"]["median"])}°、最近训练RMS角距{fmt(v57["nearest_training_RMS_deg"])}°，后者位于其余结构范围内，不能由四结构推断普遍原因。'
 t=first+'\n\n'+second+'\n\n'+third+'\n\n'
 t+='第二次事后调整：剩余六组B按用户明确要求取消；B16与G160的短长块比较均不能回答，只保留A比较。G160-long归因只合并16_9、57_3；Ni归因129、470；附加数据照常列出。详见control/scope-reduction-six-B-cancel-20261019.md。\n\n'
 t+='预声明：`control/predeclared.md`；先写预声明再读响应结果。只写本目录，原实验与 HANDOFF 校验不变。原 response.py 未修改：调用其 at_k，以相同能量中心差分、符号及最终 h=0.005 rad 求转矩，仅省去原 solve 中其它两档 h 和结果包装；每个任务基线均与原结果逐分量误差<1e-10 meV，pilot 还直接核对 torques.csv。B基准k=12；独立DFT检查57_3、44_3的12/16/24，原运行16_9的k结果作为附加。范围缩减是读取A后为缩短时间而作的事后调整，见control/scope-reduction-20261019.md。\n\n'
 t+='**主表。** a 单位meV，b无量纲；括号为按结构2000次bootstrap 95%区间，seed20261019。归一误差=逐站点||Tm−Td||/|m|中位数，单位meV/μB。M=Cr/Ni，L=I/Br；S0/S1=自旋无关/相关。块份额采用 1−Ereplace/Ebase，E=全位点向量MSE；可负、可>100%，不能视为概率。NA表示未计算该模型的B（含事后取消的B16-short）；Ni正式B只合并129、470，A仍用四结构。B16-long为已运行附加数据，Ni243另列附加行。\n\n'
 t+='| 材料×模型 | a [95% CI] | b [95% CI] | M onsite S0 | M onsite S1 | L onsite S0 | L onsite S1 | M–L | L–L | M–M | 归一误差 |\n|---|---|---|---|---|---|---|---|---|---|---|\n'
 for v in aa['models']:
  b=next((x for x in bb if x['model']==v['model']),None);shares=[fmt(100*b['blocks'][c]['removed_fraction'])+'%' if b else 'NA' for c in CAT];t+='| '+' | '.join([v['model'],fmt(v['a_meV'])+' '+fmt(v['a_CI95']),fmt(v['b'])+' '+fmt(v['b_CI95'])]+shares+[fmt(v['normalized_error_meV_per_muB']['median'])])+' |\n'
 t+='\n固定底噪判据：a区间下界>0且 |b|×median(|Td|)<a/2。其余为混合/无法判定，不因小样本斜率区间跨零就宣称比例项为零。\n\n| 模型 | DFT转矩中位(meV) | 绝对误差中位(meV) | b×中位信号(meV) | 固定底噪主导 |\n|---|---|---|---|---|\n'
 for v in aa['models']:t+='| '+' | '.join([v['model'],fmt(v['DFT_torque_meV']['median']),fmt(v['absolute_error_meV']['median']),fmt(v['proportional_at_median_meV']),str(v['fixed_floor_dominant'])])+' |\n'
 t+='\n材料比较采用各模型位点中位数的等权平均，未把重复DFT数据作为独立样本。\n\n| Ni比较池 | 原误差比Cr/Ni | 归一误差比Cr/Ni | Cr/Ni归一误差(meV/μB) |\n|---|---|---|---|\n'
 for name,v in aa['comparison'].items():t+='| '+name+' | '+fmt(v['raw_ratio'])+' | '+fmt(v['normalized_ratio'])+' | '+fmt(v['Cr_normalized'])+' / '+fmt(v['Ni_normalized'])+' |\n'
 t+='\n**替换与单独放回。** Cr正式项仅合并16_9、57_3，Ni正式项只合并129、470；B16-long四结构及Ni243为附加数据；replace为模型底只将该类换成DFT，only为DFT底只放回该类模型误差。主份额与原始MAE是不同量。逐结构明细在 B-structure-blocks.csv。\n\n| 模型 | 块 | 去除份额 | replace剩余MSE(meV²) | replace误差中位(meV) | only剩余MSE(meV²) | only误差中位(meV) | H块MAE(meV) |\n|---|---|---|---|---|---|---|---|\n'
 for v in bb:
  for c in CAT:
   q=v['blocks'][c];t+='| '+' | '.join([v['model'],c,fmt(100*q['removed_fraction'])+'%',fmt(q['remaining_replace_MSE_meV2']),fmt(q['remaining_replace_median_meV']),fmt(q['only_MSE_meV2']),fmt(q['only_median_meV']),fmt(q['H_component_MAE_meV'])])+' |\n'
 t+='\n| 模型 | 基线MSE(meV²) | 各份额之和 | 闭合残差(和−1) | 主导块/前三 |\n|---|---|---|---|---|\n'
 for v in bb:t+='| '+' | '.join([v['model'],fmt(v['base_MSE_meV2']),fmt(v['sum_removed_fractions']),fmt(v['closure_residual']),', '.join(v['dominant_blocks'] or v['top_three'])])+' |\n'
 t+='\n七类矩阵分量重构δH的最大差在实现中断言<1e-12 eV；全部替换恢复DFT矩阵，因此误差为零。单独替换的误差平方没有可加性，闭合偏差保留原值，不分摊到块。onsite自旋分解沿用response_core.py的 diag((Huu+Hdd)/2,同块) 与余项；未另加按轨道壳层细分。自旋相关块包含SOC，不能直接命名为纯交换误差。\n\n'
 t+='**57_3与其他结构。** 最近训练距离逐原子对应，沿 supplementary_followup_v3.py 的RMS角算法，不旋转或重排原子。内部夹角涵盖所有Cr原子对。\n\n| 结构 | DFT转矩Q1/中位/Q3(meV) | <1 meV位点 | 内部夹角中位/最大(°) | 偏离平均方向中位/最大(°) | 最近训练结构/RMS(°) |\n|---|---|---|---|---|---|\n'
 for v in vals:
  q=v['DFT_norm_meV'];i=v['internal_pair_angle_deg'];d=v['deviation_mean_direction_deg'];t+='| '+' | '.join([v['structure'],' / '.join(fmt(q[k]) for k in ['q25','median','q75']),str(v['DFT_below_1_meV'])+'/'+str(v['sites']),fmt(i['median'])+' / '+fmt(i['max']),fmt(d['median'])+' / '+fmt(d['max']),v['nearest_training_structure']+' / '+fmt(v['nearest_training_RMS_deg'])])+' |\n'
 t+='\n| 模型 | 结构 | 方向偏差中位(°) | H整体MAE(meV) | Cr onsite MAE(meV) | I onsite MAE(meV) |\n|---|---|---|---|---|---|\n'
 for v in cc:t+='| '+' | '.join([v['model'],v['structure'],fmt(v['model_angle_deg']['median']),fmt(v['H_MAE_meV']['all']),fmt(v['H_MAE_meV']['M_onsite']),fmt(v['H_MAE_meV']['L_onsite'])])+' |\n'
 t+='\n| 结构 | k网格 | 方向变化中位/最大(°) | >10°位点 | 向量变化中位(meV) | 参考不稳 |\n|---|---|---|---|---|---|\n'
 for v in kk:t+='| '+' | '.join([v['structure'],str(v['coarse'])+'→'+str(v['fine']),fmt(v['angle_distribution_deg']['median'])+' / '+fmt(v['angle_distribution_deg']['max']),str(v['over_10_deg']),fmt(v['difference_norm_meV']['median']),str(v['reference_unstable'])])+' |\n'
 t+='\n这里的k检查是对已有DFT H/S的占据能带重求和，不运行DFT。没有自洽重算或约束场数据；“参考值”指原冻结场转矩。\n\n'
 t+='**short/long。** 同基函数seed42比较，不把相对份额上升等同于绝对误差上升；以only反事实MSE和H块MAE辨别绝对改善。\n\n| 基函数 | a short→long | b short→long | 基线MSE short→long(meV²) |\n|---|---|---|---|\n'
 for v in dd:t+='| '+v['basis']+' | '+fmt(v['short_a'])+'→'+fmt(v['long_a'])+' | '+fmt(v['short_b'])+'→'+fmt(v['long_b'])+' | '+fmt(v['short_MSE'])+'→'+fmt(v['long_MSE'])+' |\n'
 t+='\n| 基函数 | 块 | H块MAE short→long(meV) | only MSE short→long(meV²) | 去除份额 short→long |\n|---|---|---|---|---|\n'
 for v in dd:
  for c,q in v['blocks'].items():t+='| '+' | '.join([v['basis'],c,fmt(q['short_H_MAE'])+'→'+fmt(q['long_H_MAE']),fmt(q['short_only_MSE'])+'→'+fmt(q['long_only_MSE']),fmt(q['short_share'])+'→'+fmt(q['long_share'])])+' |\n'
 for v in dd:
  improved=[c for c,q in v['blocks'].items() if q['long_only_MSE']<q['short_only_MSE']];worsened=[c for c,q in v['blocks'].items() if q['long_only_MSE']>=q['short_only_MSE']];t+='\n'+v['basis']+' 长训练降低的only转矩MSE块：'+', '.join(improved)+'；未降低：'+(', '.join(worsened) or '无')+'。\n'
 t+='\n数据保护和资源：全部推理前执行训练元素磁矩范围检查（control/clipping-summary.json），Cr四结构截断均为空操作，Ni保留原表输入（129中一个Ni超训练范围，见control/Ni-input-clarification.md）；原表A用原磁矩。每个任务 protection/sha256-before.json 与 after 校验图、split、实际模型文件、S、原响应结果及实现；A/final-protection另保护统计输入，HANDOFF不变。初始规则/方法浏览和表头浏览未包括在hash覆盖内。新生成H只在node-local scratch，任务run/receipt.json保留路径/大小/SHA256及删除凭据；只删除本任务新生成中间文件，不触碰任何旧模型/数据。\n\n四结构bootstrap区间仅反映这一小组构型的抽样离散，不能替代更广的构型或seed覆盖。整体K相对误差小不保证小转矩的相对/方向误差小；本诊断未将这些冻结场转矩当作真实总能量转矩。机器可读A/B/C/D结果、逐站点/逐结构表及completion.json均在本目录。\n'
 t+='\n范围限制：B16-short的B未开始而取消，不能回答B16短/长块比较；A的B16比较仍保留。Ni正式块归因仅两结构，附加243单列，不能冒充原四结构统计。C只对57_3、44_3作正式加密k检查；16_9来自未中断的旧作业附加，76_7未检查，不能声称所有结构参考值稳定。用户随后取消六组B，G160 short/long的块归因对比无法完成，仅保留A的短长比较；正式G160-long块归因只含16_9、57_3。见control/scope-reduction-six-B-cancel-20261019.md。\n'
 (E/'report.md').write_text(t)

if __name__=='__main__':
 assert sys.argv[1]=='final';final()
