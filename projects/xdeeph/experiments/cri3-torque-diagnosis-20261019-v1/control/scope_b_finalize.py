import os,traceback,collections
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
from scope_b_common import *
import reduced_analyze as old

def main():
 assert load(C/'scope-b-guard-completion.json')['done']
 manifest=load(C/'scope-b-implementation.json')
 assert all(sha(p)==h for p,h in manifest.items()),'new implementation changed'
 assert sha(C/'predeclared.md')=='a725af184ff6be238dbe29c9a22b2b5a01859f66f9ad59846aa59faf295e5752'
 included=[];missing=[];certs=[]
 for m,s in PRIMARY:
  certs.append(validate(m,s));included.append((m,s))
 for m,s in EXTRA:
  try: certs.append(validate(m,s)); included.append((m,s))
  except (FileNotFoundError,json.JSONDecodeError): missing.append(dict(model=m,structure=s,status='补充组未完成'))
 # Audit original first-read input hashes, including the interrupted formal B.
 roots=[E/'A/protection']+[E/'tasks'/m/s/'protection' for m,s in included]
 roots += [E/'k-only'/s/'protection' for s in ['57_3','44_3']]
 count=audit(roots)
 aa=load(E/'A/results.json'); meta=load(E/'A/magnetic-metadata.json')
 brows=[];bb=[];cc=[];kk=[]
 groups=collections.defaultdict(list)
 for m,s in included: groups[(m,'primary' if (m,s) in PRIMARY else 'supplemental')].append(s)
 for (model,role),sids in groups.items():
  base_all=[];agg={c:{mode:[] for mode in ['replace','only']} for c in CAT};hmae={c:[] for c in CAT}
  label=model if role=='primary' or model.startswith('CrI3') else model+' [附加243]'
  material='CrI3' if model.startswith('CrI3') else 'NiBr2'
  for sid in sids:
   r=E/'tasks'/model/sid;d=load(r/'DFT.json');q=load(r/'model.json');td=d['torque_meV'];base=old.summarize_error(q['torque_meV'],td);base_all+=base['site_errors_meV'];h=load(r/'H-errors.json')
   for c in CAT:
    row=dict(material=material,model=label,role=role,structure=sid,category=c,base_MSE_meV2=base['MSE_meV2'],H_component_MAE_meV=h['components'][c]['H_component_MAE_meV'])
    hmae[c].append(row['H_component_MAE_meV'])
    for mode in ['replace','only']:
     v=old.summarize_error(load(r/(c+'-'+mode+'.json'))['torque_meV'],td);agg[c][mode]+=v['site_errors_meV']
     for field in ['MSE_meV2','mean_meV','median_meV']: row[mode+'_'+field]=v[field]
    row['removed_fraction']=1-row['replace_MSE_meV2']/base['MSE_meV2'];brows.append(row)
   if material=='CrI3':
    mag=meta[model+'/'+sid];norm=np.linalg.norm(td,axis=1)
    cc.append(dict(model=model,structure=sid,DFT_norm_meV=old.dist(norm),DFT_below_1_meV=int(sum(norm<1)),sites=len(norm),model_angle_deg=old.dist(old.angles(q['torque_meV'],td)),internal_pair_angle_deg=old.dist(mag['internal_pair_angle_deg']),deviation_mean_direction_deg=old.dist(mag['deviation_mean_direction_deg']),nearest_training_structure=mag['nearest_training_structure'],nearest_training_RMS_deg=mag['nearest_training_RMS_deg'],H_MAE_meV=h['MAE_meV']))
  mse=float(np.mean(np.array(base_all)**2));blocks={}
  for c in CAT:
   r=np.array(agg[c]['replace']);o=np.array(agg[c]['only']);blocks[c]=dict(removed_fraction=float(1-np.mean(r*r)/mse),remaining_replace_MSE_meV2=float(np.mean(r*r)),remaining_replace_mean_meV=float(r.mean()),remaining_replace_median_meV=float(np.median(r)),only_MSE_meV2=float(np.mean(o*o)),only_mean_meV=float(o.mean()),only_median_meV=float(np.median(o)),only_fraction_of_base=float(np.mean(o*o)/mse),H_component_MAE_meV=float(np.mean(hmae[c])))
  shares=sum(v['removed_fraction'] for v in blocks.values())
  bb.append(dict(material=material,model=label,role=role,structures=sids,base_MSE_meV2=mse,base_mean_meV=float(np.mean(base_all)),base_median_meV=float(np.median(base_all)),blocks=blocks,sum_removed_fractions=shares,closure_residual=shares-1,dominant_blocks=[c for c in CAT if blocks[c]['removed_fraction']>=.5],top_three=sorted(CAT,key=lambda c:blocks[c]['removed_fraction'],reverse=True)[:3]))
 for sid in ['57_3','44_3']:
  r=E/'k-only'/sid;assert load(r/'completion.json')['done'];ds={k:load(r/f'DFT-k{k}.json')['torque_meV'] for k in [12,16,24]}
  for a,b in [(12,16),(16,24),(12,24)]:
   angles=old.angles(ds[a],ds[b]);diff=np.linalg.norm(np.array(ds[a])-ds[b],axis=1)
   kk.append(dict(structure=sid,coarse=a,fine=b,angles_deg=angles.tolist(),angle_distribution_deg=old.dist(angles),difference_norm_meV=old.dist(diff),over_10_deg=int(sum(angles>10)),reference_unstable=bool(np.any(angles>10))))
 save(E/'B-results.json',bb);old.csvout(E/'B-structure-blocks.csv',brows);save(E/'C-results.json',cc);save(E/'C-k-convergence.json',kk);save(E/'D-results.json',[])
 old.render(aa,bb,cc,kk,[])
 report=(E/'report.md').read_text()
 report=report.replace('B16-long四结构','B16-long已完成结构').replace('B16-long四结构及','B16-long已完成结构及')
 report=report.replace('原运行16_9的k结果作为附加','正式k结论仅采用57_3和44_3独立检查').replace('16_9来自未中断的旧作业附加','16_9不计入本次正式k结论')
 cr=next(v for v in bb if v['model']=='CrI3-G160-long-seed42' and v['role']=='primary');fraction=cr['blocks']['M_onsite_spin1']['removed_fraction']
 conclusion=f'磁性原子 onsite 自旋相关块（M_onsite_spin1）在正式CrI3 G160-long两结构合并中去除份额为 {fraction:.2%}，'+('达到≥50%的预设标准，是主导误差块。' if fraction>=.5 else '未达到≥50%的预设标准，不是按该标准判定的主导误差块。')+'补充组只作参考；此结论仅限16_9、57_3，不推广至全部模型。'
 report=conclusion+'\n\n'+report+'\n最新缩减：control/scope-reduction-20261019-b.md。正式4组全部通过完整性检查；独立k结果直接复用，没有运行新推理或响应计算。\n'
 report+='\n纳入补充结构：'+str([(m,s) for m,s in included if (m,s) not in PRIMARY])+'。\n'
 report+='\n'+('补充组未完成：'+str(missing) if missing else '保留的五组补充数据全部完成。')+'\n'
 report+='\n结束来源审计通过：实际使用数据的原始输入SHA256均与首读一致。正式57_3按完整块输出证书纳入，原作业在B完成后取消，不宣称该原作业整体正常完成，也不宣称其scratch已清理。无已有输出被删除。\n'
 (E/'report.md').write_text(report)
 save(C/'scope-b-included.json',dict(included=included,missing=missing,certificates=certs))
 save(E/'completion.json',dict(done=True,status='completed_reduced_scope_b',report_final=True,independent_final_source_audit=True,all_original_inputs_unchanged=True,all_input_files_checked=count,primary_combinations=PRIMARY,appendix_included=[v for v in included if v not in PRIMARY],appendix_incomplete=missing,scope_note='control/scope-reduction-20261019-b.md',magnetic_onsite_spin1_dominant=fraction>=.5,magnetic_onsite_spin1_removed_fraction=fraction,conclusion=conclusion,original_30159_cancelled_after_B=True,raw_cleanup_verified_for_interrupted_job=False,new_numerical_calculations=False,job_id=os.environ['SLURM_JOB_ID']))
 save(C/'scope-b-final-completion.json',dict(done=True,report_sha256=sha(E/'report.md'),completion_sha256=sha(E/'completion.json')))
 print(conclusion,flush=True)
if __name__=='__main__':
 try: main()
 except BaseException:
  save(C/'scope-b-final-error.json',dict(traceback=traceback.format_exc()));save(E/'completion.json',dict(done=False,status='scope_b_finalize_failed',report_final=False));raise
