"""Finalize only after all numerical tasks, bootstrap, convergence and protection pass."""
import os
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import json,hashlib,shutil,ast,csv
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
from prepare import E,R,C,save,sha
from nc_aggregate import aggregate,MS,SEL,source

def finish():
 result=aggregate();assert result['task_count']==40
 histories=[];receipts=[];jobs=[];resources=[];maxJ=0.;maxK=0.;reciprocity=0.
 for m in MS:
  for si in range(4):
   root=source(m,si);rc=json.loads((root/'run/receipt.json').read_text());assert rc['status']=='done' and rc['scratch_deleted'];receipts.append(str(root/'run/receipt.json'));jobs.append(json.loads((root/'completion.json').read_text())['job_id']);resources.append(json.loads((root/'resources.json').read_text()))
   assert rc['runtime']['jax_enable_x64'] and all('cpu' in d.lower() for d in rc['runtime']['devices'])
   for n in ['DFT','model','oracle']:
    data=json.loads((root/n/'result.json').read_text());hist=json.loads((root/n/'convergence.json').read_text());checks=[h['check'] for h in hist if h.get('check') and h['check']['passed']];assert len(checks)>=2;final=[h for h in hist if h['kind'] in ['final_contour','production_contour','production_k']];assert final and all(h['check']['passed'] for h in final)
    for h in final:maxJ=max(maxJ,h['check']['J_relative_change']);maxK=max(maxK,h['check']['K_relative_change'])
    assert data['gap_eV']>0 and data['converged'];bonds=data['bonds'];K=np.array(data['bond_K_meV']);lookup={(b['i'],b['j'],tuple(b['R'])):j for j,b in enumerate(bonds)}
    for j,b in enumerate(bonds):
     other=lookup[(b['j'],b['i'],tuple(-np.array(b['R'])))];reciprocity=max(reciprocity,float(np.max(abs(K[j]-K[other].T))))
 assert reciprocity<1e-6,(reciprocity,'K reciprocity')
 old={};manifests=[C/'sha256-before.json',C/'sha256-before-aggregation.json',C/'nc-code-before.json',C/'nc-additions-before.json',E/'noncollinear/implementation-before.json',E/'noncollinear/old-comparison-before.json']+list((E/'noncollinear').rglob('sha256-before.json'))
 for path in manifests:
  if not path.exists():continue
  for p,h in json.loads(path.read_text()).items():
   if p in old:assert old[p]==h,('inconsistent baseline',p)
   old[p]=h
 after={p:sha(Path(p)) for p in old};mismatch=[p for p in old if old[p]!=after[p]];save(E/'noncollinear/sha256-after.json',dict(all_unchanged=not mismatch,mismatches=mismatch,files=after,baseline_manifests=[str(p) for p in manifests]));assert not mismatch,mismatch
 # Aggregate inputs must also remain identical through finalization.
 for p,h in json.loads((E/'noncollinear/aggregate-inputs-sha256.json').read_text()).items():assert sha(Path(p))==h
 close=E/'closeout.md';text=close.read_text();oldparagraph='新LKAG材料pilot因validation没有FM/近FM DFT参考而阻塞，尚未重算oracle，故本次不延伸“onsite主导”到LKAG J。';text=text.replace(oldparagraph,'用户授权后已完成非共线冻结交换场响应及oracle；新定义下的结论见本实验report.md和lkag-oracle.csv，不由上述旧能带和结论外推。');close.write_text(text)
 report=E/'report.md';text=report.read_text();text+='\n保护与执行：40个模型×结构任务均完成（包含2个pilot），120组DFT/model/oracle响应已通过收敛；最终加密核对的最大J相对变化为'+f'{maxJ:.3g}，K为{maxK:.3g}；Kij(R)=Kji(−R)ᵀ最大残差{reciprocity:.3g} meV。'+f' {len(old)}个受保护文件结束SHA256全部一致。全部运行CPU/fp64，无训练、无DFT、未修改HANDOFF。中间模型H仅在本任务节点scratch产生，统计保存并核对后删除，路径/大小/hash见各任务raw-deletion-plan.json与run/receipt.json。\n'
 text+='\n方法范围：每个模型只在原参考构型推理一次，之后外部旋转冻结onsite交换场，并不重新预测H(m)。因此新结果检验参考H的冻结势磁响应，旧回归还包含模型自旋标量平移随磁构型的变化；两者差异不能全部归因于带窗口，也不能用新J接近DFT宣称模型所有磁构型导数都正确。<1%收敛的J检查在接近零时使用预声明max(|J|,0.01 meV)分母，绝对门槛为0.0001 meV。\n'
 text+='\nCrI3原0.15 Å分箱曾在拓扑检查失败；在任何CrI3响应结果产生前改用旧实验预设距离区间(3,5.5)/(5.5,7.55)/(7.55,9) Å，四结构均24/48/24条有向键。失败收据保留，并复用原已生成H继续，未重复推理；见control/predeclared-shell-clarification.md及Cr pilot的receipt-shell-failure.json。\n'
 unstable=[r for r in result['ratios'] if r['DFT_bootstrap_crosses_zero']]
 if unstable:text+='\n新比值bootstrap中DFT分母跨零的项目：'+', '.join(sorted(set(r['model']+'/'+r['coefficient'] for r in unstable)))+'。这些项目的倍率区间不稳定，应优先看绝对J和配对误差。\n'
 text+='\n交换场提取诊断：'
 for mat in ['NiBr2','CrI3']:
  field=[d['field_transverse_mean'] for d in result['diagnostics'] if d['material']==mat and d['variant']=='DFT'];text+=mat+f' DFT onsite时间反演奇自旋场的横向残留均值为{min(field):.2%}–{max(field):.2%}；'
 text+='该残留保持在参考H中，未随冻结纵向场旋转。完整逐原子量在各result.json的field_audit。\n'
 report.write_text(text)
 # Replace the original blocked placeholder with actual per-model summaries.
 save(E/'model-summary.json',dict(status='complete',definition='noncollinear transverse response isotropic projection',ratios=result['ratios'],oracle=result['oracles']))
 for p in C.glob('*.py'):ast.parse(p.read_text())
 save(E/'noncollinear/implementation-final-sha256.json',{str(p):sha(p) for p in sorted(C.glob('*.py'))})
 # Preserve our job logs in this experiment; never remove site-managed logs.
 alljobs=sorted(set(jobs+['27616','27617','27618','27619','27620','27621']))
 for p in Path('/share/lws/slurm').glob('lkag-*'):
  if any(('-'+job+'.') in p.name for job in alljobs):shutil.copyfile(p,E/'logs'/p.name)
 outputs=['report.md','closeout.md','lkag-J.csv','lkag-ratios.csv','lkag-oracle.csv','lkag-diagnostics.csv','completion.json','noncollinear-method-checks.json','periodic-image-check.json'];size=sum(p.stat().st_size for p in E.rglob('*') if p.is_file());assert size<20*2**30
 save(E/'completion.json',dict(done=True,status='complete',finished_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),method='noncollinear frozen onsite exchange-field transverse magnetic force response; isotropic projection',FM_LKAG=False,full_3x3_tensor_identified=False,models_completed=10,model_structure_tasks_completed=40,DFT_model_oracle_responses_completed=120,reference_structures_per_material=4,reference_ids={mat:[s['id'] for s in v['selected']] for mat,v in SEL.items()},bootstrap_replicates=2000,bootstrap_seed=20261017,bootstrap_unit='structure',material_k_and_contour_convergence_passed=True,final_check_max_J_relative_change=maxJ,final_check_max_K_relative_change=maxK,reciprocity_max_abs_meV=reciprocity,all_global_gaps_positive=True,method_checks_passed=True,periodic_image_check_passed=True,TB2J_available=False,source_protection_all_unchanged=True,protected_file_count=len(old),source_hash_verification='noncollinear/sha256-after.json',receipts=receipts,job_ids=alljobs,failed_attempts_resolved=[dict(job='27618',reason='CrI3 shell binning topology check; resumed with old predefined intervals, before material J'),dict(job='27619',reason='test fixture float array could not accept complex perturbation; corrected complex128 fixture, passed27620')],training=False,DFT_run=False,cpu_only=True,GPU_requested=False,precision='float64/complex128',HANDOFF_modified=False,raw_H_deleted_after_statistics=True,raw_H_retained=0,share_bytes=size,share_limit_bytes=20*2**30,share_free_bytes=shutil.disk_usage('/share').free,peak_RSS_bytes=max(r['peak_RSS_bytes'] for r in resources),peak_node_local_scratch_bytes=max(r['peak_scratch_bytes'] for r in resources),outputs=outputs,output_SHA256={n:sha(E/n) for n in outputs if n!='completion.json'}))
 print(json.dumps(dict(status='complete',models=10,tasks=40,protected=len(old),share_bytes=size,maximum_final_J_change=maxJ,maximum_final_K_change=maxK),indent=2))
if __name__=='__main__':finish()
