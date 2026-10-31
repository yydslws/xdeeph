from analyze import *
assert os.environ.get('SLURM_JOB_ID');v=json.loads((C/'verification.json').read_text());assert v['passed']
rows=[]
for m in json.loads((T/'control/models.json').read_text()):
 g=np.load(E/'data'/f'{m["material"]}-geometry.npz');P=g['projectors'];Q=g['ligand_projectors']
 for split in ['train','validate']:
  a=np.load(E/'data'/f'{m["id"]}-{split}-signals.npz');groups=a['groups'];out={'ids':a['ids'],'groups':groups}
  for channel,keys,proj in [('magnetic',['dft','model'],P),('ligand',['ligand_dft','ligand_model'],Q)]:
   x=a[keys[0]];y=a[keys[1]]
   if m['material']=='CrI3':x=demean(x,groups);y=demean(y,groups)
   xp=np.array([x@p for p in proj]);yp=np.array([y@p for p in proj]);out[channel+'_DFT']=xp;out[channel+'_model']=yp;out[channel+'_residual']=yp-xp
   assert np.max(abs(xp.sum(0)-x))<1e-9
   if np.isfinite(y).all():assert np.max(abs(yp.sum(0)-y))<1e-9
  np.savez_compressed(E/'data'/f'{m["id"]}-{split}-projections.npz',**out)
  rows.append(dict(model=m['id'],split=split,structures=len(a['ids']),magnetic_DFT_and_model='complete',ligand_DFT='complete',ligand_model='missing' if m['material']=='NiBr2' and split=='validate' else 'complete',J_shells='complete' if m['material']=='NiBr2' and split=='train' else 'missing_saved_sensitivity'+('_and_model_baseline_energy' if m['material']=='CrI3' and split=='train' else '')))
csvout('data-availability.csv',rows)
report=E/'report.md';text=report.read_text();text+='\n针对性核验已通过：5005个有SHA256的来源文件未变；100套CrI3几何第一近邻拓扑与理想图一致；1800份Ni历史小块的原子顺序一致；Fourier与拉普拉斯本征壳层投影最大差≤7.47×10⁻¹⁶；Br DFT直接解码与保留小块完全一致。完整检查见 control/verification.json。逐结构各壳层DFT/模型/残差投影也已保存为 data/*-projections.npz；缺失范围逐项列在 data-availability.csv。\n'
# Keep the recorded source count exact rather than hard-coding it.
text=text.replace('5005个有SHA256的来源文件',str(v['source_files_unchanged'])+'个有SHA256的来源文件')
text=text.replace('CrI3 训练为“局域主导”、验证为“局域主导”。','CrI3 训练为“局域主导”、验证为“局域主导”（q=0斜率1.441/1.487，有过响应；λ=2斜率0.734/0.700，主要低估在该局域壳层）。')
text=text.replace('NiBr2 的缺失同时出现在全局和局域壳层','NiBr2 的缺失同时出现在全局和局域壳层')
report.write_text(text)
save(C/'completion.json',dict(done_available_analysis=True,all_requested_items_complete=False,CPU_only=True,no_inference=True,no_training=True,main_magnetic_analysis='7 models x train/validate complete',ligand_analysis='all complete except NiBr2 validate model Br p',J_analysis='NiBr2 six models train complete; validate and CrI3 train unavailable from retained statistics',bootstrap=2000,seed=20261031,verification_passed=True,predeclared_unchanged=sha(C/'predeclared.md')==v['predeclared_sha256'],job=os.environ['SLURM_JOB_ID']))
print('FINALIZED',flush=True)
