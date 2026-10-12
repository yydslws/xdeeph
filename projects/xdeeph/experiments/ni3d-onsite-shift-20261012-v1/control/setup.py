from onsite_lib import *
import shutil,subprocess
assert not (E/'models.json').exists()
models=load(V/'models.json');assert len(models)==7;save(E/'models.json',models)
prev=load(V/'preservation-check.json')['files'];paths=[R/'HANDOFF.md',R/'AGENTS.md',M/'first-order-inputs.json',M/'reference.npz',M/'DFT-training-occupied-eigenvalues.npy',Path(load(M/'first-order-inputs.json')['source']),Path(load(M/'first-order-inputs.json')['graph'])]
paths += [p for p in V.rglob('*') if p.is_file() and p.suffix in {'.npy','.npz','.csv','.json','.md','.diff'} and 'control' not in p.relative_to(V).parts]
checkpoint=[]
for m in models:
 src=Path(m['source_model']);ps=[src/'train.toml',src/'variables.json']
 for k in ['params','states']:ps += [p for p in (src/k/f'{m["kind"]}.pytree'/f'epoch_{m["epoch"]}').rglob('*') if p.is_file()]
 checkpoint += ps;paths += ps
files={}
for p in dict.fromkeys(paths):
 h=sha(p);old=prev.get(str(p));match=None if old is None else h==old['start_sha256']
 if p in checkpoint:assert old and match,('checkpoint differs from v2',str(p))
 files[str(p)]=dict(start_sha256=h,v2_start_sha256=old['start_sha256'] if old else None,matches_v2=match)
print('protected',len(files),'checkpoint files',len(checkpoint),flush=True)
save(E/'preservation-check.json',dict(files=files,all_unchanged=None,phase='start',checkpoint_SHA256_matches_v2=True))
rng=np.random.default_rng(20261012);draws=rng.integers(0,300,size=(2000,300));np.save(E/'bootstrap-structure-indices.npy',draws)
# Independent RNG reset makes the 150/150 split precisely reproducible.
permutation=np.random.default_rng(20261012).permutation(300);fold=np.zeros(300,dtype=int);fold[permutation[150:]]=1;np.save(E/'crossfit-fold.npy',fold)
with zipfile.ZipFile(load(M/'first-order-inputs.json')['source']) as z:
 atoms=npy(z,'0:x');ni=int((atoms==28).sum());br=int((atoms==35).sum())
# Br contains two radial p functions. Conservative full 12x12 plus both 6x6 diagonals.
blocks=7*300*(ni*2*100+br*2*(144+72))*16
stats=7*300*load(R/'control/storage-slim-20261011/v2/measured-sizes.json')['NiBr2']['stats_only_bytes']
estimate=blocks+stats+2*2**30
v=dict(Ni_atoms=ni,Br_atoms=br,models=7,structures=300,onsite_npz_uncompressed_upper_bound_GiB=blocks/2**30,stats_receipts_allowance_GiB=stats/2**30,plots_code_margin_GiB=2,estimated_share_GiB=estimate/2**30,limit_GiB=20,allowed=estimate<=20*2**30,existing_graph_and_sensitivity_reused_readonly=True,node_local_peak_per_inference_task_GiB=14,CPU_only=True,cpus_per_task=4,array_throttle=None,share_free_GiB=shutil.disk_usage('/share').free/2**30,failure_policy='preserve node-local scratch; never copy raw failure output to /share')
save(E/'submission-estimate.json',v);print(json.dumps(v,ensure_ascii=False,indent=2),flush=True)
assert v['allowed'],'超过 20 GiB，停止，不提交'
(E/'results.md').write_text('目前还不能判断 Ni 3d 是不是整体偏一个常数。常数修正和整块替换后的 J 比值尚未算完，不能提前下结论。\n\n本轮只用 CPU，每任务 4 核，无数组并发上限。开始 SHA256 已记录，7 个 checkpoint 与 v2 一致；旧文件只读。\n')
