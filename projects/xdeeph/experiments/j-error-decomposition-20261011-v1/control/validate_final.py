from tasklib import *
from storage_slim import validate_statistics
models=load(E/'models.json');a=np.load(R/'results/NiBr2/band-exchange-first-order-20261010-v1/analysis-data.npz');x=a['X'][:300];rows=[];quality=[]
for m in models:
 d=E/'models'/m['id'];c=load(d/'completion.json');r=load(d/'receipt.json');assert r['status']=='done' and r['scratch_deleted'] and r['source_unchanged'];assert all('cpu' in device.lower() for device in r['runtime']['devices']);assert r['configuration']['system']['float_type']=='fp64' and r['configuration']['data']['dataloader']['batch_size']==1 and r['configuration']['model']['diffusion_iterations']==2
 assert c['max_closure_abs']<=1e-8
 for record in r['statistics']:
  p=Path(record['path']);assert sha(p)==record['sha256'] and p.stat().st_size==record['bytes'];validate_statistics(p)
 data=np.load(d/'binned-statistics.npz');assert np.array_equal(data['structures'],a['structures'][:300]);n=list(a['models']).index(m['id'].replace('NiBr2-',''));occupied=a['pred'][n,:300].sum(1)-a['dft'][:300].sum(1);valence=a['pred'][n,:300,2]-a['dft'][:300,2];total=data['total_first_order'];b=float(jfit(x,total[:,None])[0,0]);occ=float(jfit(x,occupied[:,None])[0,0]);valdiff=float(jfit(x,valence[:,None])[0,0]);individual=jfit(x,np.column_stack([a['dft'][:300,2],a['pred'][n,:300,2]]))[0];exact=individual[1]-individual[0]
 rows.append(dict(model=m['id'],first_order_J13=b,exact_occupied_delta_energy_Huber_J13=occ,first_order_over_occupied_delta_J13=b/occ,exact_valence_delta_energy_Huber_J13=valdiff,exact_separate_model_minus_DFT_valence_J13=exact,first_order_over_exact_valence_error=b/exact,relative_L2_remainder_vs_occupied=np.linalg.norm(total-occupied)/np.linalg.norm(occupied),Pearson_vs_occupied=np.corrcoef(total,occupied)[0,1],Pearson_vs_valence=np.corrcoef(total,valence)[0,1]))
 quality.append(dict(model=m['id'],receipt_done=True,node_local_raw_deleted=True,CPU_only=True,complex128_output_checked_by_worker=True,stats_hashes_match=True,max_element_bin_closure_abs=c['max_closure_abs']))
csvout(E/'new-inference-first-order-validity.csv',rows);csvout(E/'inference-verification.csv',quality);finish_hashes();assert load(E/'preservation-check.json')['all_unchanged']
# Derived statistics are small; no prediction/raw array is retained.
files=[p for p in E.rglob('*') if p.is_file()];save(E/'final-verification.json',dict(done=True,models=7,CPU_only=True,all_scratch_deleted=True,all_source_hashes_unchanged=True,persistent_bytes=sum(p.stat().st_size for p in files),share_free_bytes=__import__('shutil').disk_usage('/share').free))
print(rows,flush=True)
