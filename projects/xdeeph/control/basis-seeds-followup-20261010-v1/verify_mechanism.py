from mechanism import *
prior=read(PRIOR/'first-order-inputs.json');pred={sid:v['path'] for sid,v in prior['predictions']['G96-short'].items()};initialize_prediction(pred);result=prediction_one(0);sid=result['structure_id'];old=next(r for r in csv.DictReader((PRIOR/'first-order-training-energies.csv').open()) if r['model']=='G96-short' and r['structure_id']==sid)
keys=['Ni_onsite_semicore','Ni_onsite_valence','Br_onsite','Ni_Br_hopping','Br_Br_hopping','Ni_Ni_hopping'];diff=[result['parts'][i]-float(old[k]) for i,k in enumerate(keys)];assert max(abs(v) for v in diff)<1e-8,diff
with np.load(PRIOR/'analysis-data.npz') as z:
 ids=list(map(str,z['structures']));names=list(map(str,z['models']));expected=z['pred'][names.index('G96-short'),ids.index(sid)];assert np.max(abs(expected-result['energies']))<1e-8
save(M/'retained-method-verification.json',dict(done=True,structure=sid,maximum_component_difference=max(abs(v) for v in diff),energy_segments_match=True,reference='retained G96-short train prediction; all16 k, three energy segments and all6 first-order blocks reproduced'))
print('RETAINED METHOD VERIFIED',flush=True)
