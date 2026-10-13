from evaluate import *
# Independent old reduced statistics: test the new regression/reduction against published values before accepting inference pilot.
expected=load(E/'control/pilot-expected.json');old=R/'experiments/j-error-decomposition-20261012-v2/models/NiBr2-G96-short/binned-statistics.npz';a=np.load(old);x=np.load(M/'reference.npz')['X'];ev=np.load(M/'DFT-training-occupied-eigenvalues.npy');dft=ev[:,:,108:288].sum(2).mean(1);pred=a['window_energies'][:,2];j=-regress(x,np.column_stack([dft,pred]),huber=True)[0][0,0,:]/27
names=load(V/'layer-definitions.json')['labels']['position'];lin,c=contribution(x,a['total_first_order'],a['position_contribution']);v=dict(J_ratio=float(j[1]/j[0]),v2_Ni_valence_onsite_J13=float(c[names.index('Ni_onsite_valence')]),v2_Br_onsite_J13=float(c[names.index('Br_onsite')]))
y=np.load(R/'experiments/onsite-magnetic-dependence-20261013-v1/energy-levels-descriptors.npz');draws=np.load(R/'experiments/onsite-magnetic-dependence-20261013-v1/bootstrap-structure-indices.npy')
for el in ['Ni','Br']:
 levels=y[el+'_levels'];v[el+'_slope']=slope(levels[:,:,0],levels[:,:,1],draws)['slope']
checks={k:dict(expected=expected[k],actual=z,difference=z-expected[k],passes=abs(z-expected[k])<(1e-7 if k=='J_ratio' else 1e-10)) for k,z in v.items()};print(checks,flush=True);assert all(r['passes'] for r in checks.values());save(E/'control/reduction-reference-check.json',dict(passes=True,checks=checks,note='old reduced stats only; does not replace new inference pilot'));print(checks)
