from lib import *
import tomllib,copy
if not (E/'preservation-check.json').exists():hashes('start')
old=R/'experiments/ni3d-onsite-shift-20261012-v1/retry2/models/NiBr2-G96-long'
a=np.load(old/'statistics.npz');sums=np.zeros(2)
for sid in a['structures']:
 with np.load(old/'onsite'/f'{sid}.npz') as b:
  for i,el in enumerate(['Ni','Br']):sums[i]+=abs(b[el+'_model']-b[el+'_DFT']).sum()
b=np.load(V/'models/NiBr2-G96-long/binned-statistics.npz');assert np.array_equal(a['structures'],b['structures'])
total=float(b['position_abs_error_sum'].sum());fraction=float(sums.sum()/total);w=16
save(E/'control/weight.json',dict(w=w,Ni_d_abs_error_sum=float(sums[0]),Br_p_abs_error_sum=float(sums[1]),total_physical_abs_error_sum=total,Ni_fraction=float(sums[0]/total),Br_fraction=float(sums[1]/total),target_fraction=fraction,ideal_w=(1-fraction)/fraction,weighted_fraction=w*fraction/(1-fraction+w*fraction),denominator='300 structures, all directed physical spinor entries, complex modulus; supervised-mask denominator additionally checked by pilot',reason='16 is a simple nearby power of two, gives ~53%, and preserves complex64 multiplication exactly to 1e-12',sources=[str(old),str(V/'models/NiBr2-G96-long/binned-statistics.npz')]))
dest=E/'inputs/graph'/SOURCE.name;dest.parent.mkdir(parents=True,exist_ok=True)
summary=dict(structures=0,selected_slots=0,numerically_changed_slots=0,max_selected_error=0.,other_arrays_bitwise_equal=True,unchanged_label_slots_bitwise_equal=True)
moments={'original':{},'weighted':{}}
def moment(state,element,values):
 d=moments[state].setdefault(str(element),dict(n=0,sum_real=0.,sum_imag=0.,sum_abs2=0.,sum_abs=0.))
 v=values.astype(np.complex128);d['n']+=v.size;d['sum_real']+=float(v.real.sum());d['sum_imag']+=float(v.imag.sum());d['sum_abs2']+=float((abs(v)**2).sum());d['sum_abs']+=float(abs(v).sum())
with zipfile.ZipFile(SOURCE) as src,zipfile.ZipFile(dest,'x') as out:
 for info in src.infolist():
  data=src.read(info)
  if info.filename.endswith(':label.npy'):
   i=info.filename.split(':')[0];label=rd(src,i+':label');keys=rd(src,i+':edge_key');atoms=rd(src,i+':x');sel=target_slots(keys,atoms);new=label.copy();new[sel]*=w
   assert label.dtype==np.complex64
   for element in [28,35]:
    edges=np.all(keys[:,:3]==0,axis=1)&(keys[:,3]==keys[:,4])&(atoms[keys[:,3]]==element);valid=rd(src,i+':mask')&rd(src,i+':shape_mask')
    moment('original',element,label[edges][valid[edges]]);moment('weighted',element,new[edges][valid[edges]])
   data=nb(new);summary['structures']+=1;summary['selected_slots']+=int(sel.sum());summary['numerically_changed_slots']+=int(np.count_nonzero(new!=label))
  out.writestr(copy.copy(info),data)
  if summary['structures'] and summary['structures']%50==0 and info.filename.endswith(':label.npy'):print('transform',summary['structures'],flush=True)
with zipfile.ZipFile(SOURCE) as src,zipfile.ZipFile(dest) as out:
 assert src.namelist()==out.namelist()
 for name in src.namelist():
  if name.endswith(':label.npy'):
   i=name.split(':')[0];oldlabel=rd(src,i+':label');new=rd(out,i+':label');sel=target_slots(rd(src,i+':edge_key'),rd(src,i+':x'));expected=oldlabel.astype(np.complex128)[sel]*w
   err=float(abs(new[sel].astype(np.complex128)-expected).max());assert err<=1e-12
   assert new.dtype==oldlabel.dtype and new.shape==oldlabel.shape and new[~sel].tobytes()==oldlabel[~sel].tobytes();summary['max_selected_error']=max(summary['max_selected_error'],err)
  else:assert src.read(name)==out.read(name),name
assert summary['structures']==500
summary.update(w=w,source_sha256=sha(SOURCE),weighted_sha256=sha(dest),source=str(SOURCE),weighted=str(dest),Ni_spatial_indices=list(range(9,14)),Br_spatial_indices=list(range(3,9)),all_spin_blocks=True,all_radial_cross_blocks=True)
save(E/'control/graph-validation.json',summary)
for state in moments.values():
 for d in state.values():
  mean=complex(d['sum_real'],d['sum_imag'])/d['n'];d.update(mean_real=mean.real,mean_imag=mean.imag,std=float(np.sqrt(max(0,d['sum_abs2']/d['n']-abs(mean)**2))),mean_abs=d['sum_abs']/d['n'])
save(E/'control/label-statistics.json',moments)
(E/'dataset_split.json').write_bytes(SPLIT.read_bytes())
base=tomllib.loads(CONFIG.read_text());text=CONFIG.read_text().replace(base['data']['inputs_dir'],str(E/'inputs')).replace(base['data']['outputs_dir'],str(E/'outputs')).replace('[data.split]\n',f'[data.split]\ndataset_split_json = "{E}/dataset_split.json"\n').replace('latest = false','latest = true\nlatest_interval = 66\nlatest_num = 10000')
(E/'config.toml').write_text(text);cfg=tomllib.loads(text);norm=copy.deepcopy(cfg);norm['data']['inputs_dir']=base['data']['inputs_dir'];norm['data']['outputs_dir']=base['data']['outputs_dir'];norm['data']['split'].pop('dataset_split_json');norm['process']['train']['checkpoint']=base['process']['train']['checkpoint'];assert norm==base
assert cfg['system']['float_type']=='fp32' and cfg['system']['random_seed']==42 and cfg['data']['dataloader']['batch_size']==1 and cfg['process']['train']['scheduler']['wcd_decay_steps']==202000
save(E/'control/preflight.json',dict(config_equivalent_except_graph_output_split_path_checkpoint_retention=True,split_byte_identical=sha(E/'dataset_split.json')==sha(SPLIT),seed=42,float_type='fp32',batch_size=1,basis=96,num_blocks=3,diffusion_iterations=2,wcd_decay_steps=202000,source_config=str(CONFIG),source_config_sha256=sha(CONFIG),checkpoint_interval_epochs=66,latest_num=10000,best_selection='weighted validation MAE',budget_stop='unchanged warmup_cosine_decay termination; original final epoch661',dry_run='pending'))
print(json.dumps(summary),flush=True)
