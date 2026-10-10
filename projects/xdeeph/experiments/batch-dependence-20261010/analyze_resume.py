from pathlib import Path
import json,csv,numpy as np
OUT=Path(__file__).resolve().parent;m=json.loads((OUT/'manifest.json').read_text());rows=[]
for item in m['T6']:
    d=Path(item['directory']);e=json.loads((d/'effective.json').read_text());assert e['training_steps']==0
    assert json.loads((d/'exit.json').read_text())['returncode']==0
    conf=e['attributes']['config']['attributes']['dict'];prev=e['attributes']['prev_config']['attributes']['dict'];key=item['key']
    section=['system'] if key=='float_type' else ['data','dataloader']
    def value(c):
        for s in section:c=c[s]
        return c[key]
    effective=value(conf);source=value(prev);batch=e['train_loader_first_batch'];vbatch=e['val_loader_first_batch']
    assert len(batch['sid'])==conf['data']['dataloader']['batch_size']
    assert len(vbatch['sid'])==conf['data']['dataloader']['batch_size']
    dtype=batch['data']['edge_attr']['dtype'];assert dtype==('float64' if conf['system']['float_type']=='fp64' else 'float32')
    assert e['attributes']['epoch']==293
    rows.append({'key':key,'source':source,'requested':item['requested'],'effective':effective,'classification':'effective' if effective==item['requested'] else 'overridden_by_source','actual_batch_size':len(batch['sid']),'actual_float_dtype':dtype,'effective_sampler':conf['data']['dataloader']['sampler_type'],'effective_edge_budget':conf['data']['dataloader']['edge_budget'],'training_steps':0,'source_epoch':293,'evidence':str(d/'effective.json')})
result={'rows':rows,'method':'Continued initialization from B best epoch 293 with max_epoch=0, new_training_data=false, new_optimizer=false. The training-loop method is intercepted after model/state restoration; one train/validation/test batch is read, and zero update steps are allowed. Effective values are checked against the saved initialized configuration, dataloader logs and actual batch contents/dtypes. edge_budget is inert under the final by_structure sampler; its effective configuration value is still verified.',
'compatibility':'The original serialized source lacks vr_focus_size. Both source and requested runtime config receive only an in-memory default vr_focus_size=256, matching the existing project compatibility adapter. Input request files normalize legacy disk_shards_indices/common_orbital_types/bs3b_orbital_types types for the installed parser. None of the four tested source settings is changed by these compatibility repairs; original files remain unchanged.'}
(OUT/'T6-complete.json').write_text(json.dumps(result,indent=2)+'\n')
with (OUT/'T6.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
p=json.loads((OUT/'progress.json').read_text());p['T6']='complete';(OUT/'progress.json').write_text(json.dumps(p,indent=2)+'\n');print(json.dumps(rows,indent=2))
