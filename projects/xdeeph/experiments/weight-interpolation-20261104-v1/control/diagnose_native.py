"""Validation-only use of native training eval loss, original fp32/unclipped data."""
import sys,os,json,zipfile,io,shutil
from pathlib import Path
C=Path(__file__).resolve().parent;sys.path.insert(0,str(C))
import evaluate as ev
from evaluate import *
def raw_subset(source,ids,dest,root,dtype):
 with zipfile.ZipFile(source) as z,zipfile.ZipFile(dest,'x') as out:
  lookup={str(s):i for i,s in enumerate(rd(z,'__info__:all_structure_id'))};nn=[];en=[]
  skip={'__num_graphs__','__info__:structure_num','__info__:all_structure_id','__info__:node_num_list','__info__:edge_num_list','__info__:dtype'}
  for name in z.namelist():
   if name.startswith('__') and name[:-4] not in skip:out.writestr(name,z.read(name))
  def put(k,v):
   b=io.BytesIO();np.save(b,np.asarray(v),allow_pickle=False);out.writestr(k+'.npy',b.getvalue())
  for i,sid in enumerate(ids):
   prefix=str(lookup[sid])+':'
   for name in z.namelist():
    if name.startswith(prefix):
     field=name.split(':',1)[1];out.writestr(str(i)+':'+field,z.read(name))
     if field=='x.npy':nn.append(len(rd(z,name[:-4])))
     if field=='edge_index.npy':en.append(rd(z,name[:-4]).shape[1])
  for k,v in [('__num_graphs__',len(ids)),('__info__:structure_num',len(ids)),('__info__:all_structure_id',ids),('__info__:node_num_list',nn),('__info__:edge_num_list',en),('__info__:dtype','float32')]:put(k,v)
 save(root/'clipped-moments.json',[]);save(root/'moment-clip-provenance.json',dict(enabled=False,raw_reason='User-requested 1b reproduction of original training validation loss, original unclipped magnetic inputs; formal MAE retains clipping.',source=str(source),structures=ids,precision=dtype))
def run(i,chunk,dtype='fp32'):
 ev.frozen();m=load(C/'endpoints.json')[i];split=load(m['split']);ids=(split['train']+split['validate'])[chunk*50:(chunk+1)*50];root=E/'diagnosis'/('log-'+dtype)/m['id']/f'{chunk:03d}';root.mkdir(parents=True)
 setup(E);p.slim.POLICY.update(mode='stats-only',models=[],structures=[])
 with KeepTask('log-'+m['id']+'-'+str(chunk)+'-'+dtype,root/'run',peak_bytes=4*2**30,model_id=m['id']) as t:
  graph=t.scratch/'graphs'/'round1.infer-HSwithM.memory.npz';graph.parent.mkdir();raw_subset(p.GRAPHS['NiBr2'],ids,graph,root,dtype)
  source=Path(m['source_model']);files=[source/'train.toml',source/'variables.json']
  for typ in ['params','states']:files.extend(f for f in (source/typ/f"{m['kind']}.pytree"/f"epoch_{m['epoch']}").rglob('*') if f.is_file())
  t.hashes.update({str(f):p.slim.sha(f) for f in files});t.receipt['model']=dict(source=str(source),epoch=m['epoch'],mode=m['kind'],runtime=str(source),assembly='direct original checkpoint')
  cfg=ev.config(m,source);cfg['system']['float_type']=dtype
  save(t.scratch/'native-options.json',dict(ids=ids));runner=lambda cp:['/share/lws/environments/deeph-xlafix/bin/python','-B',str(C/'native_loss_infer.py'),'infer','--config',str(cp),'--receipt',str(t.scratch/'runtime.json')]
  pred=t.infer(cfg,graph,preserve_precision=True,runner=runner);assert set(pred)==set(ids);shutil.copy2(t.scratch/'native-metrics.json',root/'native-metrics.json')
  save(t.dest/'statistics.json',dict(done=True,structures=ids,root=str(root)));t.receipt['manifest']=dict(records=[dict(state_id=s,source_id=s,kind='log-validation-reproduction') for s in ids]);t.finish()
if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3] if len(sys.argv)>3 else 'fp32')
