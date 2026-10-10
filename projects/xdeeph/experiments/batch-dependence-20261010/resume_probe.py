from pathlib import Path
import sys,json,inspect,runpy,os,multiprocessing
import numpy as np
OUT=Path(__file__).resolve().parent;directory=Path(sys.argv[1])
import deepx.XuSgpnNlJomLoCLIz.X5EdO6STxtfIrHenm.X77IQXEZRXV05ECwB as pipeline
def describe(v):
    if isinstance(v,type):return v.__module__+'.'+v.__name__
    if isinstance(v,(str,int,float,bool)) or v is None:return v
    if isinstance(v,dict):return {str(k):describe(x) for k,x in v.items()}
    if isinstance(v,(tuple,list)):return [describe(x) for x in v]
    if hasattr(v,'shape'):return {'shape':list(v.shape),'dtype':str(getattr(v,'dtype',''))}
    if hasattr(v,'__dict__'):return {'class':type(v).__name__,'attributes':{k:describe(x) for k,x in vars(v).items() if isinstance(x,(str,int,float,bool,dict))}}
    return str(type(v))
orig=pipeline.get_continue_trainer
original_prev=pipeline.get_prev_model_info
def prev(conf):
    result=original_prev(conf)
    # Existing project adapters use this compatibility default. Set it only
    # in memory; the checkpoint's serialized configuration remains read-only.
    conf.dict['model']['advanced'].setdefault('vr_focus_size',256)
    result[1].dict['model']['advanced'].setdefault('vr_focus_size',256)
    (directory/'config-api.json').write_text(json.dumps({'current':describe(conf),'current_vars':{k:describe(v) for k,v in vars(conf).items()},'previous':describe(result)},indent=2,default=str))
    return result
pipeline.get_prev_model_info=prev
class NoTraining(Exception):pass
def get(*a,**kw):
    obj=orig(*a,**kw)
    evidence={'class':type(obj).__name__,'attributes':{k:describe(v) for k,v in vars(obj).items()},'methods':{k:str(inspect.signature(v)) for k,v in vars(type(obj)).items() if callable(v)}}
    (directory/'trainer-api.json').write_text(json.dumps(evidence,indent=2,default=str))
    def stop(*args,**kwargs):
        evidence={'max_epoch_guard':0,'training_steps':0,'attributes':{k:describe(v) for k,v in vars(obj).items()}}
        for k,v in vars(obj).items():
            if 'loader' in k and hasattr(v,'__iter__'):
                try:
                    batch=next(iter(v));evidence[k+'_first_batch']=describe(batch)
                    data=batch.get('data',batch)
                    np.savez(directory/(k+'-first-batch.npz'),**{x:np.asarray(y) for x,y in data.items() if hasattr(y,'shape')})
                except Exception as e:evidence[k+'_batch_error']=repr(e)
        (directory/'effective.json').write_text(json.dumps(evidence,indent=2,default=str))
        raise NoTraining()
    obj.train=stop
    return obj
pipeline.get_continue_trainer=get
sys.argv=['deeph','train',str(directory/'config.toml')]
try:runpy.run_path('/share/lws/environments/deeph-xlafix/bin/deeph',run_name='__main__')
except NoTraining:
    print('PROBE STOP: initialization complete; zero training steps',flush=True)
    children=multiprocessing.active_children()
    (directory/'shutdown.json').write_text(json.dumps({'owned_worker_pids':[p.pid for p in children],'reason':'stop initialized asynchronous loaders after zero-step probe'}))
    for p in children:p.terminate()
    for p in children:p.join(timeout=1)
    os._exit(0)
