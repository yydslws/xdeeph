"""Compact, explicit descriptive timing comparisons; no causal attribution."""
import task as t
import numpy as np
import csv

def cross_epoch(rr,key,fraction=.8,decrease=False):
    values=np.array([r[key] for r in rr]);start,end=values[0],values[-1]
    net=(start-end) if decrease else (end-start)
    if net<=0:return None
    progress=((start-values) if decrease else (values-start))/net
    return next((r['epoch'] for r,v in zip(rr,progress) if v>=fraction),None)

def main():
    plan=t.read(t.C/'plan.json');rows=list(csv.DictReader((t.OUT/'checkpoint-summary.csv').open()));models=[];intervals=[]
    for m in plan['models']:
        rr=sorted([r for r in rows if r['label']==m['label']],key=lambda r:int(r['epoch']))
        for r in rr:
            for key in list(r):
                if key not in ['label','material','mode','metric_version'] and r[key]!='':r[key]=float(r[key])
            r['epoch']=int(r['epoch'])
        history={int(k):v for k,v in m['history'].items()};early=history[min(history)];last=history[max(history)]
        mae80=min(e for e,v in history.items() if v<=last+.2*(early-last))
        logcutoff=float(np.exp(np.log(last)+.2*(np.log(early)-np.log(last))))
        logmae80=min(e for e,v in history.items() if v<=logcutoff)
        first,final=rr[0],rr[-1];summary=dict(label=m['label'],checkpoint_count=len(rr),first_epoch=first['epoch'],final_saved_epoch=final['epoch'],logged_full_training_MAE_80pct_epoch=mae80,logged_full_training_logMAE_80pct_epoch=logmae80,CPU_saved_checkpoints_MAE_net_reduction_80pct_epoch=cross_epoch(rr,'validation_mae',decrease=True),CPU_validation_MAE_first=first['validation_mae'],CPU_validation_MAE_last=final['validation_mae'])
        if m['material']=='NiBr2':
            summary.update(ratio_first=first['exchange_ratio'],ratio_last=final['exchange_ratio'],observed_exchange_net_gain_80pct_epoch=cross_epoch(rr,'exchange_ratio'),Br_valence_J13_error_first=first['Br_onsite_valence_J13_error'],Br_valence_J13_error_last=final['Br_onsite_valence_J13_error'],Ni_valence_J13_error_first=first['Ni_onsite_valence_J13_error'],Ni_valence_J13_error_last=final['Ni_onsite_valence_J13_error'])
            br=[dict(r,abs_Br_error=abs(r['Br_onsite_valence_J13_error'])) for r in rr]
            summary['observed_Br_abs_error_reduction_80pct_epoch']=cross_epoch(br,'abs_Br_error',decrease=True)
        else:
            dd=np.diff([r['DTR'] for r in rr]);i=int(np.argmax(dd));summary.update(DTR_first=first['DTR'],DTR_last=final['DTR'],largest_DTR_increase_from=rr[i]['epoch'],largest_DTR_increase_to=rr[i+1]['epoch'],largest_DTR_increase=float(dd[i]))
            # Compare Ni exchange/Br changes over the exact same fraction of training.
            ni=sorted([r for r in rows if r['material']=='NiBr2' and int(r['seed'])==m['seed']],key=lambda r:int(r['epoch']))
            nmax=next(mm['final_epoch'] for mm in plan['models'] if mm['material']=='NiBr2' and mm['seed']==m['seed'])
            nx=np.array([int(r['epoch'])/nmax for r in ni]);lo,hi=rr[i]['epoch']/m['final_epoch'],rr[i+1]['epoch']/m['final_epoch']
            for key in ['exchange_ratio','Br_onsite_valence_J13_error']:
                v=np.array([float(r[key]) for r in ni]);summary['same_fraction_Ni_'+key+'_change']=float(np.interp(hi,nx,v)-np.interp(lo,nx,v))
            summary['same_fraction_Ni_epoch_from']=lo*nmax;summary['same_fraction_Ni_epoch_to']=hi*nmax
        for a,b in zip(rr,rr[1:]):
            row=dict(label=m['label'],from_epoch=a['epoch'],to_epoch=b['epoch'],from_training_fraction=a['epoch']/m['final_epoch'],to_training_fraction=b['epoch']/m['final_epoch'],MAE_change=b['validation_mae']-a['validation_mae'])
            keys=['exchange_ratio','Br_onsite_valence_J13_error','Ni_onsite_valence_J13_error'] if m['material']=='NiBr2' else ['DTR']
            for key in keys:row[key+'_change']=b[key]-a[key]
            intervals.append(row)
        models.append(summary)
    t.save(t.OUT/'timing-summary.json',models)
    fields=list(dict.fromkeys(k for r in intervals for k in r));t.write(t.OUT/'epoch-interval-changes.csv',[{k:r.get(k,'') for k in fields} for r in intervals])
    print(t.json.dumps(models,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
