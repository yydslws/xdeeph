from shared import *
E=Path(__file__).resolve().parents[1]

def run(mi,kind,chunk):
 m=load(E/'control/models.json')[mi];ids=load(m['split'])[kind][chunk*50:(chunk+1)*50]
 root=E/'models'/m['id']/kind/f'{chunk:03d}';out=root/'structures';out.mkdir(parents=True,exist_ok=True)
 def measure(sid,rec,counts,pred,dft,t,graph,i):
  shifts=[];errors=[]
  class ReadOnlyOverlap:
   def add(self,*args):pass
  _,overlaps=p.sb_for(rec,m['material'],ReadOnlyOverlap())
  for e,k in enumerate(rec['edge_key']):
   if np.all(k[:3]==0) and k[3]==k[4]:
    a=int(k[3]);z=int(rec['x'][a]);n=counts[a]
    if z not in [28,24,53]:continue
    ix=np.arange(3,9) if z==53 else np.arange(9,14);ii=np.r_[ix,ix+n]
    pb=pred[e][np.ix_(ii,ii)];db=dft[e][np.ix_(ii,ii)]
    ov=overlaps[e][np.ix_(ix,ix)];den=float(np.vdot(ov,ov).real)
    def shift(h):
     q=len(h)//2;h0=(h[:q,:q]+h[q:,q:])/2
     return float(np.vdot(ov,h0).real/den)
    shifts.append((a,'I_p' if z==53 else 'Ni_d' if z==28 else 'Cr_d',shift(db),shift(pb)))
    if z in [24,28]:
     s,v=spinparts(pred[e]-dft[e]);sd,vd=spinparts(pb-db)
     errors.append((a,float(abs(v).mean()),float(abs(vd).mean()),float(abs(s).mean()),float(abs(sd).mean())))
  np.savez_compressed(out/f'{sid}.npz',structure=np.array(sid),atoms=np.array([x[0] for x in shifts]),categories=np.array([x[1] for x in shifts]),dft=np.array([x[2] for x in shifts]),model=np.array([x[3] for x in shifts]),spin_errors=np.array(errors))
  print('DONE',m['id'],kind,sid,flush=True)
 infer_task(E,m,ids,root,measure,audit=kind=='train' and chunk==0)

def ols(x,y):
 x=np.asarray(x);y=np.asarray(y);xc=x-x.mean();yc=y-y.mean();ss=xc@xc
 if ss<=0:return np.array([np.nan,np.nan,np.nan,np.nan])
 b=xc@yc/ss;a=y.mean()-b*x.mean();err=y-a-b*x
 return np.array([b,1-float(err@err)/max(float(yc@yc),1e-300),np.sqrt(np.mean(err**2)),a])

def fit(rows,material):
 x=np.concatenate([r['dft'] for r in rows]);y=np.concatenate([r['model'] for r in rows])
 if material=='CrI3':
  keys=np.concatenate([r['group_codes'] for r in rows])
  # Geometry fixed effects, retaining site identity; bincount includes the
  # multiplicity of repeated paired bootstrap structures, exactly as group means.
  count=np.bincount(keys);xs=np.bincount(keys,weights=x);ys=np.bincount(keys,weights=y)
  x-=xs[keys]/count[keys];y-=ys[keys]/count[keys]
 return ols(x,y)

def aggregate():
 ms=load(E/'control/models.json');rows=[];statuses=[]
 for m in ms:
  slopes={}
  for kind in ['train','validate']:
   ids=load(m['split'])[kind];data=[]
   for sid in ids:
    file=E/'models'/m['id']/kind/f'{ids.index(sid)//50:03d}'/'structures'/f'{sid}.npz'
    with np.load(file) as a:data.append({k:a[k].copy() for k in a.files})
   errors=np.array([r['spin_errors'][:,1:].mean(axis=0) for r in data]);rng=np.random.default_rng(20261027);draws=rng.integers(0,len(data),(2000,len(data)))
   for cat in (['Cr_d','I_p'] if m['material']=='CrI3' else ['Ni_d']):
    sub=[];group_lookup={}
    for r in data:
     mask=r['categories']==cat;group_codes=np.array([group_lookup.setdefault((str(r['structure'].item()).split('_')[0],int(a)),len(group_lookup)) for a in r['atoms'][mask]],dtype=int)
     sub.append({**r,**{k:r[k][mask] for k in ['dft','model','atoms']},'group_codes':group_codes})
    val=fit(sub,m['material']);boot=np.array([fit([sub[i] for i in ix],m['material']) for ix in draws]);assert np.isfinite(boot).all()
    ci=np.quantile(boot,[.025,.975],axis=0);row=dict(model=m['id'],split=kind,category=cat,structures=len(ids))
    for j,name in enumerate(['slope','R2','residual_RMS_eV','intercept_eV']):row.update({name:float(val[j]),name+'_low':float(ci[0,j]),name+'_high':float(ci[1,j])})
    for j,name in enumerate(['spin_full_onsite_MAE_eV','spin_d_MAE_eV','scalar_full_onsite_MAE_eV','scalar_d_MAE_eV']):
     row.update({name:float(errors[:,j].mean()),name+'_low':float(np.quantile(errors[draws,j].mean(axis=1),.025)),name+'_high':float(np.quantile(errors[draws,j].mean(axis=1),.975))})
    rows.append(row)
    if cat!='I_p':slopes[kind]=val[0]
  status='拟合或表达能力问题' if slopes['train']<=.8 else '泛化问题' if slopes['train']>=.9 and slopes['validate']<=.8 else '混合';statuses.append(dict(model=m['id'],verdict=status,train_slope=float(slopes['train']),val_slope=float(slopes['validate'])))
 import csv
 with (E/'metrics.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 save(E/'verdicts.json',statuses)
 def cell(r,k,scale=1):return f"{r[k]*scale:.6g} [{r[k+'_low']*scale:.6g}, {r[k+'_high']*scale:.6g}]"
 text='结论：'+ '；'.join(r['model']+'：'+r['verdict'] for r in statuses)+'。\n\n所有区间为2000次结构配对bootstrap 95%区间。CrI3已去几何/原子组均值；I p作为附列，不参与主判读。\n\n|模型|split|块|斜率 [95% CI]|R²|残差RMS (meV)|磁性完整onsite自旋MAE (meV)|磁性d自旋MAE (meV)|\n|---|---|---|---|---|---|---|---|\n'
 for r in rows:text+='|'+'|'.join([r['model'],r['split'],r['category'],cell(r,'slope'),cell(r,'R2'),cell(r,'residual_RMS_eV',1000),cell(r,'spin_full_onsite_MAE_eV',1000),cell(r,'spin_d_MAE_eV',1000)])+'|\n'
 text+='\n逐结构原始统计、截断记录及每模型首个训练结构审计输出见models/。OLS含截距；定义为自旋标量沿对应overlap投影；Ni d等于d迹/5（完整10×10迹/10）。不训练，不访问test。\n'
 (E/'report.md').write_text(text)
 update_handoff('onsite-shift-train-vs-val-20261027-v1','；'.join(x['model']+' '+x['verdict'] for x in statuses))

def update_handoff(name,conclusion):
 import fcntl
 with (R/'control/strategy-round1-handoff.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);file=R/'HANDOFF.md';text=file.read_text();prefix='- `'+name+'`：';line=prefix+conclusion+'。来源：`experiments/'+name+'/report.md`。'
  lines=text.splitlines();found=False
  for i,s in enumerate(lines):
   if s.startswith(prefix):lines[i]=line;found=True
  if not found:
   idx=next(i for i,s in enumerate(lines) if s.startswith('### 10-10'));lines[idx:idx]=['### 2026-10-27 训练策略第一轮实验索引','',line,'']
  file.write_text('\n'.join(lines)+'\n')
if __name__=='__main__':
 assert os.environ.get('SLURM_JOB_ID')
 if sys.argv[1]=='aggregate':aggregate()
 else:run(int(sys.argv[1]),sys.argv[2],int(os.environ['SLURM_ARRAY_TASK_ID']))
