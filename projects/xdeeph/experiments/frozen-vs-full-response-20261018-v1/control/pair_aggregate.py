from response_core import *

def regress(x,y):
 x=np.asarray(x);y=np.asarray(y);xc=x-x.mean();yc=y-y.mean();den=xc@xc
 if den<=1e-24:return None
 slope=float(xc@yc/den);intercept=float(y.mean()-slope*x.mean());rss=float(np.sum((y-intercept-slope*x)**2));sst=float(yc@yc);r2=float(1-rss/sst) if sst>1e-24 else None
 return dict(slope=slope,intercept_meV=intercept,R2=r2)
def intervals(x,y,groups=None):
 rng=np.random.default_rng(20261018);rows=[];x=np.asarray(x);y=np.asarray(y)
 if groups is not None:
  unique=np.unique(groups);ix=[np.flatnonzero(np.array(groups)==g) for g in unique]
  if len(ix)<4:return None
 for _ in range(2000):
  sel=rng.integers(0,len(x),len(x)) if groups is None else np.concatenate([ix[k] for k in rng.integers(0,len(ix),len(ix))]);r=regress(x[sel],y[sel])
  if r is not None:rows.append(r)
 return {key:([float(v) for v in np.quantile([r[key] for r in rows if r[key] is not None],[.025,.975])] if any(r[key] is not None for r in rows) else None) for key in ['slope','intercept_meV','R2']} if rows else None

def aggregate():
 inventory=json.loads((E/'geometry-inventory.json').read_text());pairs=list(csv.DictReader((E/'same-geometry-pairs.csv').open()));summary=[]
 for mi,m in enumerate(MS):
  mat=m['material'];paths=list((E/'pairs'/m['id']).glob('*/statistics.json'));base={}
  for q in paths:
   completion=q.parent/'completion.json';receipt=q.parent/'run/receipt.json'
   if not completion.exists() or not receipt.exists():continue
   if not json.loads(completion.read_text()).get('done') or not json.loads(receipt.read_text()).get('scratch_deleted'):continue
   d=json.loads(q.read_text());base[d['id1']]=d
  dftmodel=MS[0 if mat=='NiBr2' else 6]['id'];dftbase={}
  for q in (E/'pairs'/dftmodel).glob('*/statistics.json'):
   completion=q.parent/'completion.json';receipt=q.parent/'run/receipt.json'
   if not completion.exists() or not receipt.exists():continue
   if not json.loads(completion.read_text()).get('done') or not json.loads(receipt.read_text()).get('scratch_deleted'):continue
   d=json.loads(q.read_text());dftbase[d['id1']]=d
  expected=500 if mat=='NiBr2' else 980
  if len(base)!=expected or len(dftbase)!=expected:
   summary.append(dict(model=m['id'],material=mat,complete=False,model_endpoints=len(base),DFT_endpoints=len(dftbase),expected_endpoints=expected));continue
  indexed={};dindexed={}
  for sid,d in base.items():indexed[sid]=dict(zip(d['partners'],d['sources']['model']['frozen_energy_eV']))
  for sid,d in dftbase.items():dindexed[sid]=dict(zip(d['partners'],d['sources']['DFT']['frozen_energy_eV']))
  rows=[]
  for pair in pairs:
   if pair['material']!=mat:continue
   a,b=pair['id1'],pair['id2'];df=(dftbase[b]['sources']['DFT']['full_energy_eV']-dindexed[a][b])*1000;mod=(base[b]['sources']['model']['full_energy_eV']-indexed[a][b])*1000;rows.append(dict(id1=a,id2=b,geometry=int(pair['geometry']),angle_rms_deg=float(pair['angle_rms_deg']),DFT_relax_meV=df,model_relax_meV=mod))
  csvout(E/(m['id']+'-DFT-response.csv'),rows);x=np.array([r['DFT_relax_meV'] for r in rows]);y=np.array([r['model_relax_meV'] for r in rows]);g=np.array([r['geometry'] for r in rows]);r=regress(x,y);bs=intervals(x,y);geo=intervals(x,y,g);eligible=next(a['confirmatory_eligible'] for a in inventory['summary'] if a['material']==mat);judgement='未达到预注册几何组/结构对数量，描述性结果'
  if r is not None:
   judgement='模型学到了DFT的自洽响应' if bs['slope'][0]<=1<=bs['slope'][1] and r['R2']>.8 else '模型低估自洽响应' if bs['slope'][1]<1 else '未满足学到DFT自洽响应的标准'
   if not eligible:judgement+='（单几何内描述性比较，未达到确认性几何组门槛）'
  summary.append(dict(model=m['id'],material=mat,complete=True,pairs=len(rows),geometry_groups=len(set(g)),confirmatory_eligible=eligible,regression=r,CI95=bs,geometry_bootstrap_CI95=geo,judgement=judgement))
 save(E/'DFT-summary.json',summary);return summary
if __name__=='__main__':aggregate()
