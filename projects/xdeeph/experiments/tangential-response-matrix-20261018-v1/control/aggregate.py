"""Structure-paired summaries; no inference and no old-result writes."""
import json,csv,hashlib,shutil
from pathlib import Path
import numpy as np
E=Path(__file__).resolve().parents[1];C=E/'control';R=E.parents[1];O=R/'experiments/lkag-exchange-20261017-v1'
def load(p):return json.loads(p.read_text())
def save(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def write(p,rows):
 with p.open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
 return h.hexdigest()
def old(m,s,n):
 for phase in ['full','pilot']:
  p=O/'noncollinear'/phase/m['id']/s/n/'result.json'
  if p.exists():return load(p)
 raise FileNotFoundError((m['id'],s,n))
def current(m,s,n):
 for phase in ['pilot','full']:
  root=E/phase/m['id']/s
  if (root/'completion.json').exists():
   p=root/n/('result-final.json' if phase=='pilot' else 'result.json')
   return load(p)
 raise FileNotFoundError((m['id'],s,n))
def ci(v):return np.percentile(v,[2.5,97.5]).tolist()
def fmt(x):return f'{x:.6g}'
def fmtci(x,interval):return f'{fmt(x)} [{fmt(interval[0])}, {fmt(interval[1])}]'
def run():
 ms=load(C/'models.json');sel=load(C/'selection.json');rng=np.random.default_rng(20261018);ix=rng.integers(0,4,(2000,4));structures=[];torques=[];components=[];blocks=[];judgements=[];signed=[]
 for m in ms:
  records=[];matrix_d=[];matrix_p=[]
  for ss in sel[m['material']]['selected']:
   s=ss['id'];d=current(m,s,'DFT');p=current(m,s,'model');kd,kp=np.array(d['K_meV']),np.array(p['K_meV']);td,tp=np.array(d['torque_meV']),np.array(p['torque_meV']);nd=np.linalg.norm(td,axis=1);nt=np.linalg.norm(tp,axis=1);err=np.linalg.norm(tp-td,axis=1);rels=err/np.maximum(nd,1e-12);angles=np.degrees(np.arccos(np.clip(np.sum(tp*td,axis=1)/np.maximum(nd*nt,1e-24),-1,1)))
   matrix_d.append(kd);matrix_p.append(kp)
   a,b=old(m,s,'DFT'),old(m,s,'model');jd=a['J13_meV'] if m['material']=='NiBr2' else a['J_meV'][0];jp=b['J13_meV'] if m['material']=='NiBr2' else b['J_meV'][0]
   diag=lambda k:np.array([k[2*i:2*i+2,2*i:2*i+2] for i in range(len(td))])
   dd,dp=diag(kd),diag(kp);dn=np.linalg.norm(dd,axis=(1,2));pn=np.linalg.norm(dp,axis=(1,2));de=np.linalg.norm(dp-dd,axis=(1,2))
   v=dict(material=m['material'],model=m['id'],structure=s,J_DFT_meV=jd,J_model_meV=jp,J_relative_error=abs(jp/jd-1),J_absolute_error_meV=abs(jp-jd),K_relative_Frobenius=float(np.linalg.norm(kp-kd)/np.linalg.norm(kd)),K_absolute_Frobenius_meV=float(np.linalg.norm(kp-kd)),K_DFT_norm_meV=float(np.linalg.norm(kd)),K_model_norm_meV=float(np.linalg.norm(kp)),Kii_DFT_scale_meV=float(dn.mean()),Kii_model_scale_meV=float(pn.mean()),Kii_absolute_error_meV=float(de.mean()),Kii_relative_error=float(np.median(de/np.maximum(dn,1e-12))),torque_DFT_scale_meV=float(np.median(nd)),torque_model_scale_meV=float(np.median(nt)),torque_absolute_error_meV=float(np.median(err)),torque_relative_error=float(np.median(rels)),torque_angle_deg=float(np.median(angles)),k=max(d['k'],p['k']))
   structures.append(v);records.append(v)
   for j,atom in enumerate(d['atoms']):
    torques.append(dict(material=m['material'],model=m['id'],structure=s,atom=atom,DFT_a=td[j,0],DFT_b=td[j,1],model_a=tp[j,0],model_b=tp[j,1],DFT_norm_meV=nd[j],absolute_error_meV=err[j],relative_error=rels[j],angle_deg=angles[j]))
   for j,bd in enumerate(d['blocks']):
    bp=p['blocks'][j]
    for a0 in range(2):
     for b0 in range(2):blocks.append(dict(material=m['material'],model=m['id'],structure=s,i=bd['i'],j=bd['j'],a=a0,b=b0,DFT_meV=bd['K_meV'][a0][b0],model_meV=bp['K_meV'][a0][b0]))
  x=lambda key:np.array([v[key] for v in records]);disp=lambda a:float(np.ptp(a)/max(abs(np.mean(a)),1e-12))
  def significant(a):
   interval=ci(a[ix].mean(1));return not (interval[0]<=0<=interval[1]) and disp(a)<=.30,interval
  md,mp=np.array(matrix_d),np.array(matrix_p);significant_local_failures=[];all_signed_within_10=True
  for i in range(md.shape[1]):
   for j in range(md.shape[2]):
    ad,ap=md[:,i,j],mp[:,i,j];esig,eci=significant(ad)
    stat=ap[ix].mean(1)/ad[ix].mean(1) if esig else abs(ap-ad)[ix].mean(1)
    point=float(ap.mean()/ad.mean()) if esig else float(abs(ap-ad).mean())
    if esig and abs(point-1)>=.1:all_signed_within_10=False
    interval=ci(stat)
    signed.append(dict(material=m['material'],model=m['id'],i=i//2,a=i%2,j=j//2,b=j%2,DFT_mean_meV=float(ad.mean()),DFT_CI_low=eci[0],DFT_CI_high=eci[1],DFT_dispersion=disp(ad),significant=esig,metric='model/DFT' if esig else 'absolute error meV',value=point,CI_low=interval[0],CI_high=interval[1]))
    if i//2==j//2 and esig and np.median(abs(ap-ad)/np.maximum(abs(ad),1e-12))>.2:significant_local_failures.append([i,j])
  jds=x('J_DFT_meV');jms=x('J_model_meV');jsig,jci=significant(jds)
  js=jms[ix].mean(1)/jds[ix].mean(1) if jsig else np.abs(jms-jds)[ix].mean(1);jpoint=float(jms.mean()/jds.mean()) if jsig else float(np.mean(abs(jms-jds)))
  metrics=[('J','model/DFT' if jsig else 'absolute error meV',jpoint,ci(js),jsig,disp(jds))]
  for name in ['D','Γ']:metrics.append((name,'NA: noncollinear tensor unidentifiable',None,None,False,None))
  ksig,_=significant(x('Kii_DFT_scale_meV'));tsig,_=significant(x('torque_DFT_scale_meV'))
  metrics.append(('K_ii (local curvature)','absolute block Frobenius error meV',float(x('Kii_absolute_error_meV').mean()),ci(x('Kii_absolute_error_meV')[ix].mean(1)),ksig,disp(x('Kii_DFT_scale_meV'))))
  tv=x('torque_relative_error') if tsig else x('torque_absolute_error_meV');metrics.append(('torque','median relative vector error' if tsig else 'median absolute vector error meV',float(np.median(tv)),ci(np.median(tv[ix],axis=1)),tsig,disp(x('torque_DFT_scale_meV'))))
  metrics.append(('full K Frobenius','relative Frobenius error',float(x('K_relative_Frobenius').mean()),ci(x('K_relative_Frobenius')[ix].mean(1)),True,None))
  for name,typ,pt,interval,sig,dis in metrics:components.append(dict(material=m['material'],model=m['id'],component=name,metric=typ,value=pt,CI95=interval,significant=sig,DFT_structure_dispersion=dis))
  hidden=jsig and abs(jpoint-1)<.05 and (bool(significant_local_failures) or (tsig and np.median(x('torque_relative_error'))>.2) or np.mean(x('K_relative_Frobenius'))>3*np.mean(x('J_relative_error')))
  triggers=[]
  if significant_local_failures:triggers.append('K_ii局域曲率')
  if tsig and np.median(x('torque_relative_error'))>.2:triggers.append('局域转矩')
  if np.mean(x('K_relative_Frobenius'))>3*np.mean(x('J_relative_error')):triggers.append('完整K Frobenius')
  judgements.append(dict(model=m['id'],J_significant=jsig,DFT_J_CI95=jci,J_dispersion=disp(jds),masked=bool(hidden),K_vs_J_error_factor=float(np.mean(x('K_relative_Frobenius'))/np.mean(x('J_relative_error'))),torque_relative_error_median=float(np.median(x('torque_relative_error'))),torque_relative_error_CI95=ci(np.median(x('torque_relative_error')[ix],axis=1)),torque_angle_deg_median=float(np.median(x('torque_angle_deg'))),torque_angle_deg_CI95=ci(np.median(x('torque_angle_deg')[ix],axis=1)),torque_significant=tsig))
  judgements[-1].update(masked_components=triggers if hidden else [],significant_local_failures=significant_local_failures)
  judgements[-1]['no_masking_identifiable_components']=bool(not hidden and all_signed_within_10 and (not jsig or abs(jpoint-1)<.1) and tsig and np.median(x('torque_relative_error'))<.1)
  judgements[-1].update(torque_absolute_error_meV_median=float(np.median(x('torque_absolute_error_meV'))),torque_absolute_error_CI95=ci(np.median(x('torque_absolute_error_meV')[ix],axis=1)))
  if not jsig:judgements[-1]['K_vs_J_error_factor']=None
 for v in structures:
  if not next(j for j in judgements if j['model']==v['model'])['J_significant']:v['J_relative_error']=None
 write(E/'structure-metrics.csv',structures);write(E/'torques.csv',torques);write(E/'cell-tangent-blocks.csv',blocks);write(E/'signed-component-summary.csv',signed);save(E/'component-summary.json',components);save(E/'judgements.json',judgements)
 rows=['| 材料 | 模型 | 分量 | 指标 | 值 [95% CI] |','|---|---|---|---|---|']
 for v in components:rows.append(f"| {v['material']} | {v['model']} | {v['component']} | {v['metric']} | "+(fmtci(v['value'],v['CI95']) if v['value'] is not None else 'NA')+' |')
 masked=[v['model']+'（'+', '.join(v['masked_components'])+'）' for v in judgements if v['masked']];sent1=('预设门槛下，标量 J 掩盖了可识别的切向磁响应误差，满足门槛的模型及分量为 '+', '.join(masked)+'。') if masked else '本实验未能按显著性门槛确证“标量 J 掩盖其他误差”；完整 K 与转矩的逐模型误差及限制见下表。'
 if not masked and all(v['no_masking_identifiable_components'] for v in judgements):sent1='对本实验可识别且显著的切向响应分量，按预设门槛没有发现标量 J 掩盖其他误差；D、Γ及独立单离子项未被识别，无法据此判断所有磁响应。'
 sent2='局域转矩的逐模型中位向量误差为 '+ '; '.join(v['model']+' '+(fmtci(v['torque_relative_error_median'],v['torque_relative_error_CI95'])+'（相对）' if v['torque_significant'] else fmtci(v['torque_absolute_error_meV_median'],v['torque_absolute_error_CI95'])+' meV（DFT离散超限，只报绝对误差）') for v in judgements)+'。'
 text=sent1+'\n\n'+sent2+'\n\n'+'\n'.join(rows)+'\n\n约束 DFT 中真实转矩被约束场平衡，而数据里没有约束场。所以本实验只检验模型 H 是否复现 DFT H 的冻结场响应，不检验这些响应是否就是物理磁响应。\n\n全部8参考明显非共线，D、Γ、单离子项和对称性强制D=0无法由本实验唯一识别；K_ii仅为局域曲率。完整K是当前周期胞q=0矩阵，包含所有磁性位点及对角块；逐周期像近邻切向块及其谱见v1原结果，不能将胞求和块当成单条键。\n\n步长0.02/0.01/0.005 rad，最终取0.005。能量中心差分、HF转矩、K对称残差及k检查保存在逐任务JSON。bootstrap按4个结构配对2000次、seed20261018；区间不代表材料总体。主表显著性受DFT跨零及极差/|均值|>30%限制。\n\n逐结构完整K Frobenius误差与J误差见structure-metrics.csv；逐位点转矩及夹角见torques.csv；完整块元素与本征值见逐任务result JSON。CPU/fp64/bs=1，无训练、无DFT、无搜索。\n'
 text+='\n| 模型 | 转矩方向中位夹角 ° [95% CI] | K误差/J误差倍数 |\n|---|---|---|\n'
 for v in judgements:text+='| '+v['model']+' | '+fmtci(v['torque_angle_deg_median'],v['torque_angle_deg_CI95'])+' | '+(fmt(v['K_vs_J_error_factor']) if v['K_vs_J_error_factor'] is not None else 'NA: J不显著')+' |\n'
 text+='\n离散度口径的初始误写及首次pilot结果前的勘误见control/predeclared-clarification.md，统一按用户36.96%所对应的极差/|均值|；带符号矩阵元素的显著性及比值/绝对误差见signed-component-summary.csv；K_ii不以正定范数绕过跨零门槛。对称性零点无法确证的原因见symmetry-zeros.json。\n'
 (E/'report.md').write_text(text)
 before=load(C/'sha256-before.json');after={p:sha(Path(p)) for p in before};changed=[p for p in before if before[p]!=after[p]];save(C/'sha256-after.json',dict(all_unchanged=not changed,changed=changed,files=after));assert not changed,changed
 size=sum(p.stat().st_size for p in E.rglob('*') if p.is_file());assert size<10*2**30
 save(C/'disk-after.json',dict(free_bytes=shutil.disk_usage('/share').free,experiment_bytes=size));save(E/'completion.json',dict(done=True,status='complete_with_identifiability_limits',model_structure_pairs=40,materials=2,structures_per_material=4,unidentifiable=['D','Gamma','single-ion anisotropy'],protected_inputs_unchanged=True,share_new_bytes=size,cpu_only=True,fp64=True,batch_size=1,training=False,DFT_run=False,hyperparameter_search=False,HANDOFF_modified=False))
if __name__=='__main__':run()
