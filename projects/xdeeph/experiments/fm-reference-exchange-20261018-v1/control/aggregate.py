import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLCONFIGDIR='/tmp/fm-mpl',PYTHONDONTWRITEBYTECODE='1')
import json,csv,hashlib,math
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
E=Path(__file__).resolve().parents[1];C=E/'control';R=E.parents[1];OLD=R/'experiments/lkag-exchange-20261017-v1'
MS=json.loads((C/'models.json').read_text());SEL=json.loads((C/'selection.json').read_text());OS=json.loads((OLD/'control/selection.json').read_text())
def load(p):return json.loads(p.read_text())
def save(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def csvout(p,rows):
 if not rows:return
 with p.open('w') as f:w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)));w.writeheader();w.writerows(rows)
def ci(v):return np.percentile(v,[2.5,97.5],axis=0).tolist()
def fmt(v,d=4):
 if v is None:return 'NA'
 return f'{v:.{d}g}'
def interval(x,b):return fmt(x)+' ['+', '.join(fmt(v) for v in b)+']'
# Three triangular shells with all ordered neighbours, a=1.
shells=[]
for target in [1.,3.,4.]:
 shell=[]
 for i in range(-3,4):
  for j in range(-3,4):
   d=np.array([i+j/2,j*np.sqrt(3)/2])
   if abs(d@d-target)<1e-12:shell.append(d)
 assert len(shell)==6;shells.append(np.array(shell))
K=np.array([2/3,0.]);M=np.array([.5,1/(2*np.sqrt(3))]);verts=np.array([K,M]);grid=np.array([u*K+v*M for u in np.linspace(0,1,81) for v in np.linspace(0,1,81) if u+v<=1+1e-12]);basis=np.array([np.cos(2*np.pi*grid@d.T).sum(1) for d in shells]).T
cache={}
def spiral(J):
 key=tuple(np.round(J,13))
 if key in cache:return cache[key]
 J=np.array(J);vals=-basis@J
 def fun(q):return float(-sum(j*np.cos(2*np.pi*d@q).sum() for j,d in zip(J,shells)))
 def jac(q):return sum(j*(2*np.pi*np.sin(2*np.pi*d@q))@d for j,d in zip(J,shells))
 cons=[{'type':'ineq','fun':lambda q:q[1],'jac':lambda q:np.array([0.,1.])},{'type':'ineq','fun':lambda q:q[0]/np.sqrt(3)-q[1],'jac':lambda q:np.array([1/np.sqrt(3),-1.])},{'type':'ineq','fun':lambda q:2/3-q[0]-q[1]/np.sqrt(3),'jac':lambda q:np.array([-1.,-1/np.sqrt(3)])}]
 candidates=[(fun(q),q) for q in [np.zeros(2),K,M]]
 for q in grid[np.argsort(vals)[:8]]:
  rr=minimize(fun,q,jac=jac,method='SLSQP',constraints=cons,bounds=[(0,2/3),(0,1/(2*np.sqrt(3)))],options={'ftol':1e-12,'maxiter':200})
  if rr.success and all(c['fun'](rr.x)>=-1e-8 for c in cons):candidates.append((rr.fun,rr.x))
 best=min(v for v,q in candidates);eq=[(v,q) for v,q in candidates if v-best<1e-9];energy,q=min(eq,key=lambda t:np.linalg.norm(t[1]));q=np.array(q);rad=float(np.linalg.norm(q));angle=float(np.rad2deg(np.arctan2(q[1],q[0]))) if rad>1e-7 else 0.
 if fun(np.zeros(2))-energy<1e-9:q=np.zeros(2);rad=0.;angle=0.;energy=fun(q)
 assert energy<=float(vals.min())+1e-7
 out=dict(q_cart_2pi_over_a=q.tolist(),q_abs_2pi_over_a=rad,angle_from_Gamma_K_deg=angle,direction='Gamma' if rad==0 else ('Gamma-K' if abs(angle)<1e-3 else ('Gamma-M' if abs(angle-30)<1e-3 else 'interior')),delta_E_meV_per_atom=float(energy-fun(np.zeros(2))),grid_minimum_energy=float(vals.min()),optimized_energy=float(energy),grid_validation_passed=True)
 cache[key]=out;return out

def oldpath(mi,si):
 m=MS[mi];return OLD/'noncollinear'/('pilot' if mi in [0,8] and si==0 else 'full')/m['id']/OS[m['material']]['selected'][si]['id']
def getresult(mi,si,ref,name):
 m=MS[mi];mat=m['material']
 if ref=='history':path=oldpath(mi,si)/name/'result.json'
 else:path=E/'tasks/full'/m['id']/SEL[mat]['selected'][si]['id']/ref/name/'result.json'
 assert path.exists(),path
 r=load(path);assert r['converged'];return r,str(path)
def main():
 for mi,m in enumerate(MS):
  for si in range(4):assert load(E/'tasks/full'/m['id']/SEL[m['material']]['selected'][si]['id']/'completion.json')['done']
 rng=np.random.default_rng(20261018);draw=rng.integers(0,4,(2000,4));rows=[];summary=[];ratio_tests=[];regress=[];sources={};protected=load(C/'sha256-start.json')
 for mi,m in enumerate(MS):
  mat=m['material'];names=['model']+(['DFT'] if mi in [0,8] else [])
  for name in names:
   source='DFT' if name=='DFT' else m['id'];regrecords=[]
   for ref in (['A','history'] if name=='DFT' else ['A','history','FMz','FMx']):
    data=[]
    for si in range(4):
     r,path=getresult(mi,si,ref,name);sources[path]=hashlib.sha256(Path(path).read_bytes()).hexdigest();s=(OS if ref=='history' else SEL)[mat]['selected'][si];score=next((v for v in SEL[mat]['ranking'] if v['id']==s['id']),s)
     rr=dict(material=mat,source=source,reference=ref,structure=s['id'],alignment=score['alignment'],mean_angle_deg=score.get('mean_angle_deg'),J1=r['J_meV'][0],J2=r['J_meV'][1],J3=r['J_meV'][2],J3_over_J1=r['J_meV'][2]/r['J_meV'][0] if abs(r['J_meV'][0])>1e-15 else None,torque_rms_meV=r['torque_rms_meV'],residual=r['residual_mean'],k=r['k'],contour=r['contour'],result_path=path,**spiral(r['J_meV']));data.append(rr);rows.append(rr)
     if ref in ['A','history']:regrecords.append(rr)
    J=np.array([[r['J1'],r['J2'],r['J3']] for r in data]);mean=J.mean(0);bs=J[draw].mean(1);q=spiral(mean);bq=[spiral(x) for x in bs];rat=mean[2]/mean[0] if abs(mean[0])>1e-15 else None;br=np.divide(bs[:,2],bs[:,0],out=np.full(2000,np.nan),where=abs(bs[:,0])>1e-15);ratci=ci(br) if np.isfinite(br).all() else None
    tor=float(np.mean([r['torque_rms_meV'] for r in data]));res=float(np.mean([r['residual'] for r in data]));gate=None
    if ref.startswith('FM'):
     most=getresult(mi,0,'A','model')[0]['torque_rms_meV'];gate=all(r['torque_rms_meV']<.1*most for r in data)
     for rr in data:rr['FM_torque_gate']=rr['torque_rms_meV']<.1*most
    summary.append(dict(material=mat,source=source,reference=ref,J_meV=mean.tolist(),J_ci95=ci(bs),J3_over_J1=rat,J3_over_J1_ci95=ratci,**q,q_abs_ci95=ci([x['q_abs_2pi_over_a'] for x in bq]),q_cart_ci95=ci([x['q_cart_2pi_over_a'] for x in bq]),angle_from_Gamma_K_ci95=ci([x['angle_from_Gamma_K_deg'] for x in bq]),delta_E_ci95=ci([x['delta_E_meV_per_atom'] for x in bq]),torque_rms_meV=tor,torque_ci95=ci(np.array([r['torque_rms_meV'] for r in data])[draw].mean(1)),residual=res,residual_ci95=ci(np.array([r['residual'] for r in data])[draw].mean(1)),J1_bootstrap_crosses_zero=bool(np.min(bs[:,0])<=0<=np.max(bs[:,0])),FM_torque_gate=gate,physical_conclusion_allowed=gate is not False,n=4))
   # Collapse repeated A/history observations at identical structures before cluster resampling.
   for sensitivity in ['all','exclude129'] if mat=='NiBr2' else ['all']:
    ids=sorted({r['structure'] for r in regrecords if not (sensitivity=='exclude129' and r['structure']=='129')});xx=[];yy=[]
    for sid in ids:
     rr=[r for r in regrecords if r['structure']==sid];xx.append(rr[0]['alignment']);yy.append(np.mean([[r['J1'],r['J2'],r['J3']] for r in rr],0))
    x=np.array(xx);y=np.array(yy);ix=rng.integers(0,len(x),(2000,len(x)));xb=x[ix];yb=y[ix];xc=xb-xb.mean(1)[:,None];den=(xc**2).sum(1);valid=den>1e-15;slopes=(xc[valid,:,None]*(yb[valid]-yb[valid].mean(1)[:,None,:])).sum(1)/den[valid,None];slope=((x-x.mean())[:,None]*(y-y.mean(0))).sum(0)/((x-x.mean())**2).sum();bounds=np.array(ci(slopes))
    for n in range(3):regress.append(dict(material=mat,source=source,sensitivity=sensitivity,coefficient='J'+str(n+1),slope_meV_per_alignment=float(slope[n]),ci95_low=float(bounds[0,n]),ci95_high=float(bounds[1,n]),excludes_zero=bool(bounds[0,n]*bounds[1,n]>0),unique_structures=len(ids),records=len(regrecords),valid_bootstrap=int(valid.sum())))
 # Paired model/DFT ratios for each of four A structures.
 for mi,m in enumerate(MS):
  mod=np.array([[r['J1'],r['J2'],r['J3']] for r in rows if r['source']==m['id'] and r['reference']=='A']);df=np.array([[r['J1'],r['J2'],r['J3']] for r in rows if r['material']==m['material'] and r['source']=='DFT' and r['reference']=='A']);ratio=mod.mean(0)/df.mean(0);br=mod[draw].mean(1)/df[draw].mean(1)
  ratio_tests.append(dict(material=m['material'],model=m['id'],ratio=ratio.tolist(),ci95=ci(br),passed_each=(abs(ratio-1)<.05).tolist(),all_passed=bool(np.all(abs(ratio-1)<.05))))
 save(E/'summary.json',summary);save(E/'model-dft-comparison.json',ratio_tests);save(E/'q-numerical-validation.json',dict(grid_nodes=len(grid),unique_J_calculations=len(cache),all_grid_validation_passed=all(v['grid_validation_passed'] for v in cache.values()),Gamma_K=K.tolist(),Gamma_M=M.tolist(),shell_vectors=[s.tolist() for s in shells],energy_convention='ordered pairs; six directed neighbours per triangular shell'))
 # Normalize nested fields for CSV.
 csvout(E/'per-structure.csv',[{k:json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in row.items()} for row in rows]);csvout(E/'regression.csv',regress)
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(2,4,figsize=(16,8))
 for a,mat in enumerate(['NiBr2','CrI3']):
  for source in ['DFT']+[m['id'] for m in MS if m['material']==mat]:
   rr=[r for r in rows if r['material']==mat and r['source']==source and r['reference'] in ['A','history']]
   for k in range(4):
    col=['J1','J2','J3','residual'][k];line=axes[a,k].plot([r['alignment'] for r in rr],[r[col] for r in rr],'.',label=source,alpha=.8)[0]
    for r in rr:axes[a,k].scatter(r['alignment'],r[col],marker='o' if r['reference']=='A' else 'x',color=line.get_color(),s=25)
    axes[a,k].set(xlabel='Alignment |mean unit moment|',ylabel=col+(' (meV)' if k<3 else ''),title=mat)
 axes[0,0].legend(fontsize=6);axes[1,0].legend(fontsize=6);fig.tight_layout();fig.savefig(E/'J-vs-alignment.png',dpi=170);plt.close(fig)
 allpass=all(r['all_passed'] for r in ratio_tests);vary=[r for r in regress if r['sensitivity']=='all' and r['excludes_zero']];ni=next(s for s in summary if s['source']=='DFT' and s['material']=='NiBr2' and s['reference']=='A');cr=[s for s in summary if s['material']=='CrI3'];crzero=all(s['q_abs_2pi_over_a']==0 for s in cr);fmfail=[s for s in summary if s['FM_torque_gate'] is False];nifm=[s for s in summary if s['material']=='NiBr2' and s['reference'].startswith('FM')];fmq=[min(s['q_abs_ci95'][0] for s in nifm),max(s['q_abs_ci95'][1] for s in nifm)];fmr=[min(s['J3_over_J1_ci95'][0] for s in nifm),max(s['J3_over_J1_ci95'][1] for s in nifm)]
 lines=[f"近共线参考实际仍明显非共线，A的全部模型逐壳5%一致性判据{'全部通过' if allpass else '未全部通过'}（各模型见下表）。",f"按唯一结构聚类bootstrap回归，{len(vary)}/{sum(r['sensitivity']=='all' for r in regress)}项斜率95%区间不含0；这只检验现有小样本参考态依赖，不能据此保证Heisenberg外推。",f"NiBr2 A/DFT的三角模型q*模长={interval(ni['q_abs_2pi_over_a'],ni['q_abs_ci95'])} (2π/a)，J3/J1={interval(ni['J3_over_J1'],ni['J3_over_J1_ci95'])}，NiBr2各模型FM预测的95%区间包络为q*∈{fmq}、J3/J1∈{fmr}（各组区间见表，未过转矩门槛者不作结论）；CrI3三角代理对照{'全部给出q*=0' if crzero else '并非全部给出q*=0'}，{len(fmfail)}组FM转矩门槛失败。",'', '若summary.json中J1_bootstrap_crosses_zero为真，J3/J1比值区间只作为有限样本percentile诊断，不作稳定比值解释。所有区间为按4个结构配对bootstrap2000次、seed20261018的95%percentile区间。q区间是极小值位置的样本分布区间，不是波矢测量误差。模型间不合并抽样。', '', '回归同时跨不同几何及磁矩构型，斜率是参考态相关性，不能隔离共线度的因果效应；n很小，不含0也不能证明Heisenberg不足的唯一原因。若J明显随参考态变化，所有q预测均须加注局域响应及纯Heisenberg限制。A使用当前validation/test内最共线4结构，并非真正FM。A与历史部分重复，因此8条图示记录不是8个独立参考点；回归先按结构合并重复记录，报告unique_structures。Ni历史129越界，仅旧值对照；exclude129敏感性结果见regression.csv。严格FM模型推理保持配体磁矩不变且有SOC，有限转矩可能来自配体交换场/SOC及模型外推；不能预设必为零。', '', '冻结场、J定义、收敛门槛和壳层直接复用v1正式实现，符号E=−Σ有序对Jij ei·ej。主表的ΔE为有序对三角模型能量/磁性原子。CrI3实际蜂窝晶格壳配位为3/6/3，本表q是用户指定三角代理（6/6/6），并非真实CrI3晶格预测；非零q可由负J或竞争交换及代理晶格改变配位导致，不能直接判真实基态非FM。', '', '|材料|来源|参考|J1 [95%CI]|J2 [95%CI]|J3 [95%CI]|J3/J1 [95%CI]|q*模长 [95%CI] (2π/a)|方向/偏Γ–K角|ΔE [95%CI] meV/原子|转矩RMS meV|投影残差|FM门槛|','|---|---|---|---|---|---|---|---|---|---|---|---|---|']
 for s in summary:
  jc=np.array(s['J_ci95']);j=[interval(v,jc[:,i]) for i,v in enumerate(s['J_meV'])];lines.append('|'+ '|'.join([s['material'],s['source'],s['reference'],*j,interval(s['J3_over_J1'],s['J3_over_J1_ci95']),interval(s['q_abs_2pi_over_a'],s['q_abs_ci95']),s['direction']+'/'+fmt(s['angle_from_Gamma_K_deg'])+'°',interval(s['delta_E_meV_per_atom'],s['delta_E_ci95']),interval(s['torque_rms_meV'],s['torque_ci95']),interval(s['residual'],s['residual_ci95']),'NA' if s['FM_torque_gate'] is None else ('通过' if s['FM_torque_gate'] else '失败：q仅诊断')])+'|')
 lines+=['','模型A/DFT比值（J1/J2/J3，均值比值逐壳判据）：','','|模型|比值|95%区间（逐壳）|全部<5%|','|---|---|---|---|']
 for t in ratio_tests:lines.append(f"|{t['model']}|{t['ratio']}|{t['ci95']}|{t['all_passed']}|")
 lines+=['','![J和残差随共线程度变化](J-vs-alignment.png)','','A/历史每材料各8条标记：圆圈A、叉号历史。重复点在相同横坐标重合；不同模型用颜色区分。完整回归及剔除129敏感性区间见regression.csv。','',f"复现：{json.dumps(load(E/'tasks/reproduce'/MS[0]['id']/'129/reproduction.json'),ensure_ascii=False)}",'', 'B为模型预测，没有DFT对照；所有未过FM转矩门槛的q不作物理结论。即使通过，残差和参考态依赖仍限制纯J1–J2–J3预测。未做实验或文献一致性判断。完整q笛卡尔分量及bootstrap区间见summary.json，单结构见per-structure.csv。']
 # Verify protected source contents and task-level protection results before claiming complete.
 end={};changed=[]
 for path,before in protected.items():
  h=hashlib.sha256();
  with Path(path).open('rb') as f:
   for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
  end[path]=h.hexdigest()
  if end[path]!=before:changed.append(path)
 save(C/'sha256-end.json',dict(all_unchanged=not changed,changed=changed,files=end,result_sources=sources));assert not changed,changed
 for path in (E/'tasks').glob('**/completion.json'):assert load(path)['done']
 size=sum(f.stat().st_size for f in E.rglob('*') if f.is_file());assert size<10*2**30
 import shutil
 disk=shutil.disk_usage('/share');lines+=['',f'保护核验：开始/结束SHA256 {len(end)}文件全部一致；任务各自保护额外S及输入。新增持久文件{size/2**20:.2f} MiB，/share结束可用{disk.free/2**30:.2f} GiB。所有新中间H删除收据见tasks/**/run/receipt.json，旧文件未删除。']
 (E/'report.md').write_text('\n'.join(lines)+'\n');save(E/'completion.json',dict(status='complete',done=True,CPU=True,fp64=True,batch_size=1,trained=False,DFT_run=False,literature_search=False,reproduction_passed=True,pilot_passed=True,full_model_structure_tasks=40,bootstrap=2000,model_DFT_all_passed=allpass,FM_torque_failed_groups=len(fmfail),sha256_all_unchanged=True,share_added_bytes=size,share_free_bytes=disk.free,report=str(E/'report.md'),limitations=['A references remain noncollinear','overlap with historical references; cluster by unique structure','CrI3 triangular proxy is not honeycomb ground state','FM predictions without DFT; failed torque gate prohibits conclusions']))
if __name__=='__main__':main()
