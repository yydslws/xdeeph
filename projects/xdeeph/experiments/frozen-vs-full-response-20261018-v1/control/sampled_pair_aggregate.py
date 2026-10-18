from response_core import *
from pair_sampling import PAIR_MODELS
from pair_aggregate import regress,intervals
from sampled_pairs import cache_path,cache_key

def summarize(mi,stage):
 m=MS[mi];mat=m['material'];selected=list(csv.DictReader((C/f'pairs-sampled-{mat}-{stage}.csv').open()));combined={};sources=['model','DFT'];dftmi=0 if mat=='NiBr2' else 8
 for source,index in [('model',mi),('DFT',dftmi)]:
  data={};model=MS[index]
  for ph in ([500] if stage==500 else [500,2000]):
   tasks=json.loads((C/f'pair-tasks-{mat}-{ph}.json').read_text())
   for task in tasks:
    root=E/f'pairs-{ph}'/model['id']/task['id'];comp=root/'completion.json';receipt=root/'run/receipt.json'
    if not comp.exists() or not receipt.exists() or not json.loads(comp.read_text()).get('done') or not json.loads(receipt.read_text()).get('scratch_deleted'):return dict(model=m['id'],material=mat,included=True,complete=False,stage=stage,pairs_expected=len(selected),waiting_for=str(root))
   for q in (E/f'pairs-{ph}'/model['id']).glob('*/statistics.json'):
    comp=q.parent/'completion.json';receipt=q.parent/'run/receipt.json'
    if not comp.exists() or not receipt.exists() or not json.loads(comp.read_text()).get('done') or not json.loads(receipt.read_text()).get('scratch_deleted'):continue
    d=json.loads(q.read_text())
    for target,ee in zip(d['partners'],d['sources'][source]['frozen_energy_eV']):
     key=(d['id1'],target);assert key not in data;data[key]=ee
  combined[source]=data
 rows=[]
 for r in selected:
  a,b=r['id1'],r['id2'];pair=(a,b);v={}
  for source,index in [('model',mi),('DFT',dftmi)]:
   cp=cache_path(MS[index],source,b)
   if pair not in combined[source] or not cp.exists():return dict(model=m['id'],material=mat,included=True,complete=False,stage=stage,pairs_ready=len(rows),pairs_expected=len(selected))
   cached=json.loads(cp.read_text());assert cached['key']==cache_key(MS[index],source,b);v[source]=(cached['full_energy_eV']-combined[source][pair])*1000
  rows.append(dict(id1=a,id2=b,geometry=int(r['geometry']),angle_rms_deg=float(r['angle_rms_deg']),stratum=int(r['stratum']),DFT_relax_meV=v['DFT'],model_relax_meV=v['model']))
 csvout(E/f"{m['id']}-DFT-response-{stage}.csv",rows);x=np.array([r['DFT_relax_meV'] for r in rows]);y=np.array([r['model_relax_meV'] for r in rows]);groups=np.array([r['geometry'] for r in rows]);reg=regress(x,y);bs=intervals(x,y);geo=intervals(x,y,groups);eligible=len(rows)>=20 and len(set(groups))>=4
 judgement='回归不可识别'
 if reg and bs and bs['slope'] is not None:
  judgement='模型学到了DFT的自洽响应' if bs['slope'][0]<=1<=bs['slope'][1] and reg['R2'] is not None and reg['R2']>.8 else '模型低估自洽响应' if bs['slope'][1]<1 else '未满足学到DFT自洽响应的标准'
 if not eligible:judgement+='（未达到确认性几何组/结构对门槛，仅描述性）'
 return dict(model=m['id'],material=mat,included=True,complete=True,stage=stage,pairs=len(rows),geometry_groups=len(set(groups)),confirmatory_eligible=eligible,regression=reg,CI95=bs,geometry_bootstrap_CI95=geo,judgement=judgement)
def aggregate(stage_override=None):
 decision=json.loads((C/'pair-stage-decision.json').read_text()) if (C/'pair-stage-decision.json').exists() else {};summary=[]
 for mi,m in enumerate(MS):
  if mi not in PAIR_MODELS:summary.append(dict(model=m['id'],material=m['material'],included=False,complete=True,judgement='按amendment未安排DFT配对，仅第1–3步'));continue
  stage=stage_override or decision.get(m['material'],{}).get('final_stage',500);summary.append(summarize(mi,stage))
 save(E/(f'DFT-summary-{stage_override}.json' if stage_override else 'DFT-summary.json'),summary);return summary
def decide():
 summary=aggregate(500);assert all(r['complete'] for r in summary);decisions={}
 for mat in ['NiBr2','CrI3']:
  evidence=[];expand=False
  for r in summary:
   if r['material']!=mat or not r['included']:continue
   widths={key:(r['CI95'][key][1]-r['CI95'][key][0] if r.get('CI95') and r['CI95'].get(key) else None) for key in ['slope','R2']};trigger=any(v is None or v>.1 for v in widths.values());expand|=trigger;evidence.append(dict(model=r['model'],CI_widths=widths,trigger=trigger))
  decisions[mat]=dict(final_stage=2000 if expand else 500,expand=expand,evidence=evidence)
 save(C/'pair-stage-decision.json',decisions)
 text='第4步首阶段500对结果；分层抽样、固定电子数占据能带能量，无DFT总能量，不等于真实磁能量差。\n\n| 材料 | 模型 | 对数 | 斜率 | 斜率95% CI | R² | R²95% CI | 扩样到2000 |\n|---|---|---|---|---|---|---|---|\n'
 for r in summary:
  if not r.get('included'):continue
  reg=r.get('regression') or {};ci95=r.get('CI95') or {};text+='| '+' | '.join(map(str,[r['material'],r['model'],r['pairs'],reg.get('slope'),ci95.get('slope'),reg.get('R2'),ci95.get('R2'),decisions[r['material']]['expand']]))+' |\n'
 text+='\nNiBr2仅单几何，按预注册只作描述性比较；按几何组敏感性区间、样本响应及触发宽度分别见DFT-summary-500.json、各模型DFT-response-500.csv与control/pair-stage-decision.json。\n'
 (E/'report-500-pairs.md').write_text(text)
 return decisions
