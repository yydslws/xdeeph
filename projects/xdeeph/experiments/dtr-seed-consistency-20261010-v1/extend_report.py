from pathlib import Path
p=Path(__file__).resolve().parent/'report.py';s=p.read_text();s=s.replace("def span(x):return f'{min(x):.3f}–{max(x):.3f}'\ndef pct(x):return f'{100*min(x):.1f}–{100*max(x):.1f}'", "def small(v,digits):return f'{v:.2g}' if 0<abs(v)<10**(-digits) else f'{v:.{digits}f}'\ndef span(x):return small(min(x),3)+'–'+small(max(x),3)\ndef pct(x):return small(100*min(x),1)+'–'+small(100*max(x),1)")
insert='''remote=[]
for (ds,mat),g in loc[loc.distance=='hop'].groupby(['dataset','material']):
 for selection in ['all_for_background_check','valid_increment_only']:
  gg=g if selection=='all_for_background_check' else g[g.increment_valid_for_interpretation]
  if gg.empty:continue
  far=gg[gg.layer!=0];names=gg.pair.unique();sm=models[(models.dataset==ds)&(models.material==mat)&(models.distance=='hop')&models.run_id.isin(names)];lm=models[(models.dataset==ds)&(models.material==mat)&(models.distance=='hop')&models.run_id.isin([n+'-long' for n in names])]
  es=far.groupby('pair').elements_share_long.sum().mean();edge=far.groupby('pair').edge_share.sum().mean();ss=sm[sm.layer!=0].mean_S_squared.sum()/sm.mean_S_squared.sum();sl=lm[lm.layer!=0].mean_S_squared.sum()/lm.mean_S_squared.sum();rs=sm[sm.layer!=0].mean_R_squared.sum()/sm.mean_R_squared.sum();rl=lm[lm.layer!=0].mean_R_squared.sum()/lm.mean_R_squared.sum();delta=far.delta_R_squared.sum()/gg.delta_R_squared.sum()
  remote.append(dict(dataset=ds,material=mat,selection=selection,pairs=len(names),remote_edge_share=edge,remote_elements_share=es,remote_S_squared_share_short=ss,remote_S_squared_share_long=sl,remote_R_squared_share_short=rs,remote_R_squared_share_long=rl,remote_delta_R_squared_share=delta,remote_delta_enrichment_elements=delta/es,remote_delta_enrichment_response=delta/sl))
pd.DataFrame(remote).to_csv(OUT/'locality-remote-summary.csv',index=False)
t.append('先核对“91–94%”：下面按各模型 hopping 增量能量求和，复现原来的总体数字；含无效配对的行只用于核对背景，富集判读以有效配对为准，不能把总体数字当成每模型都成立。\\n'+table(['数据','材料','口径','远端边%','远端矩阵元%','远端 S²%（long）','远端增量 R²%','增量/矩阵元','增量/响应'],[[r['dataset'],r['material'],r['selection'],f"{100*r['remote_edge_share']:.1f}",f"{100*r['remote_elements_share']:.1f}",f"{100*r['remote_S_squared_share_long']:.1f}",f"{100*r['remote_delta_R_squared_share']:.1f}",fmt(r['remote_delta_enrichment_elements']),fmt(r['remote_delta_enrichment_response'])] for r in remote]))
'''
anchor="rows=[]\nfor (ds,mat,scheme,layer),g in loc.groupby"
s=s.replace(anchor,insert+anchor,1)
notes='''t.append('\\n要点：audit 的 hop0 只有 5.5%/5.8% 的边、4.4%/4.8% 的矩阵元，却有 CrI3 61.0%、NiBr2 72.6% 的响应能量，与预期相符。short 的 audit Gaussian G128/G160 等多数接近响应分布，但不是所有模型都相同；NiBr2 G96 short 的 hop0 只有49.9%。long 所有 audit 模型的 hop0 R²/响应富集度都低于1，hop1都高于1；这说明相对响应确实更偏远。按矩阵元归一，hop1 long 富集度 CrI3 0.458–1.030、NiBr2 0.339–1.018，大多数小于1，并无普遍超过边数基线的远端富集。CrI3 hop2 的 R²绝对占比极小，虽然 R²/响应倍率很大，也不能说它贡献大。实空间外层增量/矩阵元有的高于1、有的低于1，分模型和层而变；外层响应极弱，所以增量/响应可高达数百至数万，需连同能量占比看，不能只看倍率。\\n\\n四结构 short 没有简单跟随响应占比：CrI3 G160 hop0 R²=87.6%，NiBr2 G96=92.3%，但 S²仍为60.7%/72.3%。已检查原 layers-models 的 mean R²与本次逐方向聚合完全一致。CrI3 32_6 的 hopping R²=2.89e−12，比另外三结构大，98.4%落在hop0；NiBr2 256/294 的 R²=7.69e−7/6.01e−7，高于181的7.34e−8，hop0占92.1%/97.7%。这是能量加权下结构差异造成的汇总变化，粗算预期不能直接套到四结构。四结构 long 的远端占比确实上升；NiBr2 的层增量有负值，整个增量配对排除富集判读。\\n')
'''
s=s.replace("t.append('## 方法和局限",notes+"t.append('## 方法和局限")
p.write_text(s)
