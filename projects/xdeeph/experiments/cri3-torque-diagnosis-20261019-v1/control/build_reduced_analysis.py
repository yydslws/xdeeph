from pathlib import Path
E=Path(__file__).resolve().parents[1];C=E/'control'
s=(C/'analyze.py').read_text()
s=s.replace("def final():", """SCOPE=__import__('json').loads((C/'reduced-scope.json').read_text())
BMODELS=[m for m in BMODELS if m['id']!='CrI3-B16-short-seed42']
ni=next(m for m in BMODELS if m['id']=='NiBr2-G96-long')
BMODELS.append(dict(ni,id='NiBr2-G96-long [附加243]',source_id=ni['id']))
def final():""")
s=s.replace("for sid in next(v['structures'] for v in aa['models'] if v['model']==m['id']):", """source_id=m.get('source_id',m['id'])
  sids=next(v['structures'] for v in aa['models'] if v['model']==source_id)
  if m['material']=='NiBr2':sids=['243'] if 'source_id' in m else ['129','470']
  for sid in sids:""")
s=s.replace("root=E/'tasks'/m['id']/sid;done", "root=E/'tasks'/source_id/sid;done")
s=s.replace("grids={12:d}\n     for nk in [16,24]:grids[nk]=load(root/('DFT-k'+str(nk)+'.json'),prot)", """if sid not in SCOPE['k_structures'] and not (root/'DFT-k24.json').exists():continue
     kroot=E/'k-only'/sid if sid in SCOPE['k_structures'] else root
     grids={12:d}
     if sid in SCOPE['k_structures']:
      assert load(kroot/'completion.json',prot)['done']
      all_resources.append(load(kroot/'resources.json',prot))
     for nk in [16,24]:grids[nk]=load(kroot/('DFT-k'+str(nk)+'.json'),prot)
     # Independently repeated running-job k results must agree when present.
     if sid in SCOPE['k_structures']:
      for nk in [16,24]:
       old=root/('DFT-k'+str(nk)+'.json')
       if old.exists():assert np.max(abs(np.array(load(old,prot)['torque_meV'])-np.array(grids[nk]['torque_meV'])))<1e-10""")
s=s.replace("for basis in ['G160','B16']:","for basis in ['G160']:")
s=s.replace("raw_deleted=all(load(E/'tasks'/m['id']/s/'completion.json',prot)['raw_deleted'] for m in BMODELS for s in next(v['structures'] for v in aa['models'] if v['model']==m['id']))", "raw_deleted=all(load(E/'tasks'/(__import__('full_worker').BMODELS[mi]['id'])/(__import__('full_worker').SEL[__import__('full_worker').BMODELS[mi]['material']]['selected'][si]['id'])/'completion.json',prot)['raw_deleted'] for mi,si in SCOPE['included'])")
s=s.replace("models_B=5,structures_per_material=4", "models_B_primary=3,B_primary_combinations=10,B_appendix_combinations=5,scope_reduced_post_hoc=True,k_structures=SCOPE['k_structures'],scope_note='control/scope-reduction-20261019.md'")
s=s.replace("top='；'.join", "top='；'.join")
s=s.replace("if v['material']=='CrI3')\n first=", "if v['material']=='CrI3' and 'G160' in v['model'])\n first=")
s=s.replace("CrI3 四模型中 {floor}/4 满足预设“固定底噪主导”标准", "CrI3误差总体为固定底噪与比例项并存，四模型a、b的95%区间均大于0，其中{floor}/4满足预设“固定底噪主导”标准")
s=s.replace("NA表示用户未要求该Ni模型的B。", "NA表示未计算该模型的B（含事后取消的B16-short）；Ni正式B只合并129、470，A仍用四结构。B16-long为已运行附加数据，Ni243另列附加行。")
s=s.replace("下面均为全四结构所有位点合并", "Cr正式项合并全四结构，Ni正式项只合并129、470；B16-long四结构及Ni243为附加数据")
s=s.replace("全量k=12，DFT检查12/16/24。", "B基准k=12；独立DFT检查57_3、44_3的12/16/24，原运行16_9的k结果作为附加。范围缩减是读取A后为缩短时间而作的事后调整，见control/scope-reduction-20261019.md。")
s=s.replace("本样本截断均为空操作", "Cr四结构截断均为空操作，Ni保留原表输入（129中一个Ni超训练范围，见control/Ni-input-clarification.md）")
s=s.replace("(E/'report.md').write_text(t)", """t+='\\n范围限制：B16-short的B未开始而取消，不能回答B16短/长块比较；A的B16比较仍保留。Ni正式块归因仅两结构，附加243单列，不能冒充原四结构统计。C只对57_3、44_3作正式加密k检查；16_9来自未中断的旧作业附加，76_7未检查，不能声称所有结构参考值稳定。G160 short/long仍为相同四结构配对。\\n'
 (E/'report.md').write_text(t)""")
s=s.replace("if sys.argv[1]=='A':a_analysis()\n else:final()", "assert sys.argv[1]=='final';final()")
(C/'reduced_analyze.py').write_text(s)
import ast
ast.parse(s)
print('Reduced analysis parsed')
