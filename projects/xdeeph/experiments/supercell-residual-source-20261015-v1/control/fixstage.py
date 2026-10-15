import re,gc
# Continue all work in job 22617. All raw files stay on its owned scratch.
fixrows=[];crecords=[];paddingrefs={};RUN_OPTIONS={}
def norm_reference(d):
 b=np.load(d/'capture/batch-0.npz');N=len(b['x']);real=b['global_edges_batch'][b['edge_sort_index']][:-N]>=0;out={}
 for row in w.load(d/'capture/modules.json')[0]['calls']:
  if row['class_name']!='TRLayerNorm':continue
  x=np.load(d/f'capture/0-{row["order"]}-1.npy');groups={p:[] for p in 'EO'};off=0
  for mul,l,p in re.findall(r'(\d+)x(\d+)[eo]([EO])',row['attributes']['irreps']):
   dim=2*int(l)+1;width=int(mul)*dim;groups[p].append((off,off+width,dim));off+=width
  out[row['path']]={p:float((sum(np.sum(x[:,lo:hi]**2,axis=1)/dim for lo,hi,dim in ch)/len(ch))[~real].sum()) for p,ch in groups.items()}
 return out

def runinfer(model,records,meta,tag,k=1,options=None):
 global peak
 save(E/'completion.json',dict(status='validating_fix',job_id=os.environ['SLURM_JOB_ID'],current=tag,elapsed_seconds=time.time()-start));d=scratch/tag;d.mkdir();graph=w.write_graph(d/'inputs/graph'/f'{tag}.infer-HSwithM.memory.npz',meta,records)
 cfg=w.config(model,k);cfg['data'].update(inputs_dir=str(d/'inputs'),outputs_dir=str(d/'outputs'));cfg['data']['graph']['dataset_name']=tag
 (scratch/'validation-jax-cache').mkdir(exist_ok=True);(d/'inputs/.jax_jit_cache').symlink_to(scratch/'validation-jax-cache',target_is_directory=True);(d/'config.toml').write_text(tomli_w.dumps(cfg));save(d/'options.json',{**dict(capture=str(d/'capture'),capture_enabled=True,corrected=True,norms_only=True),**(options or {})})
 env={**os.environ,'TMPDIR':str(scratch),'JAX_COMPILATION_CACHE_DIR':str(scratch/'jax-cache'),'XDG_CACHE_HOME':str(scratch/'cache'),'PYTHONPATH':str(R/'control/energy-validation-20261009-v1/runtime-deps')+':'+str(R/'code')}
 t0=time.time()
 with (C/(tag+'.log')).open('w') as f:subprocess.run([PY,'-B',str(C/'runner.py'),str(d/'config.toml'),str(d/'runtime.json'),str(d/'options.json')],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
 peak=max(peak,sum(p.stat().st_size for p in scratch.rglob('*') if p.is_file()));pred={p.parent.name:p for p in (d/'outputs').rglob('hamiltonian_pred.h5')};assert set(pred)=={str(a['structure_id']) for a in records}
 save(C/(tag+'-receipt.json'),dict(tag=tag,seconds=time.time()-t0,runtime=w.load(d/'runtime.json'),config=cfg,raw=[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in pred.values()]))
 return d,graph,pred

def score_run(model,base,sid,dims,padref,reference=None,formal=None):
 cell={(1,1):'3x3',(2,1):'6x3',(2,2):'6x6'}[dims];a,refs,geo=w.tiled(base,dims);a['structure_id']=np.array(sid+'__'+cell);tag='fix-'+w.MODEL['id']+'-'+sid+'-'+cell
 d,graph,pred=runinfer(model,[a],meta,tag,options=dict(fix_padding=True,padding_reference=padref));blocks,keys,label,valid,herm=w.read_blocks(graph,0,pred[str(a['structure_id'])]);relative=w.relative(blocks,reference,refs) if reference is not None else 0.
 row=dict(model=w.MODEL['id'],structure_id=sid,cell=cell,relative_difference=relative,passed_size=relative<=1e-10,**w.hstats(blocks,keys,label,valid))
 if formal is not None:row['c1_formal_relative_difference']=w.relative(blocks,formal,np.arange(len(blocks)));row['c1_passed']=row['c1_formal_relative_difference']<=1e-12;assert row['c1_passed'],row
 fixrows.append(row);w.csvout(E/'fix-check.csv',fixrows);shutil.rmtree(d);return blocks

with zipfile.ZipFile(w.GRAPH) as z:
 ids=list(map(str,w.rd(z,'__info__:all_structure_id')));bases={sid:w.payload(z,ids.index(sid)) for sid in ['103','11','111','112']};mixed=[w.payload(z,ids.index(sid)) for sid in w.validation()[:16]]
for m in w.MODELS:
 w.MODEL=m;mid=m['id'];model=scratch/(mid+'-model')
 if not model.exists():
  shutil.copytree(m['source'],model);text=(model/'train.toml').read_text()
  if 'vr_focus_size' not in text:(model/'train.toml').write_text(text.replace('[model.advanced]\n','[model.advanced]\nvr_focus_size = 256\n',1))
 source=scratch/(mid+'-3x3')
 if source.exists():padref=norm_reference(source)
 else:
  a=dict(bases['103']);a['structure_id']=np.array('103__3x3');d,g,p=runinfer(model,[a],meta,'reference-'+mid);padref=norm_reference(d);shutil.rmtree(d)
 paddingrefs[mid]=padref;save(C/'padding-reference.json',paddingrefs)
 # Four structures at bs=1 in one invocation: formal prediction c=1 guard.
 d,g,p=runinfer(model,list(bases.values()),meta,'formal-'+mid,options=dict(capture_enabled=False));formals={sid:w.read_blocks(g,i,p[sid])[0] for i,sid in enumerate(bases)};shutil.rmtree(d)
 for sid,base in bases.items():
  ref=score_run(model,base,sid,(1,1),padref,formal=formals.pop(sid))
  for dims in [(2,1),(2,2)]:
   score_run(model,base,sid,dims,padref,reference=ref);gc.collect()
 del ref,formals
 # Delete only this task's now-summarized module captures/graphs/outputs.
 for cell in ['3x3','6x3']:
  d=scratch/(mid+'-'+cell)
  if d.exists():shutil.rmtree(d)
 gc.collect()
# Mixed structures need a mean real-edge statistic; equality of k=4 and k=1 MAE is empirical.
if all(r['passed_size'] for r in fixrows):
 m=next(v for v in w.MODELS if v['id']=='NiBr2-G160-long');w.MODEL=m;mid=m['id'];model=scratch/(mid+'-model');pref=paddingrefs[mid]
 for k in [1,4]:
  d,g,p=runinfer(model,mixed,meta,'C16-k'+str(k),k=k,options=dict(fix_padding=True,padding_reference=pref))
  for i,a in enumerate(mixed):
   sid=str(a['structure_id']);blocks,keys,label,valid,herm=w.read_blocks(g,i,p[sid]);crecords.append(dict(model=mid,structure_id=sid,k=k,**w.hstats(blocks,keys,label,valid)))
  w.csvout(E/'C16-check.csv',crecords);shutil.rmtree(d)
# Generate conclusion-first report with exact measured thresholds and limitations.
report=['# 结论','', '主要超胞残差来自原有 TRLayerNorm 的填充边贡献；不是另外发现了一个新的归一化模块。填充边在虚拟节点之间传递，节点聚合随重复边数变化，使填充特征不按真实体系平铺，仍进入全 batch 的平方和。仅乘 sqrt(c) 因而不足。','', '补充校正：对每个 E/O 扇区保留原始 y=x/sqrt(Qreal+Qpad)，再乘 sqrt((Qreal+Qpad)/(Qreal/c_real+Qpad_3x3))。c_real=本次真实非 onsite 边数/1026；Qpad_3x3 是同一模型在结构103、3×3正式路径的实测填充贡献。c=1 原样返回，既不重算也不改变原始输出。这里只验证同几何 NiBr2；不声称这份参考填充统计对任意材料或几何通用。','', '## 补充校正结果','', '|模型|结构|胞|相对差|hopping MAE (μeV)|c=1 正式相对差|','|---|---|---|---:|---:|---:|']
for r in fixrows:report.append(f"|{r['model']}|{r['structure_id']}|{r['cell']}|{r['relative_difference']:.5g}|{r['hopping_MAE_u_eV']:.7g}|{r.get('c1_formal_relative_difference','')}|")
report+=['',f"全部超胞≤1e-10：{all(r['passed_size'] for r in fixrows)}。全部 c=1 检查≤1e-12。",'', '## 逐层与填充证据','', '所有模型可见 NNX 模块类在 _predict 的 JIT 内临时替换 __call__，finally 恢复；没有解密、反编译或修改安装。完整调用元数据见 control/*-modules.json，逐调用表见 layer-diff.csv；order 为进入次序，return_order 为输出产生次序。父模块调用先进入、后返回，首次出差判定按输出产生次序。叶数组的最大相对差与合并 Frobenius 相对差均记录，前者可能在弱通道上先越过 1e-12。','', '3×3：27个真实节点+2个虚拟节点（元素编号250、磁矩0）；输入边1082=1053真实边+29填充边。排序把27个真实 onsite 边和2个虚拟节点自环移至尾部；网络非 onsite 段1053行=1026真实边+27条从虚拟节点27至28的重复填充边。6×3相应为54+2节点、2162边，非 onsite 段2106=2052真实+54填充；6×6为108+2节点、4322边，非 onsite段4212=4104真实+108填充。最后两行是虚拟节点自环，其他新增行是用于形状/节点自环布局的填充。填充行是否影响真实输出不能由其标签-1推断；本次实测它们进入 TRLayerNorm 的 Q，且 E扇区贡献非零、O为零。','', '公式与各扇区真实/填充平方和见 control/norm-formula.json；G160-long第一层 E：3×3 Qreal=100724004343438.56，Qpad=6451114.729847387；6×3 Qreal=201448008686876.88，Qpad=51538156.51951964。真实值精确翻倍，填充值约7.99倍；校正后的第一层物理输出已差约6.29e-8，后续层放大。','']
for mid in ['NiBr2-G160-long','NiBr2-G160-short']:
 first=w.load(C/(mid+'-first-diff.json'));report.append(f"{mid} 按逐叶最大值第一次>1e-12：order={first['order']}，{first['path']}，{first['class_name']}，相对差={first['relative_difference']:.8g}。这是严格阈值结果，不能把这一极小差异直接解释为大小求和机制；主要系统性跳变及填充公式证据另见上文及表。")
report+=['','## C步前16结构','']
if crecords:
 for k in [1,4]:
  vals=[r['hopping_MAE_u_eV'] for r in crecords if r['k']==k];report.append(f"k={k} hopping MAE 中位数 {np.median(vals):.8g} μeV，最大 {max(vals):.8g} μeV。逐结构见 C16-check.csv。")
else:report.append('未全部达到超胞目标，因此按条件未执行 C16。')
report+=['','## 只读核查旧 C k=8 尾组','','四模型尾组收据均识别出仅4个真实结构（99、92、95、89），但实际 x 长218、边8642、TRLayerNorm行8424，c=8。这是8结构容量形状的填充；真实边只有4结构，不能以容量形状作为真实 c。每个该任务单独启动一个推理进程，尾组只有一次 _predict 调用，故没有此前完整8结构batch的已编译内核可复用；infer_runner 的内核键仅按输入形状缓存、c来自tracing时shape。异常直接证据是按容量8而非真实4校正；不重跑。详细只读摘录见 control/k8-readonly-audit.json。','','## 保护与存储','','仅提交作业22617：8核、32G、4小时，无GPU申请，JAX CPU，排除qdd10nb24a01g1，无训练、不动其他作业、不改HANDOFF。预计/share新增256MiB。原始数组全部在节点本地ext4 scratch，统计完成后清理本任务scratch；保护文件开始/结束完整SHA256清单及最终状态见completion.json。站点提交包装将Slurm标准输出/错误强制重定向至/share/lws/slurm/，覆盖脚本中的实验目录路径，已记录为站点日志位置例外。']
(E/'report.md').write_text('\n'.join(report)+'\n')
