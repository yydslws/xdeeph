from pathlib import Path
import json,time,datetime,csv
O=Path(__file__).resolve().parent
read=lambda f:json.loads((O/f).read_text())
j=read('comparison.json');validation=read('convention-validation.json');transfer=read('transfer.json');first=read('cpu-completion-first-pass.json');cpu=read('cpu-completion.json');archive=read('archive-summary.json');inspection=read('sample-inspection.json')
assert cpu['job_id']=='22205' and cpu['status']=='complete' and cpu['sha256_unchanged']
assert first['sha256_unchanged'] and first['sha256_before']==cpu['sha256_after']
assert not (O/'sample/NiBr2').exists()
for m in ['CrI3','NiBr2']:
 j['materials'][m]['final_numerical_comparison']=validation[m]
j['method']['authoritative_numerical_results']='materials.<material>.final_numerical_comparison; original unpermuted comparisons retained as diagnostic evidence only'
j['conclusions']={'CrI3_has_overlap':False,'datasets_same_batch':'Complete structure ID sets match for both materials; sampled geometry, moments and orbital basis match; sampled H agrees after fixed orbital permutation with no unit scaling. This is sample-level numerical verification, not full-archive H verification.','NiBr2_actual_local_structures':500,'CrI3_can_use_one_S_for_all':False,'CrI3_distinct_exact_geometries':100,'next_download_recommended_bytes':0,'CrI3_S_download_transfer_estimate_bytes':None,'CrI3_S_download_disk_estimate_bytes':None,'S_estimate_reason':'No CrI3 S entries exist in this archive, so it cannot supply S; zero recommended transfer is not a claim that a CrI3 overlap dataset has zero size.'}
(O/'comparison.json').write_text(json.dumps(j,indent=2,ensure_ascii=False))
# Archive only this task's scheduler-created logs; no other job's paths are touched.
logmoves=[]
for jid in ['22204','22205']:
 for ext in ['out','err']:
  src=Path(f'/share/lws/slurm/zenodo-dataset-check-{jid}.{ext}');dst=O/f'cpu-{jid}.{ext}'
  if src.exists():src.replace(dst);logmoves.append({'from':str(src),'to':str(dst)})
completion={'status':'complete','slurm_job_id':'22205','slurm_job_ids':['22204','22205'],'additional_job_explicitly_authorized':True,'resources_per_job':{'cpus':4,'memory':'16G','time_limit':'02:00:00','gpu':0,'excluded_nodes':['qdd10nb24a01g1']},'nodes':[first['node'],cpu['node']],'transfer_bytes':transfer['api_bytes']+transfer['range_bytes'],'transfer_api_bytes':transfer['api_bytes'],'transfer_range_bytes':transfer['range_bytes'],'transfer_request_count':len(transfer['requests']),'network_active_seconds':transfer['seconds']+read('network-check.json')['seconds'],'slurm_job_elapsed_seconds':[first['seconds'],cpu['seconds']],'total_wall_seconds_since_first_API_check':time.time()-(O/'network-check.json').stat().st_mtime+read('network-check.json')['seconds'],'sha256_unchanged':True,'sha256_checks':{'first_job':first,'second_job':cpu,'first_before_equals_second_after':True},'sample_compressed_bytes_unique':sum(a['sample_compressed_bytes'] for a in archive.values()),'sample_compressed_bytes_including_NiBr2_refetch':sum(a['sample_compressed_bytes'] for a in archive.values())+archive['NiBr2']['sample_compressed_bytes'],'NiBr2_sample_deleted':True,'retained_audit_sample':'sample/CrI3/100_1','scheduler_log_relocations':logmoves,'scheduler_log_note':'Site Slurm policy overrode requested --output/--error to /share/lws/slurm; scheduler-created logs for these two jobs only were moved back into this experiment on completion.','remote_archive_checksums':'API-provided MD5 recorded only; full archives were not downloaded or checksum-validated. Sample ZIP entries read to EOF with zipfile CRC validation.','no_inference_or_training':True,'HANDOFF_updated':False}
cr=j['materials']['CrI3'];ni=j['materials']['NiBr2'];hc=validation['CrI3']['H'];hn=validation['NiBr2']['H'];sn=validation['NiBr2']['S']
lines=[
'**结论：CrI3 公开包没有 S。两个公开包的结构 ID 集合与实际本地图完全一致，抽样 H 在统一轨道顺序后吻合，单位同为 eV；NiBr2 抽样 S 也吻合。CrI3 的 980 个结构包含 100 套不同坐标，不能给全部结构共用一个 S。下一步不需要下载这两个整包：它们不能补齐 CrI3 的 S。**',
'',
'核查来源：[He Li, Zenodo 7561013](https://zenodo.org/records/7561013)，许可 CC BY 4.0。仅 GET 该记录 API 及 API 给出的两个 ZIP 下载链接，未使用代理或其他下载途径。API 原文保存在 `record.json`；其中 MD5 是发布者提供的元数据，本次没有整包校验。',
'',
'**压缩包目录与文件**',
'',
'| 项目 | CrI3 | NiBr2 |','|---|---:|---:|',
f"| ZIP 总字节 | 17,681,499,939 | 10,281,871,097 |",
f"| 条目总数（含目录） | {archive['CrI3']['entries']} | {archive['NiBr2']['entries']} |",
f"| 文件条目 | {archive['CrI3']['file_entries']} | {archive['NiBr2']['file_entries']} |",
f"| 顶层结构目录 | 980（如 `100_1/`、`100_10/`） | 500（`1/` 至 `500/`） |",
'| 每结构文件数 | 9 | 10 |','',
'两个包的每个结构均有 `R_list.dat`、`element.dat`、`hamiltonians.h5`、`info.json`、`lat.dat`、`magmom.txt`、`orbital_types.dat`、`rlat.dat`、`site_positions.dat`。NiBr2 每结构另有 `overlaps.h5`；CrI3 没有任何名字含 overlap 的条目，也没有其他额外文件。两个包均无 `rh.h5` 或 `.scfout`。逐文件名的覆盖结构数、压缩总大小和解压总大小见两个 `zip-listing-*.csv`；完整顶层目录统计见 `archive-summary.json`，每包前 50 条见 `zip-entries-sample.txt`。',
'',
'NiBr2 的全部 500 个 `overlaps.h5`：压缩总大小 1,144,640,658 字节，解压总大小 1,495,960,000 字节。此数仅供清单参考，本次未下载这些全部文件。',
'',
'两链接均以 `Range: bytes=0-0` 验证 HTTP 206 和 Content-Range 总长度；随后由可 seek 的 Range 文件对象供 Python zipfile 读取中央目录（支持 ZIP64）。每次响应均核对 206、起始偏移及正文长度；不接受整包 200 响应。取样为 ZIP 中第一个结构：CrI3 `100_1`、NiBr2 `1`。',
'',
'**取样文件检查**','',
'公开 HDF5 键均为 `[Rx, Ry, Rz, i, j]`，原子编号从 1 开始；本地图编号从 0 开始。HDF5 顶层都是这些矩阵 dataset，样本中没有额外 S 数据集或相关属性。',
'',
'| 样本 | 键数 | dtype | 所有块形状 |','|---|---:|---|---|'
]
for m in ['CrI3','NiBr2']:
 for fn,h in inspection[m]['h5'].items():
  lines.append(f"| {m} {fn} | {h['keys_count']} | {next(iter(h['datasets_sample'].values()))['dtype']} | "+'; '.join(f'{k}: {v} 块' for k,v in h['shapes'].items())+' |')
lines += ['',
'例如 CrI3 第一键 `[-1, -1, 0, 1, 12]` 的 H 前三个实部为 `2.569433277655466e-7, -4.657848353102042e-6, 1.1086464496282178e-5`。NiBr2 同类首键 S 前三个数为 `-9.186164657007066e-8, 4.410228430421482e-6, -4.000965129164702e-6`。全部文本内容、键格式、形状分布和更多实虚部样本已抄录到 `sample-inspection.json`，因此删除 NiBr2 原文件后仍可审计。',
'',
'`lat.dat` 以晶格列向量储存，`site_positions.dat` 为 3×N 的 Cartesian 坐标，转置后与本地图的行向量约定对应。`element.dat` 是原子序数。两样本的 `info.json` 均声明 `isspinful: true`，费米能以原文保存在上述检查文件。`magmom.txt` 四列为磁性标志、大小、极角 θ（度）、方位角 φ（度）；CrI3 首行约为 `1, 3.49026, 158.06456, 58.76981`，NiBr2 为 `1, 1.38452, 35.55528, 172.64530`。',
'',
'**与本地图、split 的对比**','',
'| 项目 | CrI3 | NiBr2 |','|---|---|---|',
'| 实际图内结构数 / 公开结构数 | 980 / 980 | **500 / 500** |',
'| 完整结构 ID 集合 | 完全相同 | 完全相同 |',
'| 本次读取的固定 split（train/validate/test） | 588 / 196 / 196 | 300 / 100 / 100 |',
'| 元素 / 每原子空间轨道数 | Cr 14，I 19 | Ni 14，Br 19 |',
'| 匹配取样 ID | `100_1` | `1` |',
'| 样本晶格最大差 / 坐标最大差 | 0 Å / 0 Å | 0 Å / 0 Å |',
'| 原子置换 / 周期像偏移 | 恒等 / 全零 | 恒等 / 全零 |',
'',
'背景中的“NiBr2 400 个结构”与指定图文件实测不一致：其 ID 元数据、结构数元数据及固定 split 均支持 500。这里只核对实际指定的图，不改图或 split。轨道基组 Cr/Ni 为 `[0,0,0,1,1,2]`（3s+2p+1d，共 14）；I/Br 为 `[0,0,0,1,1,2,2]`（19）。公开文本与图中元素轨道表一致。自旋 H 的原子维度相应为 28 或 38，S 为 14 或 19。',
'',
'对所有本地结构做同元素几何指派并搜索磁矩，比较所有原子的方向和大小，包含磁性标志为 0 的原子。容差：标志完全相等、大小 1e-6 μB、方向 3e-5°、Cartesian 磁矩分量 2e-6 μB；方向由球坐标转单位向量比较，避免 φ 周期歧义。两个样本都只有一个磁矩匹配。',
'',
'| 最大磁矩差 | CrI3 | NiBr2 |','|---|---:|---:|'
]
for label,key in [('大小（μB）','magnitude_max_abs_muB'),('方向（度）','direction_max_deg'),('向量分量（μB）','vector_max_abs_muB')]:
 lines.append(f"| {label} | {cr['moment_matches'][0]['moment_error'][key]:.9g} | {ni['moment_matches'][0]['moment_error'][key]:.9g} |")
lines += ['',
'**H、S 数值与单位**','',
'公开文件与图使用不同的轨道顺序。先以 onsite 行绝对值特征确定置换，再对全部 onsite/hopping 块验证。最终验证仅使用固定纯置换，不拟合相位、不乘单位因子、不作厄米化。14 轨道的“图索引→公开索引”（从 0 开始）为 `[0,1,2,4,5,3,7,8,6,11,13,9,12,10]`；19 轨道再接 `[16,18,14,17,15]`。两种材料、两个自旋扇区使用同一规则。S 独立使用从 H 得到的空间轨道置换。',
'',
'| 数值对比 | CrI3 H | NiBr2 H | NiBr2 S |','|---|---:|---:|---:|',
f"| 对比块数 | {hc['blocks']} | {hn['blocks']} | {sn['blocks']} |",
f"| 最大绝对差（H 为 eV，S 无量纲） | {hc['metrics']['max_abs_difference']:.10g} | {hn['metrics']['max_abs_difference']:.10g} | {sn['metrics']['max_abs_difference']:.10g} |",
f"| 相对 L2 差 | {hc['metrics']['relative_L2_difference']:.10g} | {hn['metrics']['relative_L2_difference']:.10g} | {sn['metrics']['relative_L2_difference']:.10g} |",
f"| 最佳比例（图 / 公开，实部） | {hc['metrics']['best_graph_over_public_scalar_real']:.13g} | {hn['metrics']['best_graph_over_public_scalar_real']:.13g} | {sn['metrics']['best_graph_over_public_scalar_real']:.13g} |",'',
'两者 H 均与已知 eV 本地图按约 1:1 对应，排除了 Hartree/eV 的比例差。CrI3 的 1,300,064 个复数元素在将公开 H 转 complex64 后逐项完全相同。NiBr2 不声称逐位相同；其 H、S 的差异处于 float32 精度水平，详细转 float32 后残差和非逐位相同计数见 `convention-validation.json`。',
'',
'以下给出几个块，更多原始数值、比例和误差在 `comparison.json` 的 `final_numerical_comparison` 中。原始未置换对比和拟合相位的诊断均保留，但最终结论以固定纯置换验证为准。','',
'| 材料 / H 块（图的 0-based 键） | 距离 Å | 最大差 eV | 图/公开比例 |','|---|---:|---:|---:|'
]
for m,v in [('CrI3',hc),('NiBr2',hn)]:
 for e in v['onsite_examples'][:2]+v['nearest_hopping_examples'][:2]:
  lines.append(f"| {m} `{e['graph_key']}` | {e['distance_angstrom']:.9g} | {e['metrics']['max_abs_difference']:.9g} | {e['metrics']['best_graph_over_public_scalar_real']:.12g} |")
lines += ['',
'因此，完整结构清单与抽样数值强力支持两个公开包就是指定本地图的数据来源批次；本次只验证各一个结构的 H/S，没有下载或数值验证全部公开结构，不能把抽样结论表述为全包逐块相等。',
'',
'**CrI3 几何与下一步数据量**','',
'本地 980 个 CrI3 结构元素顺序一致，晶格两两最大分量差 **0 Å**；坐标两两最大分量差 **0.1998209775555413 Å**，最大同编号原子两两位移模长 **0.31595324042598516 Å**。相对首结构的坐标最大分量差为 **0.19763360782279804 Å**；精确不同的坐标数组有 **100** 个。不能据这些结构共用单一 S。',
'',
'CrI3 ZIP 中没有可提取的 S 条目，所以“只下载该包全部 CrI3 S”的传输量和磁盘量为 **不适用 / 无法从该包估计**，不是一个零大小的 S 数据集。下一步针对这两个公开 ZIP 的建议新增下载量为 **0 字节**；若以后另获 S，应按几何及基组逐一核对，不能假设一个 S 适用于全部 980 个结构。此次未访问外部双层链接。',
'',
'**执行、清理与保护校验**','',
f"API 正文 {transfer['api_bytes']:,} 字节，HTTP Range 正文累计 {transfer['range_bytes']:,} 字节，总计 **{completion['transfer_bytes']:,} 字节**（含为了轨道核对重新读取一次 NiBr2 同一个样本）；正文计数不含 HTTP/TLS 头。所有 Range 请求偏移和响应长度见 `transfer.json`。两个唯一样本的压缩有效数据合计 {completion['sample_compressed_bytes_unique']:,} 字节，连同重复读取仍小于 300 MB。没有整包下载。",'',
'先使用 CPU Slurm 22204；首轮结束后发现轨道约定需核对，重启被 Slurm 拒绝，用户明确允许补充 CPU 作业 22205。两个作业各为 4 核、16G、2 小时上限，均在 qdd10nb24a09g1，无 GPU 申请、无推理、无训练。集群没有字面名 `node01`，因此显式排除其 01 节点 qdd10nb24a01g1。核对步骤均在这两个作业内（追加 srun 是 22205 内的作业步）。网络读取均在登录节点完成。',
'',
'两个作业各自开始前、结束后均对实际读取的两个原始图文件和两个固定 split 文件计算全文件 SHA256；四个文件全部一致，且首次开始哈希与第二次结束哈希全部一致。原始图、split、checkpoint、旧实验结果、HANDOFF 均未修改，未操作其他作业。文件路径及前后哈希见 `completion.json` 和 `sha256-*.json`。',
'',
'最终只保留 `sample/CrI3/100_1/` 的 9 个原始文件（21,156,533 字节）作为审计样本。NiBr2 取样两次均已在各次比对后删除，每次解压 24,393,641 字节；删除文件路径和大小永久记录于 `comparison.json`。它们均为本任务下载的可重新获取文件。文本摘录及对比数值作为分析证据保留。',
'',
'环境说明：站点 Slurm 策略覆盖了脚本指定的 stdout/stderr 路径，临时写到 `/share/lws/slurm/`；结束后仅将本任务两个作业的日志归回本实验目录。除此之外本任务新增文件均在本实验目录。最终保留空间和耗时见 `completion.json`。'
]
(O/'report.md').write_text('\n'.join(lines)+'\n')
completion['retained_file_logical_bytes_excluding_completion']=sum(f.stat().st_size for f in O.rglob('*') if f.is_file() and f.name!='completion.json')
assert completion['retained_file_logical_bytes_excluding_completion']<1_000_000_000
(O/'completion.json').write_text(json.dumps(completion,indent=2,ensure_ascii=False))
print(json.dumps({k:completion[k] for k in ['status','transfer_bytes','sha256_unchanged','retained_file_logical_bytes_excluding_completion']},indent=2))
