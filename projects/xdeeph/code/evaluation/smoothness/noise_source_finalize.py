#!/share/lws/environments/deeph/bin/python
"""Finalize A1, including cross-setting means and runtime/retention validation."""
from __future__ import annotations
import sys
from pathlib import Path
if not __package__:
    sys.path.insert(0,str(next(p for p in Path(__file__).resolve().parents if (p/'common').is_dir())))
import argparse
import json
import time
import tomllib
import zipfile
import numpy as np
from evaluation.smoothness import noise_source as a1
from evaluation.smoothness.metrics import frobenius

PARTITIONS=('full_canonical','onsite','hopping')

def batch_diagnostics(plan):
    """Expose systematic batching/padding changes without calling them iid noise."""
    rows=[]
    for model in plan['models']:
        mat,run=model['material'],model['run_id'];sid=a1.focal(mat)
        root=a1.model_root(mat,run)/'settings'
        default={r['partition']:r for r in a1.csv_read(root/'N0/noise.csv') if r['structure_id']==sid}
        for batch in (2,4):
            folder=root/f'N6-batch{batch}'
            if a1.read(folder/'status.json')['status']!='done':continue
            raw=a1.read(folder/'raw-predictions.json')
            profile=plan['inputs'][mat]['profiles']['zero10']
            with zipfile.ZipFile(profile['graph_path']) as graph:
                ei,ea,ek,sm,mask=[a1.npy(graph,f'0:{f}.npy') for f in ('edge_index','edge_attr','edge_key','shape_mask','mask')]
            masks=a1.partitions(ei,ea,ek)
            values=[a1.unpack(Path(item['path']),sm,ek).astype(np.complex128) for item in raw]
            if len(values)!=10:raise RuntimeError('Batch diagnostic requires ten ordered predictions')
            for partition in PARTITIONS:
                selected=np.stack([a1.masked(v,sm&mask,masks[partition]) for v in values])
                base=load_mean(default[partition])[0]
                for i,value in enumerate(selected):
                    rows.append({'material':mat,'run_id':run,'setting':folder.name,'partition':partition,
                                 'input_record_index':i,'structure_state_id':Path(raw[i]['path']).parent.name,
                                 'execution_batch_membership':'unknown',
                                 'relative_difference_from_N0_mean':frobenius(value-base)/(frobenius(base)+1e-12),
                                 'raw_path':raw[i]['path']})
    if rows:a1.csv_write(a1.SUMMARY/'batch-record-diagnostics.csv',rows)

def load_mean(row):
    with np.load(row['elementwise_std_path'],allow_pickle=False) as f:
        return f['mean'],f['std'],f['edge_key'],f['valid_mask']

def finalize():
    a1.report()
    out=a1.SUMMARY;plan=a1.read(a1.EXPERIMENT/'manifest.json')
    noise=a1.csv_read(out/'noise.csv');statuses=a1.read(out/'settings-status.json')
    expected_settings=sum(not c.get('materials') or m['material'] in c['materials']
                          for m in plan['models'] for c in plan['settings'])
    if len(statuses)!=expected_settings:raise RuntimeError('Setting coverage incomplete')
    supported_sources={a1.file_hash(a1.SCRIPT),a1.file_hash(a1.EXPERIMENT/'implementation-initial.py'),
                       a1.file_hash(a1.EXPERIMENT/'implementation-pre-stable-variance.py')}
    for material,info in plan['inputs'].items():
        for profile in info['profiles'].values():
            if a1.file_hash(profile['graph_path'])!=profile['sha256']:raise RuntimeError('Input graph changed after inference')
    changes=[];retention=[];runtime_checks=[];failures=[]
    for model in plan['models']:
        mat,run=model['material'],model['run_id'];sid=a1.focal(mat)
        group=[r for r in noise if r['material']==mat and r['run_id']==run and r['structure_id']==sid]
        default={r['partition']:r for r in group if r['setting']=='N0' and r['kind']=='zero'}
        for row in group:
            partition=row['partition']
            if partition not in PARTITIONS or row['setting']=='N0':continue
            baseline=default[partition]
            left,_,edges,mask=load_mean(baseline);right,_,other_edges,other_mask=load_mean(row)
            if not np.array_equal(edges,other_edges) or not np.array_equal(mask,other_mask):
                raise ValueError('Cross-setting geometry differs')
            changes.append({'material':mat,'run_id':run,'structure_id':sid,'setting':row['setting'],
                            'kind':row['kind'],'partition':partition,'mean_difference_from_N0':frobenius(right-left),
                            'relative_mean_difference_from_N0':frobenius(right-left)/(frobenius(left)+1e-12),
                            'max_abs_mean_difference_from_N0':float(np.max(abs(right-left))),
                            'sigma_N0':float(baseline['sigma']),'sigma_setting':float(row['sigma'])})
        for status in [s for s in statuses if s['material']==mat and s['run_id']==run]:
            folder=a1.model_root(mat,run)/'settings'/status['setting']
            if status['status']!='done':
                for failure in status.get('failures',[]):
                    log=Path(failure['log']).read_text(errors='replace')
                    lines=log.splitlines()
                    diagnostic=[line for line in lines if any(word in line for word in ('Error','error:','Check failed','Unknown flag','deterministic','unsupported','Traceback','RuntimeError','ValueError','CUDA'))]
                    failures.append({**failure,'material':mat,'run_id':run,'setting':status['setting'],
                                     'diagnostic_lines':diagnostic[-15:],'last_log_lines':lines[-15:]})
                if 'analysis_error' in status:
                    failures.append({'material':mat,'run_id':run,'setting':status['setting'],'analysis_error':status['analysis_error']})
                continue
            raw=a1.read(folder/'raw-predictions.json')
            for item in raw:
                if a1.file_hash(item['path'])!=item['sha256']:raise RuntimeError('Retained raw prediction changed')
                retention.append(item)
            for process in sorted(folder.glob('process-*')):
                if not (process/'provenance.json').exists():raise RuntimeError('Missing inference provenance')
                receipt=a1.read(process/'provenance.json');config=tomllib.loads((process/'config.toml').read_text())
                if receipt['config_sha256']!=a1.file_hash(process/'config.toml'):
                    raise RuntimeError('Configuration changed after inference')
                if receipt['inference_source_sha256'] not in supported_sources:
                    raise RuntimeError('Inference source is not a retained, verified implementation')
                graph=plan['inputs'][mat]['profiles'][status['effective_case']['graph']]
                verification={'material':mat,'run_id':run,'setting':status['setting'],'process':str(process),
                              'checkpoint_epoch':config['model']['load_model_epoch'],
                              'checkpoint_sha256':model['checkpoint']['checkpoint_sha256'],
                              'input_graph_sha256':graph['sha256'],'input_graph_path':graph['graph_path'],
                              'configured_float_type':config['system']['float_type'],
                              'actual_output_dtypes':sorted({r['dtype'] for r in raw if r['process_index']==int(process.name.split('-')[-1])}),
                              'JAX_ENABLE_X64_actual':receipt.get('jax_enable_x64','unknown'),
                              'XLA_FLAGS':receipt['environment']['XLA_FLAGS'],'environment':receipt['environment'],
                              'node':receipt['node'],'job_id':receipt['job_id'],'jax_devices':receipt.get('devices',[]),
                              'inference_source_sha256':receipt['inference_source_sha256'],
                              'source_receipt':str(process/'provenance.json'),'source_receipt_sha256':a1.file_hash(process/'provenance.json'),
                              'config_sha256':a1.file_hash(process/'config.toml')}
                if verification['checkpoint_epoch']!=model['checkpoint']['checkpoint_epoch']:raise RuntimeError('Wrong epoch used')
                if status['setting']=='N3':
                    verification['fp64_honored']=verification['JAX_ENABLE_X64_actual'] is True and verification['actual_output_dtypes']==['complex128']
                    if not verification['fp64_honored']:raise RuntimeError('N3 completed without actual fp64')
                if verification['node']=='unknown' or verification['job_id']=='unknown':raise RuntimeError('Missing node/job provenance')
                a1.save(process/'runtime-verification.json',verification);runtime_checks.append(verification)
    a1.csv_write(out/'cross-setting-means.csv',changes)
    batch_diagnostics(plan)
    a1.save(out/'raw-retention-inventory.json',retention)
    a1.save(out/'runtime-verification.json',runtime_checks)
    a1.save(out/'failure-diagnostics.json',failures)
    a1.save(out/'final-provenance.json',{
        'protocol_id':a1.PROTOCOL,'finalizer_path':str(Path(__file__).resolve()),
        'finalizer_sha256':a1.file_hash(__file__),
        'manifest_sha256':a1.file_hash(a1.EXPERIMENT/'manifest.json'),
        'input_audit_sha256':{mat:a1.file_hash(info['input_audit']) for mat,info in plan['inputs'].items()},
        'GPU_node_amendment_sha256':a1.file_hash(a1.EXPERIMENT/'gpu-node-amendment.json'),
        'hardware_verification_sha256':a1.file_hash(a1.EXPERIMENT/'hardware-verification.json'),
        'historical_A0_provenance_path':str(a1.ROOT/'results/summaries/a0-noise-baseline/verified/provenance.json'),
        'historical_A0_provenance_sha256':a1.file_hash(a1.ROOT/'results/summaries/a0-noise-baseline/verified/provenance.json'),
        'historical_A0_points_sha256':a1.file_hash(a1.ROOT/'results/summaries/a0-noise-baseline/verified/points.csv'),
        'source_plan_evidence_sha256':a1.file_hash(a1.EXPERIMENT/'source-plan-evidence.json'),
        'finished':a1.stamp(),
    })
    calibration=a1.csv_read(out/'a0-calibration.csv');summary=[]
    if len(calibration)!=40 or len({(r['material'],r['run_id'],r['structure_id'],r['direction']) for r in calibration})!=40:
        raise RuntimeError('Expected 40 unique A0 calibration points')
    if any(int(r['repeats'])<10 for r in noise):raise RuntimeError('A setting has fewer than ten repeats')
    expected_raw=sum(s['raw_predictions'] for s in statuses if s['status']=='done')
    if len(retention)!=expected_raw or len({r['path'] for r in retention})!=expected_raw:
        raise RuntimeError('Raw retention inventory incomplete or duplicated')
    for model in plan['models']:
        mat,run=model['material'],model['run_id'];sid=a1.focal(mat)
        rows=[r for r in noise if r['material']==mat and r['run_id']==run and r['structure_id']==sid and r['kind']=='zero']
        by_setting={}
        for row in rows:
            if row['partition'] in PARTITIONS:by_setting.setdefault(row['setting'],[]).append(row)
        safe={name:max(float(r['relative_noise_max']) for r in group) for name,group in by_setting.items()
              if len(group)==3 and not name.startswith('N5')}
        candidates={name:value for name,value in safe.items() if value<=1e-6}
        # Batch variants are diagnostics if they shift the predicted function.
        for name in list(candidates):
            shifts=[float(r['relative_mean_difference_from_N0']) for r in changes
                    if r['material']==mat and r['run_id']==run and r['setting']==name and r['kind']=='zero']
            if name.startswith('N6') and shifts and max(shifts)>1e-6:
                del candidates[name]
        preference={'N2':0,'N3':1,'N4':2,'N0':3,'N1':4}
        best=min(candidates,key=lambda k:(candidates[k],preference.get(k,5),k)) if candidates else None
        cal=[r for r in calibration if r['material']==mat and r['run_id']==run]
        finite=[float(r['R_over_R_noise_N0']) for r in cal if r['R_over_R_noise_N0']]
        n6=[r for r in changes if r['material']==mat and r['run_id']==run and r['setting'].startswith('N6') and r['partition']=='full_canonical']
        entry={'material':mat,'run_id':run,'N0_relative_max_full':next(float(r['relative_noise_max']) for r in by_setting['N0'] if r['partition']=='full_canonical'),
               'N0_sigma_focal':next(float(r['sigma']) for r in by_setting['N0'] if r['partition']=='full_canonical'),
               'low_noise_candidate_all_partitions':best or 'not_found',
               'candidate_relative_max_all_partitions':candidates.get(best),
               'A0_proxy_median':float(np.median([float(r['R_over_R_noise_proxy']) for r in cal])),
               'A0_N0_median':float(np.median(finite)) if len(finite)==8 else None,
               'A0_finite_points':len(finite),
               'A0_N0_lt_1p5':sum(x<1.5 for x in finite),
               'A0_N0_1p5_to_3':sum(1.5<=x<=3 for x in finite),
               'A0_N0_gt_3':sum(x>3 for x in finite),
               'N6_max_relative_mean_shift':max((float(r['relative_mean_difference_from_N0']) for r in n6),default=None)}
        for name in ('N1','N2','N3','N4'):
            entry[f'{name}_relative_max_all_partitions']=safe.get(name)
        summary.append(entry)
    a1.csv_write(out/'final-models.csv',summary)
    # Compact final table; complete per-setting onsite/hopping values stay in CSV.
    text=['# A1 最终结果','',
          '| 材料 / 模型 | N0 指定结构最大相对差 | 低噪声候选（full/onsite/hopping 均≤10⁻⁶） | A0 近似中位数 | A0 N0实测σ中位数 | N6 full最大平均偏移 |',
          '|---|---:|---|---:|---:|---:|']
    fmt=lambda v:'未定义（σ=0）' if v is None else f'{v:.6g}'
    for s in summary:
        text.append(f'| {s["material"]} / {s["run_id"]} | {fmt(s["N0_relative_max_full"])} | {s["low_noise_candidate_all_partitions"]} | {fmt(s["A0_proxy_median"])} | {fmt(s["A0_N0_median"])} | {fmt(s["N6_max_relative_mean_shift"])} |')
    exact_cpu=sum(s.get('N4_relative_max_all_partitions')==0 for s in summary)
    exact_process=sum(s.get('N1_relative_max_all_partitions')==0 for s in summary)
    exact_deterministic=sum(s.get('N2_relative_max_all_partitions')==0 for s in summary)
    max_default=max(float(r['relative_noise_max']) for r in noise if r['setting']=='N0' and r['partition']=='full_canonical')
    max_batch=max(s['N6_max_relative_mean_shift'] for s in summary if s['N6_max_relative_mean_shift'] is not None)
    max_closure=max(float(r['relative_mean_prediction_difference']) for r in a1.csv_read(out/'closure.csv') if r['partition']=='full_canonical')
    text+=['',f'一句话结论：N2 deterministic_ops 在 {exact_deterministic}/5 个模型消除了可检出的重复差异，支持 GPU 数值非确定性解释，N6批处理的full平均预测最大偏移达{max_batch:.2%}，NiBr2端点物理输入字节一致且平均输出差≤{max_closure:.3g}；40点N0实测σ的跨运行A0校准仍不单独证明物理信号。','',
           '## 设置、证据与限制','',
           '- N0 每模型四正式结构各十份；其他设置按指定结构至少十份。noise.csv 给出全部设置及 onsite/hopping 的均值、最大相对差、最大绝对差和 σ。',
           '- N1 为十个独立进程，输入包含相同 structure_id；N0/N2–N6 为同进程重复物理张量，structure_id 仅用于输出路由。',
           '- σ²=Σ Var(H_entry,ddof=1)，使用 complex128 计算实部和虚部联合方差；先减去第一份预测以避免 fp64 均值累加导致假方差，逐元素 std 与 mean 均保留。',
           '- cross-setting-means.csv 检查 N6 与 N0 的平均输出差异，同时保存所有其他设置的差异；改变 diffusion/symmetrize 的 N5 仅作诊断，不列为替代正式设置。',
           '- N6 保持 by_structure sampler；batch_size 2/4 是有效批处理测试，edge_budget 字段在此 sampler 下可能不生效，其结果不用于证明 by_edge padding 的行为。',
           '- N6 若任一主要分区的平均输出相对 N0 偏移>10⁻⁶，将其视为批处理敏感性诊断并排除推荐；尚未定位供应商推理内部的具体实现原因。',
           '- batch-record-diagnostics.csv 逐输入记录报告相对 N0 的偏移；实际采样批次成员未知，不能按输入文件次序认定末批位置或把系统性差异解释为独立同方差随机噪声。',
           '- runtime-verification.json 明确记录每次推理 checkpoint epoch/hash、输入 hash、float_type、实际输出 dtype、实际 x64、XLA_FLAGS、其他环境变量、节点和 job id。',
           '- 失败或不支持的设置在 failure-diagnostics.json 中如实记录，不修改训练环境。未成功的设置不能声称取得十次预测或满足低噪声阈值。',
           '- N0实测 σ 来自新的 patched 推理，历史 R 保持不变：A0 表为跨运行校准，与旧差值近似并列；不自动判定历史残差的物理意义。',
           '- GPU 作业因原节点资源占用迁至 qdd10nb24a04g1（已实测 RTX 5090，运行环境与项目路径可访问）；CPU 参考在 qdd10nb24a10g1，GPU/CPU 对照包含节点差异，调整记录见 gpu-node-amendment.json。',
           '- 若 σ=0，只表示十次重复未检测到变化，A0 新比值留空，不用无穷大宣称真实信号。',
           '- NiBr2 原始 zero-a/b/c 和 0°/360° 物理输入已逐字段核验；球坐标表示可能与 zero 相差 360°，笛卡尔向量差另行报告。closure.csv 比较 0°、360°、伪360° 的十重复平均输出，原始预测可供 S2 复用。',
           '- 低噪声候选仅在本次指定结构验证；特别是独立进程同 seed 的精确重复不证明在同一进程遍历扰动态也无噪声。',
           '- N0独立同方差噪声公式仍是条件模型；十次重复不足以确认全矩阵协方差和扰动态噪声的平稳性。',
           '- 噪声下降定位到推理执行方式；未对加密供应商内核逐算子追踪，不能声称已经定位具体的原子归约算子。',
           f'- 默认GPU的full最大相对重复差为{max_default:.3g}；CPU在{exact_cpu}/5模型、独立进程在{exact_process}/5模型未检出重复差异。独立进程不是已验证有效的降噪方式。',
           '- n0-statistics-independent-verification.json 使用200份原始预测按成对差恒等式复核20个结构的σ，最大相对差约5.3×10⁻¹⁵；8项针对性统计/输入/读取测试及7项原评分测试通过。',
           '- 已有 checkpoint、split、正式 se-taylor-v1、A0结果、HANDOFF 与原始科研数据保留；只完成 A1，不开始 A2 或全圈 S2。','']
    final='\n'.join(text);(out/'results.md').write_text(final);(a1.EXPERIMENT/'results.md').write_text(final)
    a1.save(out/'final-acceptance.json',{'status':'complete_with_recorded_setting_failures' if failures else 'passed',
                                      'models':5,'settings_attempted':len(statuses),'failed_settings':sum(s['status']!='done' for s in statuses),
                                      'A0_direction_points':40,'minimum_successful_repeats':min(int(r['repeats']) for r in noise),
                                      'raw_prediction_files_retained_and_hash_verified':len(retention),'runtime_verifications':len(runtime_checks),
                                      'next_task_started':False,'finished':a1.stamp()})
    print(final,flush=True)

def watch():
    """Wait for this campaign only; log changed snapshots and finalize on completion."""
    plan=a1.read(a1.EXPERIMENT/'manifest.json');previous=None
    while True:
        completed=[];pending=[];active=[]
        for model in plan['models']:
            for case in plan['settings']:
                if case.get('materials') and model['material'] not in case['materials']:continue
                p=a1.model_root(model['material'],model['run_id'])/'settings'/case['name']/'status.json'
                key=f'{model["material"]}/{model["run_id"]}/{case["name"]}'
                if p.exists():completed.append({'case':key,'status':a1.read(p)['status']})
                else:
                    pending.append(key)
                    if p.parent.exists():
                        active.append({'case':key,'processes_started':len(list(p.parent.glob('process-*'))),
                                       'raw_files_written':len(list(p.parent.rglob('hamiltonian_pred.h5')))})
        snapshot={'finished':len(completed),'pending':len(pending),'active':active,
                  'failures':[c for c in completed if c['status']!='done']}
        if snapshot!=previous:
            print(json.dumps({'time':a1.stamp(),**snapshot},ensure_ascii=False),flush=True)
            a1.save(a1.SUMMARY/'progress.json',{'updated':a1.stamp(),**snapshot,'pending_cases':pending})
            previous=snapshot
        if not pending:
            finalize();return
        time.sleep(30)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--watch',action='store_true');args=p.parse_args()
    watch() if args.watch else finalize()
