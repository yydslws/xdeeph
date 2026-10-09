from pathlib import Path
import json,csv,sys,zipfile,io
import numpy as np
ROOT=Path('/share/lws/projects/xdeeph');OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
from evaluation.physical_consistency import decode_graph_labels,read_hdf5_blocks
from evaluation.smoothness.score import npy
from common.paths import file_sha256

def main():
    m=json.loads((OUT/'manifest.json').read_text());a=json.loads((OUT/'analysis.json').read_text());rows=a['rows'];comp=a['comparisons']
    assert len(rows)==28
    audit=json.loads((OUT/'forward-audit.json').read_text())
    assert {r['job'] for r in audit}>={'batch-4-fp32-b1','batch-4-fp64-b1','batch-4-fp64-b2','batch-4-fp64-b4'}
    assert all(r['raw_forward_to_saved_MAE']==0 for r in audit)
    wigner=json.loads((OUT/'wigner-batch-invariance.json').read_text())
    assert len(wigner)==6 and all(r['matched_edges']==984 and r['max_abs_difference']==0 for r in wigner)
    table=[]
    for run,bsizes in [('batch-4',(1,2,4)),('capacity-scan-gaussian-n160-long',(2,))]:
        for precision in ('fp32','fp64'):
            for bs in bsizes:
                sub=[r for r in rows if (r['model'],r['precision'],r['batch_size'])==(run,precision,bs)]
                mae={sid:float(np.mean([r['DFT_MAE_complex_modulus'] for r in sub if r['source_id']==sid])) for sid in {r['source_id'] for r in sub}}
                d=next((r for r in comp if (r['model'],r['precision'],r['batch_size'])==(run,precision,bs)),None)
                table.append({'model':'batch-4' if run=='batch-4' else 'G160-long','training_validation_batch':'4 / 4' if run=='batch-4' else '1 / 1','precision':precision,'inference_batch':bs,'MAE_84_4':mae['84_4'],'MAE_32_6':mae.get('32_6'),'duplicate_output_MAE':d['prediction_MAE'] if run!='batch-4' else None})
    # Read-only reuse of the exact source structure's retained batch-one output.
    old=list(csv.DictReader((ROOT/'results/CrI3/fp64-noise-validation-v1/capacity-scan-gaussian-n160-long/batch-mae.csv').open()))
    reference=next(r for r in old if r['structure_id']=='84_4' and r['batch_size']=='1');reference_path=Path(reference['raw_path'])
    assert file_sha256(reference_path)==reference['raw_sha256']
    with zipfile.ZipFile(m['profiles']['duplicate']['graph']) as z:
        keys=npy(z,'0:edge_key.npy');sm=npy(z,'0:shape_mask.npy');mask=sm&npy(z,'0:mask.npy')
        mapping=np.load(io.BytesIO(z.read('__info__:elements_orbital_map.npy')),allow_pickle=True).item();common=int(npy(z,'__info__:common_orbital_num.npy'))
        counts=np.array([sum(2*int(l)+1 for l in mapping[int(x)]) for x in npy(z,'0:x.npy')])
        flatten=lambda v:np.concatenate([b.ravel() for b in v])
        lab=flatten(decode_graph_labels(npy(z,'0:label.npy'),sm,keys,counts,common));valid=flatten(decode_graph_labels(mask.astype(np.complex128),sm,keys,counts,common)).real.astype(bool)
        pred=flatten(read_hdf5_blocks(reference_path,keys,counts));baseline=float(np.mean(abs(pred[valid]-lab[valid])))
        assert abs(baseline-float(reference['DFT_MAE_complex_modulus']))<1e-15
    (OUT/'baseline-reference.json').write_text(json.dumps({'read_only_retained_reference':reference,'recomputed_MAE':baseline},indent=2))
    lines=['训练和 validation 的 `sampler_type` 均为 `by_structure`；各自 batch_size 见表。历史模型为 CrI3 backbone sweep `batch-4`、epoch 293；正式模型为 `capacity-scan-gaussian-n160-long`、epoch 338。', '',
           'MAE 为全部有效复数 Hamiltonian 元素误差模长的均值，保留原始 H 数值单位。历史模型固定输入 `[84_4,32_6,84_4,32_6]`，副本使用不同 `structure_id`，表内每个结构取两份 MAE 均值；采样器实际重排为 batch=1 逐份处理、batch=2 两份 32_6 后两份 84_4、batch=4 四份一起处理，因此 batch=2/4 的组成也不同。正式模型输入两份相同的 `84_4`。', '',
           '| 模型 | 训练 / validation batch | 精度 | 推理 batch | 84_4 DFT MAE | 32_6 DFT MAE | 同 batch 双份输出 ΔMAE |',
           '|---|---:|---|---:|---:|---:|---:|']
    fmt=lambda x:'—' if x is None else f'{x:.6e}'
    for r in table:lines.append(f'| {r["model"]} | {r["training_validation_batch"]} | {r["precision"]} | {r["inference_batch"]} | {fmt(r["MAE_84_4"])} | {fmt(r["MAE_32_6"])} | {fmt(r["duplicate_output_MAE"])} |')
    lines += ['',f'正式模型双份输出只有舍入量级差异；该结构保留的单结构 fp32 推理 MAE，经本次 CPU 重算为 `{baseline:.6e}`。', '',
              '前向边界核对：恢复边排序和各结构局部节点编号后，物理输入、标签及 mask 与源图一致，边未跨结构；同一结构在 fp64 batch=1/4 中的 984 条 hopping 边、l=0..5 Wigner 矩阵逐元素一致；写文件前预测与最终 HDF5 数值逐元素一致。', '',
              '判断：模型前向计算依赖 batch 的大小/组成，较大的误差不是输出 ID 路由或 fp32 舍入造成的。', '',
              '配置与日志：']
    for run in ('batch-4','capacity-scan-gaussian-n160-long'):
        base=ROOT/'checkpoints/CrI3'/run
        lines.append(f'- {run}：[训练配置]({base}/model/train.toml:64)、[训练与 validation 日志]({base}/deepx.log:37)。')
    lines += ['',f'原始推理配置、日志、HDF5、写文件前的预测张量均保留在本目录；[逐份 MAE]({OUT}/mae.csv)、[副本差异]({OUT}/duplicate-comparison.csv)、[前向输入与输出核对]({OUT}/forward-audit.json)、[完整分析]({OUT}/analysis.json)。', '',
              f'28 份新预测、8 个设置全部完成；原 checkpoint、配置、训练日志、split 等 {a["protected_files_unchanged"]} 个受保护文件的 SHA256 均未改变。没有训练、修改旧结果或更新 HANDOFF。']
    (OUT/'results.md').write_text('\n'.join(lines)+'\n');(OUT/'table.json').write_text(json.dumps(table,indent=2));print('\n'.join(lines))
if __name__=='__main__':main()
