from pathlib import Path
import csv
import json

OUT = Path(__file__).resolve().parent
with (OUT / 'T4.csv').open() as stream:
    t4 = {r['magnetic_input']: float(r['relative_batch_difference']) for r in csv.DictReader(stream)}
summary = {
    'T1': 'A 最优 n=1，B 最优 n=4；n=8 相对单份输出差异分别为 6.156% 和 3.539%，同 batch 副本一致。',
    'T2': '更换同伴改变 84_4 输出：A 2.70e-5–7.48e-5，B 8.97e-5–1.22e-4；反转顺序仅约 3e-16。',
    'T3': '差异几乎全部在 hopping；I–I 占 77.743%，自旋非对角占 3.079%，p–d/d–p 占 62.079%。',
    'T4': 'bs2 相对 bs1：' + '；'.join(f'{k} {100*v:.5f}%' for k, v in t4.items()) + '。',
    'T5': '首差异：磁性尾部第 0 个 edge update 的 TRLayerNorm，29.292%；缩放 0.707082≈1/√2，最终 H 差异 2.645%。',
    'T6': '源模型覆盖 batch_size（4）、sampler_type（by_structure）、edge_budget（8192）；float_type=fp64 生效；零训练更新。',
}
conclusion = {
    'sentence': '问题最可能出在磁性尾部 edge update 的 TRLayerNorm：归一化错误地包含 batch/边维度，主导表现为按数量缩放，并伴随较弱的跨结构统计量泄漏；具体 reduction 公式未经源码验证。'
}
for name, value in [('summary.json', summary), ('conclusion.json', conclusion)]:
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
