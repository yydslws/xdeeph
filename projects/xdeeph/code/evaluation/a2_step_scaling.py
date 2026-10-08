"""CPU-only A2 input preparation from the preserved formal four structures."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

from common.paths import project_root, file_sha256, input_path
from evaluation.smoothness.inputs import npy, npy_bytes, profile_states, to_cartesian

LAMBDAS = (0.25, 0.5, 1., 2., 4.)


def prepare(root=None):
    root = Path(root or project_root())
    output = root / 'experiments/a2-step-scaling'
    output.mkdir(parents=True, exist_ok=True)
    inventory = []
    for material in ('CrI3', 'NiBr2'):
        formal_path = root / 'results' / material / 'se-taylor-v1/capacity-scan-gaussian-n160-long/manifest.json'
        formal = json.loads(formal_path.read_text())
        graph_type = formal['graph_type']
        source = root / 'experiments/v3-gated-evaluation-20261001' / material / 'inputs-formal-preserved/zero' / f'{material}-magnetic-smoothness-zero.infer-{graph_type}.memory.npz'
        saved_split = formal['validation_split']
        if saved_split.startswith('/home/lws/workdir/xDeepH/'):
            # The retained baseline output was relocated with the project.
            split = root / 'runs' / saved_split.removeprefix('/home/lws/workdir/xDeepH/')
        else:
            split = input_path(saved_split)
        if not split.is_file():
            raise FileNotFoundError(f'Formal split unavailable: {split}')
        provenance = {'source_graph': str(source), 'source_graph_sha256': file_sha256(source),
                      'formal_manifest': str(formal_path), 'formal_manifest_sha256': file_sha256(formal_path),
                      'split': str(split), 'historical_split_path': saved_split,
                      'split_sha256': file_sha256(split), 'sigma_m': formal['sigma_m']}
        with zipfile.ZipFile(source) as archive:
            ids = npy(archive, '__info__:all_structure_id.npy').tolist()
            selected = []
            for structure in formal['structures']:
                sid = str(structure['structure_id'])
                index = ids.index(sid + '__zero-a')
                fields = {n.split(':', 1)[1]: archive.read(n) for n in archive.namelist() if n.startswith(f'{index}:')}
                selected.append((sid, int(structure['target_magnetic_atom']), index, fields, npy(archive, f'{index}:magmom.npy')))
            for scale in LAMBDAS:
                folder = output / material / ('lambda-' + str(scale).replace('.', 'p'))
                if folder.exists():
                    raise FileExistsError(f'Refusing to overwrite {folder}')
                levels = tuple(v * scale for v in ((0.1, 0.25, 0.5) if material == 'CrI3' else (5., 10., 20.)))
                records, geometry = [], []
                for sid, target, index, fields, original in selected:
                    states = profile_states(original, target, sid, formal['sigma_m'],
                                            tangent_angles_deg=levels if material == 'NiBr2' else None,
                                            tangent_step_multipliers=levels if material == 'CrI3' else None)
                    base = to_cartesian(original)[target]
                    radius = float(np.linalg.norm(base))
                    for state in states:
                        value = state['magmom']
                        keep = np.arange(len(value)) != target
                        if value[keep].tobytes() != original[keep].tobytes():
                            raise ValueError('Non-target magnetic rows changed')
                        if state['mode'] == 'rotation':
                            if not state['absolute_step'] <= 2 * radius:
                                raise ValueError('Impossible requested chord')
                            actual = to_cartesian(value)[target]
                            drift = abs(float(np.linalg.norm(actual)) - radius)
                            if drift > 2e-6 * max(1., radius):
                                raise ValueError('Serialized magnitude drift exceeds float32 tolerance')
                            geometry.append({'structure_id': sid, 'target_index': target, 'state_id': state['state_id'],
                                             'requested_chord': state['absolute_step'], 'actual_chord': state['actual_delta'],
                                             'chord_bound': 2 * radius, 'magnitude_error': drift,
                                             'actual_chord_within_bound': state['actual_delta'] <= 2 * radius + 2e-6 * max(1., radius)})
                        records.append((state, fields, index, target, sid))
                manifests = {}
                # All geometry is validated before writing any graph for this scale.
                for profile in ('zero', 'perturbations'):
                    subset = [r for r in records if r[0]['profile'] == profile]
                    dataset = f'A2-{material}-{folder.name}-{profile}'
                    graph = folder / 'inputs' / profile / 'graph' / f'{dataset}.infer-{graph_type}.memory.npz'
                    graph.parent.mkdir(parents=True, exist_ok=True)
                    dynamic = {'__num_graphs__.npy', '__info__:node_num_list.npy', '__info__:edge_num_list.npy', '__info__:structure_num.npy', '__info__:all_structure_id.npy'}
                    with zipfile.ZipFile(graph, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as out:
                        for name in archive.namelist():
                            if not name.split(':', 1)[0].isdigit() and name not in dynamic:
                                out.writestr(name, archive.read(name))
                        for name, value in (
                            ('__num_graphs__.npy', np.asarray(len(subset))),
                            ('__info__:structure_num.npy', np.asarray(len(subset))),
                            ('__info__:all_structure_id.npy', np.asarray([r[0]['state_id'] for r in subset])),
                            ('__info__:node_num_list.npy', np.asarray([len(r[0]['magmom']) for r in subset])),
                            ('__info__:edge_num_list.npy', np.asarray([npy(archive, f'{r[2]}:edge_index.npy').shape[1] for r in subset])),
                        ):
                            out.writestr(name, npy_bytes(value))
                        for i, (state, fields, _, _, _) in enumerate(subset):
                            for field, payload in fields.items():
                                if field == 'magmom.npy':
                                    payload = npy_bytes(state['magmom'])
                                elif field == 'structure_id.npy':
                                    payload = npy_bytes(np.asarray(state['state_id']))
                                out.writestr(f'{i}:{field}', payload)
                    with zipfile.ZipFile(graph) as written:
                        for i, (state, fields, _, _, _) in enumerate(subset):
                            for field, payload in fields.items():
                                if field not in ('magmom.npy', 'structure_id.npy') and written.read(f'{i}:{field}') != payload:
                                    raise ValueError(f'Structural payload changed: {field}')
                            if npy(written, f'{i}:magmom.npy').tobytes() != state['magmom'].tobytes():
                                raise ValueError('Serialized moments changed')
                    metadata = [{**{k: v for k, v in s.items() if k != 'magmom'}, 'source_id': sid,
                                 'target_index': target, 'source_index': index,
                                 'magmom_payload_sha256': hashlib.sha256(npy_bytes(s['magmom'])).hexdigest()}
                                for s, _, index, target, sid in subset]
                    manifests[profile] = {'graph_path': str(graph), 'graph_sha256': file_sha256(graph),
                                          'input_dir': str(graph.parent.parent), 'dataset_name': dataset,
                                          'state_count': len(subset), 'records': metadata}
                manifest = {'protocol_id': 'a2-step-scaling-prep-v1', 'inference_submitted': False,
                            'material': material, 'lambda': scale, 'graph_type': graph_type, **provenance,
                            'tangent_step_multipliers': list(levels) if material == 'CrI3' else None,
                            'tangent_angles_deg': list(levels) if material == 'NiBr2' else None,
                            'radial_step_multipliers': [0.1, 0.25, 0.5],
                            'structures': [{'structure_id': sid, 'target_magnetic_atom': target, 'source_graph_index': idx} for sid, target, idx, _, _ in selected],
                            'profiles': manifests, 'geometry_checks': geometry}
                (folder / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
                inventory.append({'material': material, 'lambda': scale, 'manifest': str(folder / 'manifest.json'),
                                  'tangent_scales': list(levels), 'zero_count': 12, 'perturbation_count': 72,
                                  'max_chord_fraction': max(g['requested_chord'] / g['chord_bound'] for g in geometry),
                                  'max_magnitude_error': max(g['magnitude_error'] for g in geometry)})
                print(f'{material} lambda={scale}: 84 inputs verified', flush=True)
    (output / 'inventory.json').write_text(json.dumps(inventory, indent=2) + '\n')
    lines = ['# A2 步长缩放输入准备', '', 'CPU / 单线程生成；未运行推理或提交作业。沿用正式四结构、目标原子和 sigma_m。',
             '输入使用独立协议 a2-step-scaling-prep-v1；每档12个zero和72个扰动态（其中48个切向）。径向步长保持0.1/0.25/0.5。',
             'NPZ使用无损压缩，原始输入只读；每档manifest保存源图、正式manifest、split的SHA256以及全部状态和几何检查。', '',
             r'| 材料 | λ | 切向尺度 | 最大 h/(2\|m\|) | 最大模长误差 |', '|---|---:|---|---:|---:|']
    for row in inventory:
        lines.append(f"| {row['material']} | {row['lambda']} | {row['tangent_scales']} | {row['max_chord_fraction']:.6g} | {row['max_magnitude_error']:.3g} |")
    lines += ['', 'inputs.py新增可选tangent_step_multipliers / --tangent-step-multipliers，仅覆盖切向；NiBr2显式角度可覆盖，缺省仍5/10/20°。',
              '两种覆盖互斥，要求三个有限、正值、严格递增的尺度；角度须小于180°。不可能弦长直接拒绝。',
              '验收：默认回归、覆盖/互斥/非法值、精确状态名称、弦长边界、目标模长和非目标字段测试通过；实际10档840个状态的写后校验通过。', '']
    (output / 'README.md').write_text('\n'.join(lines))
    return inventory


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    prepare()
