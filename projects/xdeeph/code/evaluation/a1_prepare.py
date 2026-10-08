"""Prepare the retained A1 matrix and byte audit without importing DeepH or running inference."""
import hashlib
import json
from pathlib import Path
import shlex
import tomllib
import zipfile

import numpy as np

from common.paths import project_root, file_sha256
from evaluation.smoothness.noise_source import config_for, FLAGS, settings
from evaluation.smoothness.inputs import npy


def prepare():
    root = project_root()
    experiment = root / 'experiments/a1-noise-source'
    output = experiment / 'cpu-prep-20261008'
    output.mkdir(exist_ok=False)
    plan_path = experiment / 'manifest.json'
    plan = json.loads(plan_path.read_text())
    support = []
    for environment in ('deeph', 'deeph-xlafix'):
        site = Path('/share/lws/environments') / environment / 'lib/python3.12/site-packages'
        package = site / 'deepx'
        valid = next(package.glob('*/CONFIG_INFER_VALID.toml'))
        default = valid.with_name('CONFIG_INFER_DEFAULT.toml')
        allowed = tomllib.loads(valid.read_text())['system']['float_type']
        if 'fp64' not in allowed:
            raise ValueError(f'fp64 unsupported in {environment}')
        protected = valid.with_name('XCan1A0s4Bd12aw8x.py')
        metadata = next(site.glob('deepx*.dist-info/METADATA'))
        versions = [line for line in metadata.read_text().splitlines() if line.startswith(('Name:', 'Version:'))]
        support.append({'environment': environment, 'distribution': versions, 'config_supports_fp64': True,
                        'allowed_float_types': allowed,
                        'evidence': [{'path': str(p), 'sha256': file_sha256(p)} for p in (valid, default, protected, metadata)],
                        'valid_config_line': 5, 'default_config_line': 5,
                        'implementation_source': str(protected),
                        'implementation_inspection': 'Pyarmor-protected; dtype conversion body not readable',
                        'actual_inference_dtype_verified_this_task': False})
    (output / 'fp64-source-evidence.json').write_text(json.dumps(support, indent=2) + '\n')
    configs = []
    historical_failures = []
    cases = [case for case in settings() if case['name'] != 'N0-closure']
    for model in plan['models']:
        material, run = model['material'], model['run_id']
        for case in cases:
            profile = plan['inputs'][material]['profiles'][case['graph']]
            if file_sha256(profile['graph_path']) != profile['sha256']:
                raise ValueError('Retained A1 graph changed')
            env = {'XLA_FLAGS': FLAGS + (' --xla_gpu_deterministic_ops=true' if case.get('deterministic') else ''),
                   'JAX_ENABLE_X64': '1' if case.get('float_type') == 'fp64' else '0',
                   'JAX_PLATFORMS': 'cpu' if case.get('cpu') else None,
                   'JAX_PLATFORM_NAME': None, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                   'JAX_COMPILATION_CACHE_DIR': str(output / material / run / case['name'] / 'jax-cache'),
                   'JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES': 'none',
                   'PYTHONPATH': str(root / 'tmp/smoke-g128-xlafix-20261005/runtime') + ':' + str(root / 'code'),
                   'CUDA_VISIBLE_DEVICES': '' if case.get('cpu') else None}
            for process in range(case.get('processes', 1)):
                folder = output / material / run / case['name'] / f'process-{process:02d}'
                folder.mkdir(parents=True)
                text = config_for(model, case, profile, folder / 'outputs')
                parsed = tomllib.loads(text)
                expected = {'float_type': case.get('float_type', 'fp32'), 'device': 'cpu*1' if case.get('cpu') else 'gpu*1'}
                if any(parsed['system'][k] != v for k, v in expected.items()):
                    raise ValueError('Incorrect precision/device matrix')
                if (parsed['model']['diffusion_iterations'] != case.get('diffusion', 2)
                        or parsed['process']['infer']['target_symmetrize'] != case.get('symmetrize', True)
                        or parsed['data']['dataloader']['batch_size'] != case.get('batch_size', 1)
                        or parsed['data']['dataloader']['edge_budget'] != case.get('edge_budget', 8192)):
                    raise ValueError('Incorrect diagnostic setting')
                config = folder / 'config.toml'
                config.write_text(text)
                (folder / 'environment.json').write_text(json.dumps(env, indent=2) + '\n')
                # Null means unset/inherit as described; no environment file is sourced here.
                commands = ['# Preparation only. GPU cases inherit scheduler CUDA_VISIBLE_DEVICES.']
                for key, value in env.items():
                    if value is None:
                        if key != 'CUDA_VISIBLE_DEVICES':
                            commands.append('unset ' + key)
                    else:
                        commands.append(f'export {key}={shlex.quote(value)}')
                (folder / 'environment.sh').write_text('\n'.join(commands) + '\n')
                configs.append({'material': material, 'run_id': run, 'setting': case['name'], 'process': process,
                                'config': str(config), 'config_sha256': file_sha256(config),
                                'input_sha256': profile['sha256'], 'checkpoint_epoch': model['checkpoint']['checkpoint_epoch'],
                                'checkpoint_sha256': model['checkpoint']['checkpoint_sha256']})
            old = root / 'results' / material / plan['protocol_id'] / run / 'settings' / case['name'] / 'status.json'
            if old.exists():
                status = json.loads(old.read_text())
                if status.get('status') == 'failed':
                    historical_failures.append({'path': str(old), 'sha256': file_sha256(old), 'record': status})
    if len(configs) != 120:
        raise ValueError(f'Expected 120 process configs, found {len(configs)}')
    material = 'CrI3'
    graph = root / 'experiments/v3-gated-evaluation-20261001/CrI3/inputs-formal-preserved/zero/CrI3-magnetic-smoothness-zero.infer-HwithM.memory.npz'
    audit = []
    with zipfile.ZipFile(graph) as archive:
        ids = npy(archive, '__info__:all_structure_id.npy').tolist()
        for sid in ('20_7', '32_6', '74_9', '84_4'):
            indices = [ids.index(sid + '__zero-' + rep) for rep in ('a', 'b', 'c')]
            fields = sorted(name.split(':', 1)[1] for name in archive.namelist() if name.startswith(f'{indices[0]}:'))
            for left, right in ((0, 1), (0, 2), (1, 2)):
                for field in fields:
                    first = archive.read(f'{indices[left]}:{field}')
                    second = archive.read(f'{indices[right]}:{field}')
                    a, b = npy(archive, f'{indices[left]}:{field}'), npy(archive, f'{indices[right]}:{field}')
                    equal = first == second and a.shape == b.shape and a.dtype == b.dtype
                    if field != 'structure_id.npy' and not equal:
                        raise ValueError(f'Physical zero input differs: {sid}/{field}')
                    audit.append({'structure_id': sid, 'pair': 'abc'[left] + 'abc'[right], 'field': field,
                                  'physical_field': field != 'structure_id.npy', 'payload_byte_equal': first == second,
                                  'dtype_equal': a.dtype == b.dtype, 'shape_equal': a.shape == b.shape,
                                  'dtype': str(a.dtype), 'shape': list(a.shape),
                                  'left_sha256': hashlib.sha256(first).hexdigest(), 'right_sha256': hashlib.sha256(second).hexdigest()})
    evidence = {'source_graph': str(graph), 'source_sha256': file_sha256(graph), 'fields': audit,
                'physical_fields_identical': all(r['payload_byte_equal'] for r in audit if r['physical_field']),
                'whole_records_identical': all(r['payload_byte_equal'] for r in audit)}
    (output / 'cri3-zero-byte-audit.json').write_text(json.dumps(evidence, indent=2) + '\n')
    receipt = {'status': 'prepared_only', 'inference_executed': False, 'slurm_submitted': False,
               'models': 5, 'setting_variants_per_model': 15, 'configs': configs,
               'source_manifest': str(plan_path), 'source_manifest_sha256': file_sha256(plan_path),
               'historical_failures_snapshot': historical_failures, 'fp64_actual_dtype_verified_this_task': False}
    (output / 'preparation.json').write_text(json.dumps(receipt, indent=2) + '\n')
    with (experiment / 'README.md').open('a') as handle:
        handle.write('''\n## 2026-10-08 CPU 配置准备与输入复核\n\n本次仅准备，不运行推理或提交作业。独立目录 `cpu-prep-20261008/` 保存五模型 × 15设置变体；N1每模型十个独立进程配置，共120份可解析TOML，及逐进程environment.json/environment.sh。N0复用四结构各十重复输入，N1单记录，其他设置单结构十重复。\n\n普通deeph与patched deeph-xlafix均为deepx-pack 1.3.2；CONFIG_INFER_VALID.toml第5行明确接受fp64。fp64-source-evidence.json保存配置、默认文件、分发版本及相关源码文件的路径/hash。Python实现经Pyarmor保护，无法只读追踪内部dtype转换；配置支持不等于本次已验证实际complex128输出。本次没有新增实际精度结论，N3同时准备JAX_ENABLE_X64=1。\n\nN2在patched默认XLA_FLAGS后追加deterministic_ops；N4配置cpu*1并设置JAX_PLATFORMS=cpu、CUDA_VISIBLE_DEVICES为空；N5仅诊断；N6保持by_structure，edge_budget可能不生效，不能据此证明by_edge padding。已有失败设置的只读快照保存在preparation.json，未改历史状态。GPU设置的环境文件只作为未来配置，不在本次source或执行。\n\n重新读取CrI3四正式结构的zero-a/b/c，逐对比较全部字段的NPY payload、dtype、shape、SHA256。全部物理字段逐字节一致；structure_id包含a/b/c不同路由标签，因此整条记录不一致。详见cri3-zero-byte-audit.json。本次读取的是保存的输入图，不是预测。\n\n验收：120份配置的precision/device/diffusion/symmetrize/edge_budget/batch_size与定义逐项匹配；四结构物理字段字节校验通过；未修改训练环境、模型、旧预测或HANDOFF。\n''')
    print(json.dumps({'models': 5, 'process_configs': len(configs), 'physical_zero_identical': True,
                      'whole_records_identical': False, 'historical_failures': len(historical_failures)}, ensure_ascii=False))


if __name__ == '__main__':
    prepare()
