#!/usr/bin/env python3
"""Re-predict S1 full circles and analyze them without estimating noise or K."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import zipfile
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from common.paths import checkpoint_binding, file_sha256
from evaluation.directional_benchmark_inputs import (
    FIELDS, choose_sources, from_cartesian, npy_bytes, read_npy,
    rotate_in_plane, tangent_basis, to_cartesian,
)
from evaluation.directional_benchmark_score import graph_geometry, unpack
from evaluation.smoothness.infer import compatible_model, config_text
from evaluation.spectral import partition_masks, power_spectrum

ROOT = Path('/share/lws/projects/xdeeph')
PYTHON = '/share/lws/environments/deeph/bin/python'
RUNTIME_PYTHON = '/share/lws/environments/deeph-xlafix/bin/python'
DEEPh = '/share/lws/environments/deeph-xlafix/bin/deeph'
GUARD = ROOT / 'tmp/smoke-g128-xlafix-20261005/runtime'
INFER_WRAPPER = ROOT / 'control/xlafix-20261005/per-run-cache-20261005/dtr-runtime.py'
SCRIPT = Path(__file__).resolve()
METHOD = 'spec-rough-v1-s1-reanalysis'
OLD_METHOD = 'directional-metric-benchmark-capacity-scan-20260930/capacity-scan'
MODELS = (
    'capacity-scan-gaussian-n96', 'retrain-20261002-basis-gaussian-default128',
    'capacity-scan-gaussian-n160', 'capacity-scan-bessel-n12',
    'capacity-scan-bessel-n16', 'capacity-scan-bessel-n20',
)
PARTITIONS = ('full', 'onsite', 'hopping', 'near-target')


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.writing')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def material_root(material):
    return ROOT / 'results' / material / METHOD


def prepare(material):
    out = material_root(material)
    plan_path = out / 'reprediction/manifest.json'
    if plan_path.exists():
        return json.loads(plan_path.read_text())
    old = json.loads((ROOT / 'results' / material / OLD_METHOD / 'benchmark_manifest.json').read_text())
    source = ROOT / 'experiments/v3-gated-evaluation-20261001' / material / 'inputs-formal-preserved/zero' / f'{material}-magnetic-smoothness-zero.infer-{old["graph_type"]}.memory.npz'
    structures = []
    with zipfile.ZipFile(source) as archive:
        selected = choose_sources(archive, [s['structure_id'] for s in old['structures']])
        names = set(archive.namelist())
        for sid, source_index, target in selected:
            prior = next(s for s in old['structures'] if s['structure_id'] == sid)
            magmom = read_npy(archive, f'{source_index}:magmom.npy')
            vectors = to_cartesian(magmom)
            base = vectors[target]
            radial, tangent, _ = tangent_basis(base)
            if target != prior['target_index'] or not np.allclose(radial, prior['radial'], rtol=0, atol=1e-12) or not np.allclose(tangent, prior['tangent_1'], rtol=0, atol=1e-12) or not np.isclose(np.linalg.norm(base), prior['moment_magnitude'], rtol=0, atol=1e-12):
                raise ValueError(f'Preserved source differs from historical path: {material}/{sid}')
            static = {f: archive.read(f'{source_index}:{f}.npy') for f in FIELDS
                      if f not in ('structure_id', 'magmom') and f'{source_index}:{f}.npy' in names}
            required = set(FIELDS) - {'overlap'} if material == 'CrI3' else set(FIELDS)
            if required - (set(static) | {'magmom', 'structure_id'}):
                raise ValueError(f'Missing graph fields for {sid}')
            dataset = f'{material}-spectral-s1-{sid}'
            graph = out / 'reprediction/inputs' / sid / 'graph' / f'{dataset}.infer-{old["graph_type"]}.memory.npz'
            if graph.exists():
                raise FileExistsError(f'Refusing to overwrite generated graph: {graph}')
            graph.parent.mkdir(parents=True, exist_ok=True)
            records = []
            node_count = len(read_npy(archive, f'{source_index}:x.npy'))
            edge_count = read_npy(archive, f'{source_index}:edge_index.npy').shape[1]
            with zipfile.ZipFile(graph, 'w', compression=zipfile.ZIP_STORED) as target_zip:
                dynamic = {'__num_graphs__.npy', '__info__:node_num_list.npy', '__info__:edge_num_list.npy', '__info__:structure_num.npy', '__info__:all_structure_id.npy'}
                for name in archive.namelist():
                    if not name.split(':', 1)[0].isdigit() and name not in dynamic:
                        target_zip.writestr(name, archive.read(name))
                identifiers = [f'{sid}__full-{i:03d}' if i < 72 else f'{sid}__full-closure' for i in range(73)]
                for name, array in (
                    ('__num_graphs__.npy', np.asarray(73, dtype=np.int64)),
                    ('__info__:structure_num.npy', np.asarray(73, dtype=np.int64)),
                    ('__info__:node_num_list.npy', np.full(73, node_count, dtype=np.int64)),
                    ('__info__:edge_num_list.npy', np.full(73, edge_count, dtype=np.int64)),
                    ('__info__:all_structure_id.npy', np.asarray(identifiers)),
                ):
                    target_zip.writestr(name, npy_bytes(array))
                for i, state_id in enumerate(identifiers):
                    changed = vectors.copy()
                    changed[target] = rotate_in_plane(base, tangent, i * 5.0)
                    serialized = from_cartesian(magmom, changed)
                    if not np.allclose(serialized[:, 1], magmom[:, 1], rtol=1e-6, atol=0):
                        raise ValueError('Rotation changed moment magnitude')
                    target_zip.writestr(f'{i}:structure_id.npy', npy_bytes(np.asarray(state_id)))
                    target_zip.writestr(f'{i}:magmom.npy', npy_bytes(serialized))
                    for field, payload in static.items():
                        target_zip.writestr(f'{i}:{field}.npy', payload)
                    records.append({'state_id': state_id, 'angle_deg': i * 5.0})
            structures.append({'structure_id': sid, 'target_index': target, 'dataset_name': dataset,
                               'graph_path': str(graph), 'graph_sha256': file_sha256(graph),
                               'records': records, 'historical_path_verified': True})
    models = []
    for run in MODELS:
        binding = checkpoint_binding(material, run)
        if binding['stage'] != 'short' or binding['budget'] != 44000:
            raise ValueError('Expected short 44000-budget checkpoint')
        source_model = Path(binding['model_path'])
        model = compatible_model(material, run, source_model)
        ep = binding['checkpoint_epoch']
        for kind in ('params', 'states'):
            if not (model / kind / 'best.pytree' / f'epoch_{ep}').is_dir():
                raise ValueError(f'Missing epoch {ep}: {model}/{kind}')
        models.append({'run_id': run, 'label': ('G' if binding['basis_type'] == 'gaussian' else 'B') + str(binding['absolute_basis_num']),
                       'model_path': str(source_model), 'runtime_model_path': str(model), 'checkpoint_epoch': ep,
                       'checkpoint_sha256': binding['checkpoint_sha256'],
                       'historical_model_id': None if 'retrain' in run else run,
                       'historical_checkpoint_comparable': 'retrain' not in run})
    plan = {'analysis_id': METHOD, 'material': material, 'status': 'prepared', 'prediction_kind': 'new_inference',
            'graph_type': old['graph_type'], 'source_cache': str(source), 'source_sha256': file_sha256(source),
            'structures': structures, 'models': models, 'N': None, 'K': None,
            'runtime_python': RUNTIME_PYTHON, 'inference_settings': 'existing patched DTR runtime, fp32, seed42, target_symmetrize=true',
            'states_per_model': 292, 'paths_per_structure': 1, 'full_path_replicates': 1}
    save_json(plan_path, plan)
    return plan


def make_job(material, plan, model):
    run = model['run_id']
    directory = material_root(material) / 'reprediction/jobs' / run
    directory.mkdir(parents=True, exist_ok=True)
    commands = []
    for structure in plan['structures']:
        sid = structure['structure_id']
        inputs = directory / sid / 'inputs'
        inputs.mkdir(parents=True, exist_ok=True)
        link = inputs / 'graph'
        if not link.exists():
            link.symlink_to(Path(structure['graph_path']).parent, target_is_directory=True)
        config = directory / sid / 'config.toml'
        text = config_text(material, run, 'full_rotation', directory / sid / 'outputs',
                           Path(model['runtime_model_path']), inputs_dir=inputs, dataset=structure['dataset_name'])
        if config.exists() and config.read_text() != text:
            raise ValueError(f'Existing configuration differs: {config}')
        config.write_text(text)
        commands.append(shlex.join([RUNTIME_PYTHON, str(INFER_WRAPPER), 'infer', str(config)]))
    commands.append(shlex.join([PYTHON, str(SCRIPT), 'analyze', '--material', material, '--model', run]))
    script = directory / 'submit.sh'
    cache = directory / 'jax-cache'
    script.write_text(f'''#!/bin/bash
#SBATCH --job-name=spec-s1-{material}-{model['label']}
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a10g1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --chdir={directory}
#SBATCH --output=/share/lws/slurm/%x-%j.out
#SBATCH --error=/share/lws/slurm/%x-%j.err
set -euo pipefail
unset JAX_PLATFORMS JAX_PLATFORM_NAME
export TMPDIR={ROOT}/tmp
export TMP="$TMPDIR" TEMP="$TMPDIR"
export XDG_CACHE_HOME="$TMPDIR/cache" MPLCONFIGDIR="$TMPDIR/matplotlib"
export JAX_ENABLE_COMPILATION_CACHE=true
export JAX_COMPILATION_CACHE_DIR={cache}
export JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none
export XLA_FLAGS='--xla_gpu_enable_command_buffer= --xla_gpu_enable_cublaslt=false'
export PYTHONPATH="{GUARD}:${ROOT}/code${{PYTHONPATH:+:$PYTHONPATH}}"
export PYTHONPYCACHEPREFIX="$TMPDIR/pycache"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$JAX_COMPILATION_CACHE_DIR" "$PYTHONPYCACHEPREFIX"
if command -v module >/dev/null 2>&1; then module load cuda/12.9; fi
''' + '\n'.join(commands) + '\n')
    return script


def submit(material):
    plan = prepare(material)
    receipt_path = material_root(material) / 'reprediction/submission.json'
    receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else {'material': material, 'jobs': {}}
    for model in plan['models']:
        run = model['run_id']
        if run in receipt['jobs']:
            continue  # Never duplicate submitted predictions.
        script = make_job(material, plan, model)
        subprocess.run(['bash', '-n', str(script)], check=True)
        # Parse one representative config; every graph and epoch is validated above.
        config = next(script.parent.glob('*/config.toml'))
        check = subprocess.run([DEEPh, 'infer', '--dry-run', str(config)], text=True, capture_output=True)
        (script.parent / 'preflight.log').write_text(check.stdout + check.stderr)
        if check.returncode:
            raise RuntimeError(f'Infer preflight failed: {script.parent}/preflight.log')
        subprocess.run(['sbatch', '--test-only', str(script)], check=True, capture_output=True)
        job = subprocess.run(['sbatch', '--parsable', str(script)], check=True, text=True, capture_output=True).stdout.strip().split(';')[0]
        if not job.isdigit():
            raise ValueError(f'Unexpected job id: {job}')
        receipt['jobs'][run] = {'job_id': job, 'script': str(script), 'states': 292, 'status': 'submitted'}
        save_json(receipt_path, receipt)
        print(material, run, 'submitted', job, flush=True)
    final_script = material_root(material) / 'reprediction/report.sh'
    if 'report_job_id' not in receipt:
        ids = ':'.join(item['job_id'] for item in receipt['jobs'].values())
        final_script.write_text(f'''#!/bin/bash
#SBATCH --job-name=spec-s1-report-{material}
#SBATCH --partition=gpu
#SBATCH --nodelist=qdd10nb24a10g1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --chdir={ROOT}
#SBATCH --output=/share/lws/slurm/%x-%j.out
#SBATCH --error=/share/lws/slurm/%x-%j.err
set -euo pipefail
export TMPDIR={ROOT}/tmp
export MPLCONFIGDIR="$TMPDIR/matplotlib"
export PYTHONDONTWRITEBYTECODE=1
{PYTHON} {SCRIPT} report --material {material}
''')
        subprocess.run(['sbatch', '--test-only', str(final_script)], check=True, capture_output=True)
        job = subprocess.run(['sbatch', '--parsable', '--dependency=afterany:' + ids, str(final_script)], check=True, text=True, capture_output=True).stdout.strip().split(';')[0]
        receipt['report_job_id'] = job
        save_json(receipt_path, receipt)
        print(material, 'report dependency job', job, flush=True)


def plot_spectra(path, title, lines):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, P in lines:
        ax.semilogy(np.arange(1, 37), np.where(P[1:] > 0, P[1:], np.nan), marker='.', label=label)
    ax.set(xlabel='Absolute harmonic order |k|', ylabel='Power P(|k|)', title=title, xlim=(1, 36))
    ax.grid(True, which='both', alpha=.25)
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    for extension in ('.png', '.svg'):
        fig.savefig(path.with_suffix(extension), dpi=180)
    plt.close(fig)


def analyze(material, run):
    root = material_root(material)
    plan = json.loads((root / 'reprediction/manifest.json').read_text())
    model = next(m for m in plan['models'] if m['run_id'] == run)
    out = root / 'models' / run
    if (out / 'analysis.json').exists():
        return
    old_rows = []
    if model['historical_model_id']:
        old_csv = ROOT / 'results' / material / OLD_METHOD / 'models' / model['historical_model_id'] / 'noise_robustness.csv'
        with old_csv.open() as handle:
            old_rows = list(csv.DictReader(handle))
    power_rows, closures, spectra = [], [], {p: [] for p in PARTITIONS}
    files = []
    for structure in plan['structures']:
        sid = structure['structure_id']
        graph = Path(structure['graph_path'])
        geometry = graph_geometry(graph)
        masks = partition_masks(*geometry[:3], structure['target_index'], geometry[3])
        job_root = root / 'reprediction/jobs' / run / sid
        index = {}
        for path in (job_root / 'outputs').rglob('hamiltonian_pred.h5'):
            if path.parent.name in index:
                raise ValueError(f'Ambiguous prediction: {path.parent.name}')
            index[path.parent.name] = path
        responses = {p: [] for p in PARTITIONS}
        for record in structure['records']:
            path = index[record['state_id']]
            values, valid, _ = unpack(path, geometry[2], geometry[3])
            if not np.array_equal(valid, np.asarray(geometry[3], dtype=bool)):
                raise ValueError(f'Valid matrix element mask mismatch: {path}')
            files.append(str(path))
            for partition in PARTITIONS:
                responses[partition].append(values[masks[partition]])
        for partition in PARTITIONS:
            result = power_spectrum(np.stack(responses[partition]), [r['angle_deg'] for r in structure['records']])
            if result['status'] != 'available':
                raise ValueError(f'Unavailable partition: {sid}/{partition}')
            P = result['power']
            spectra[partition].append(P)
            for k, power in enumerate(P):
                power_rows.append({'material': material, 'model_id': run, 'structure_id': sid, 'path_id': 'full_rotation',
                                   'partition': partition, 'abs_k': k, 'P': float(power), 'N': None})
            legacy = [r for r in old_rows if r['structure_id'] == sid and r['partition'] == partition]
            old_closure = next((float(r['noise_floor']) for r in legacy if r.get('diagnostic') == 'rotation_closure_error'), None)
            old_zero = next((float(r['noise_floor']) for r in legacy if not r.get('diagnostic')), None)
            new = result['closure_error']
            closures.append({'material': material, 'model_id': run, 'structure_id': sid, 'path_id': 'full_rotation',
                             'partition': partition, 'closure_error': new, 'old_rotation_closure_error': old_closure,
                             'old_zero_noise_floor': old_zero, 'difference_from_old': new - old_closure if old_closure is not None else None,
                             'ratio_to_old': new / old_closure if old_closure else None,
                             'comparison_status': 'same_checkpoint_new_runtime' if old_closure is not None else
                             ('new_G128_checkpoint' if not model['historical_checkpoint_comparable'] else 'no_old_near_target_partition')})
    write_csv(out / 'power_spectra.csv', power_rows)
    write_csv(out / 'closure_comparison.csv', closures)
    medians = {p: np.median(np.stack(v), axis=0) for p, v in spectra.items()}
    median_rows = [{'material': material, 'model_id': run, 'partition': p, 'abs_k': k, 'P': float(value),
                    'N': None, 'aggregation': 'pointwise_median_of_4_structures'}
                   for p, values in medians.items() for k, value in enumerate(values)]
    write_csv(out / 'median_power_spectra.csv', median_rows)
    plot_spectra(out / 'power_spectra', f'{material} {model["label"]} short — median of 4 structures', medians.items())
    save_json(out / 'analysis.json', {'status': 'done', 'model_id': run, 'prediction_files': files,
                                     'states': len(files), 'curves': len(closures), 'N': None, 'K': None,
                                     'pointwise_median_P': {p: v.tolist() for p, v in medians.items()},
                                     'checkpoint': model, 'closure_comparison': closures})
    print(material, run, 'analyzed', len(files), 'states', flush=True)


def report(material):
    root = material_root(material)
    plan = json.loads((root / 'reprediction/manifest.json').read_text())
    missing = [m['run_id'] for m in plan['models'] if not (root / 'models' / m['run_id'] / 'analysis.json').exists()]
    if missing:
        status = {'status': 'incomplete', 'reason': 'predictions_or_analysis_missing_after_jobs_ended',
                  'models_done': 6 - len(missing), 'models_missing': missing, 'N': None, 'K': None}
        save_json(root / 'reprediction/status.json', status)
        save_json(root / 'status.json', status)
        write_experiment_report()
        raise RuntimeError(f'S1 incomplete; inspect prediction logs for {missing}')
    lines, all_power, all_closures = [], [], []
    for model in plan['models']:
        out = root / 'models' / model['run_id']
        result = json.loads((out / 'analysis.json').read_text())
        if result['status'] != 'done' or result['states'] != 292:
            raise ValueError('Incomplete model analysis')
        lines.append((model['label'], np.asarray(result['pointwise_median_P']['near-target'])))
        all_closures.extend(result['closure_comparison'])
        with (out / 'power_spectra.csv').open() as handle:
            all_power.extend(csv.DictReader(handle))
    plot_spectra(root / 'near_target_models', f'{material} short — near-target, median of 4 structures', lines)
    write_csv(root / 'power_spectra.csv', all_power)
    write_csv(root / 'closure_comparison.csv', all_closures)
    status = {'status': 'done', 'models': 6, 'states': 1752, 'curves': 96,
                                              'N': None, 'K': None, 'prediction_kind': 'new_inference',
              'model_figures': 6, 'near_target_overlay_figures': 1}
    save_json(root / 'reprediction/status.json', status)
    save_json(root / 'status.json', status)
    write_experiment_report()
    print(material, 'S1 analysis done', flush=True)


def write_experiment_report():
    """Refresh the shared report safely when either material finishes."""
    directory = ROOT / 'experiments/spectral-smoothness'
    with (directory / '.s1-report.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        lines = ['# S1：重新预测 full_rotation', '',
                 '更新：' + datetime.now(ZoneInfo('Asia/Shanghai')).isoformat() + '（Asia/Shanghai）。', '',
                 '原始预测缺失后，用户授权重新预测。本次使用相同四个结构、目标原子和历史',
                 '第一条大圆；每模型 4 × 73 = 292 个状态，最后一个 360° 点仅用于闭合诊断。',
                 '单次推理，N 留空；不计算 E、ρ、γ，不选择 K，不冻结平台参数。', '',
                 '使用当前正式 short 44,000-budget 模型：G96/G128/G160、B12/B16/B20。',
                 '两材料 G128 使用 retrain-20261002-basis-gaussian-default128，不能视为旧 G128 的原样重测。',
                 '其他十个模型沿用原 capacity-scan checkpoint；闭合误差对照标注 same_checkpoint_new_runtime。',
                 '推理使用现有 deeph-xlafix、fp32、seed=42、symmetrize=true 和模型独立 JAX cache。', '',
                 '各模型图的四条线为四结构功率谱逐阶中位数；逐结构谱和闭合误差均保存在 CSV。',
                 '图中排除 DC，保留 Nyquist 36 阶；后者只有一个 bin，不能把它的降低视为额外衰减。', '',
                 '| 材料 | 状态 | 模型 | 状态数 | 分区曲线数 | 图数（不重复计格式） |',
                 '| --- | --- | ---: | ---: | ---: | ---: |']
        completed = []
        for mat in ('CrI3', 'NiBr2'):
            root = material_root(mat)
            path = root / 'reprediction/status.json'
            status = json.loads(path.read_text()) if path.exists() else {'status': 'running'}
            if status['status'] == 'done':
                lines.append(f'| {mat} | done | 6 | 1752 | 96 | 7 |')
                completed.append(mat)
            elif status['status'] == 'incomplete':
                lines.append(f'| {mat} | 不完整；需查看预测日志 | {status["models_done"]}/6 | — | — | — |')
            else:
                lines.append(f'| {mat} | 预测/分析进行中 | 6 | 1752（计划） | 96（计划） | 7（计划） |')
        lines += ['', '## 曲线形状的数值记录', '',
                  '以下比值仅描述不同阶数间功率下降的幅度，不用它们定义 K 或噪声。',
                  'P1/P4 大表示前四阶有明显下降；P8/P16 与 P16/P35 接近一表示后段较平。',
                  '是否出现平台及其起始阶数仍需结合图观察，平台来源不在 S1 判断。', '',
                  '| 材料 | 模型 | 分区 | P1/P4 | P4/P8 | P8/P16 | P16/P35 |',
                  '| --- | --- | --- | ---: | ---: | ---: | ---: |']
        closure_lines = ['', '## 闭合误差记录', '',
                         '下表范围跨四结构；逐曲线数值和旧 CSV 对照在 closure_comparison.csv。',
                         'near-target 在旧 benchmark 中未定义，因此无旧对照；G128 因 checkpoint 改变不计算旧差值。', '',
                         '| 材料 | 模型 | 新 full 闭合误差范围 | 旧 full 闭合误差范围 |',
                         '| --- | --- | --- | --- |']
        for mat in completed:
            root = material_root(mat)
            plan = json.loads((root / 'reprediction/manifest.json').read_text())
            for model in plan['models']:
                result = json.loads((root / 'models' / model['run_id'] / 'analysis.json').read_text())
                for partition in PARTITIONS:
                    P = result['pointwise_median_P'][partition]
                    ratios = [f'{P[a]/P[b]:.3g}' if P[b] > 0 else '未定义' for a,b in ((1,4),(4,8),(8,16),(16,35))]
                    lines.append('| ' + ' | '.join([mat, model['label'], partition, *ratios]) + ' |')
                full = [r for r in result['closure_comparison'] if r['partition'] == 'full']
                new = [r['closure_error'] for r in full]
                old = [r['old_rotation_closure_error'] for r in full if r['old_rotation_closure_error'] is not None]
                old_text = f'{min(old):.3e}–{max(old):.3e}' if old else '无同 checkpoint 对照'
                closure_lines.append(f'| {mat} | {model["label"]} | {min(new):.3e}–{max(new):.3e} | {old_text} |')
        lines += closure_lines
        lines += ['', '## 产出与边界', '',
                  '- `results/<material>/spec-rough-v1-s1-reanalysis/models/<run_id>/`：逐结构谱、逐阶中位数谱、闭合对照、四分区图（PNG/SVG）。',
                  '- 同材料结果根目录：全部逐结构谱与闭合 CSV，六模型 near-target 叠图（PNG/SVG）。',
                  '- `reprediction/`：输入图、模型/路径/epoch/hash 记录、提交脚本、原始预测和提交回执，全部保留。',
                  '- 原始缺失检查保存在 `s1-availability-20261008.md`；每材料初始状态保存在 `availability-check-status.json`。', '',
                  '旧 benchmark 文件、se-taylor-v1、HANDOFF、模型及科研持久数据未修改。',
                  '本次数据是新推理，不能称为旧预测重新分析；不做排名或物理结论，不启动 S2。', '']
        path = directory / 's1.md'
        temporary = path.with_suffix('.md.writing')
        temporary.write_text('\n'.join(lines))
        temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'submit', 'analyze', 'report'))
    parser.add_argument('--material', choices=('CrI3', 'NiBr2'), required=True)
    parser.add_argument('--model', choices=MODELS)
    args = parser.parse_args()
    if args.command == 'prepare':
        print(json.dumps(prepare(args.material), ensure_ascii=False, indent=2))
    elif args.command == 'submit':
        submit(args.material)
    elif args.command == 'analyze':
        if not args.model:
            parser.error('analyze requires --model')
        analyze(args.material, args.model)
    else:
        report(args.material)


if __name__ == '__main__':
    main()
