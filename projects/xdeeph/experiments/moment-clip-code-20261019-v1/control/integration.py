"""Opt-in CPU/fp64/bs1 integration, new outputs only; no training or DFT."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu', JAX_ENABLE_X64='1',
                  PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1',
                  OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
import sys
from pathlib import Path
ROOT = Path('/share/lws/projects/xdeeph')
E = ROOT/'experiments/moment-clip-code-20261019-v1'
sys.path[:0] = [str(ROOT/'code'), str(ROOT/'experiments/frozen-vs-full-response-20261018-v1/control')]
from common.moment_clip import prepare_moments
import response_core as core
import json
import shutil
import tomllib
import zipfile
import numpy as np
from threadpoolctl import threadpool_limits


def main():
    assert os.environ.get('SLURM_JOB_ID'), 'Use an allocated CPU Slurm job'
    p = core.p
    p.E = E
    p.slim.BASE = E
    p.slim.POLICY.update(mode='stats-only', models=[], structures=[])
    m = core.MS[0]
    assert m['id'] == 'NiBr2-G96-long' and m['seed'] == 42
    output = E/'integration'
    output.mkdir(exist_ok=True)
    prot = p.Protection(output/'protection')
    reference = ROOT/'experiments/frozen-vs-full-response-20261018-v1/supplementary/magnitude264-scan/NiBr2-G96-long/statistics.json'
    prot.add(reference, core.GRAPHS['NiBr2'], m['split'], Path(__file__),
             ROOT/'code/common/moment_clip.py')
    prot.add(*[f for f in Path(m['source_model']).rglob('*') if f.is_file()])
    scan = json.loads(reference.read_text())
    expected = next(r for r in scan['rows'] if r['grid_index'] == 10)
    originals, records = {}, []
    with zipfile.ZipFile(core.GRAPHS['NiBr2']) as z:
        lookup = {str(s): i for i,s in enumerate(core.rd(z,'__info__:all_structure_id'))}
        for sid in ['264', '107']:
            rec = p.record(z, lookup[sid])
            originals[sid] = rec
            for enabled in [False, True]:
                tag = f'{sid}__'+('clip' if enabled else 'raw')
                mag, changes = prepare_moments(np.asarray(rec['magmom'], np.float64), rec['x'],
                                               'NiBr2', output/tag, split=m['split'], enabled=enabled,
                                               raw_reason=None if enabled else 'Regression baseline: reproduce saved scan / verify in-range H identity')
                records.append((lookup[sid], tag, mag))
    task = p.LocalTask('moment-clip-regression', output/'run', peak_bytes=4*2**30, model_id=m['id'])
    monitor = p.Monitor(task.scratch)
    passed = False
    try:
        with task:
            graph = task.scratch/'graphs/moment-clip.infer-HSwithM.memory.npz'
            graph.parent.mkdir()
            core.graph_write(core.GRAPHS['NiBr2'], records, graph)
            # Read-only epoch symlinks: no checkpoint copies to delete on cleanup.
            source = Path(m['source_model'])
            model = task.scratch/'runtime-model'
            model.mkdir()
            for name in ['train.toml', 'variables.json']:
                shutil.copy2(source/name, model/name)
            for kind in ['params', 'states']:
                epoch = source/kind/f"{m['kind']}.pytree"/f"epoch_{m['epoch']}"
                if epoch.exists():
                    dest = model/kind/f"{m['kind']}.pytree"/epoch.name
                    dest.parent.mkdir(parents=True)
                    dest.symlink_to(epoch, target_is_directory=True)
            text = (model/'train.toml').read_text()
            if 'vr_focus_size' not in tomllib.loads(text).get('model',{}).get('advanced',{}):
                (model/'train.toml').write_text(text.replace('[model.advanced]\n','[model.advanced]\nvr_focus_size = 256\n',1))
            task.receipt['model'] = dict(source=str(source), epoch=m['epoch'], mode=m['kind'],
                                         runtime=str(model), assembly='read-only epoch links, task-owned configuration copies')
            base = ROOT/'results/NiBr2/energy-population-20261009-v1/models/capacity-scan-gaussian-n96/config.toml'
            prot.add(base)
            cfg = tomllib.loads(base.read_text())
            cfg['model'].update(model_dir=str(model), load_model_epoch=m['epoch'], diffusion_iterations=2)
            cfg['data']['dataloader']['batch_size'] = 1
            predictions = task.infer(cfg, graph)
            assert set(predictions) == {r[1] for r in records}
            with zipfile.ZipFile(graph) as z:
                for i,(idx,state,mag) in enumerate(records):
                    assert core.rd(z,f'{i}:magmom').dtype == np.float64
                    assert core.rd(z,f'{i}:magmom').tobytes() == mag.tobytes()
                    original = originals[state.split('__')[0]]
                    for key in ['x','pos','lattice','edge_key','edge_index','edge_attr','overlap']:
                        assert np.array_equal(core.rd(z,f'{i}:{key}'), original[key])
            H = {}
            for state,path in predictions.items():
                with p.h5py.File(path) as f:
                    assert f['entries'].dtype == np.complex128
                sid = state.split('__')[0]
                rec = originals[sid]
                counts,S = p.sb_for(rec, 'NiBr2', prot)
                H[state] = p.pc.read_hdf5_blocks(path, rec['edge_key'], counts)
            rec = originals['264']
            counts,S = p.sb_for(rec, 'NiBr2', prot)
            with threadpool_limits(limits=int(os.environ.get('SLURM_CPUS_PER_TASK','1'))):
                band = core.Bands(rec, counts, S, 288, 8)
                e_raw = band.evaluate(H['264__raw'])[0]
                e_clip = band.evaluate(H['264__clip'])[0]
            delta = e_clip-e_raw
            expected_delta = expected['energy_minus_original_eV']
            relative = abs((delta-expected_delta)/expected_delta)
            assert relative <= 1e-8, (delta,expected_delta,relative)
            assert abs((e_clip-expected['band_energy_eV'])/expected['band_energy_eV']) <= 1e-8
            maxdiff = max(float(np.max(abs(a-b))) for a,b in zip(H['107__raw'], H['107__clip']))
            assert maxdiff == 0, maxdiff
            stats = dict(passed=True, model=m['id'], seed=42, cpu=True, float_type='fp64', batch_size=1,
                         reference=str(reference), reference_grid_index=10, raw_energy_eV=e_raw,
                         clipped_energy_eV=e_clip, delta_energy_eV=delta, expected_delta_energy_eV=expected_delta,
                         delta_relative_error=relative, in_range_107_H_max_abs_difference=maxdiff,
                         input_readback_exact=True, runtime=task.receipt['runtime'])
            p.save(output/'statistics.json', stats)
            p.save(task.dest/'statistics.json', stats)
            task.receipt['manifest'] = dict(records=[dict(state_id=state,source_id=state.split('__')[0]) for _,state,_ in records])
            task.hashes.update(prot.hashes)
            task.finish()
            prot.finish()
            passed = True
            print(json.dumps(stats, indent=2), flush=True)
    finally:
        monitor.close(output/'resources.json', passed)

if __name__ == '__main__':
    main()
