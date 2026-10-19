"""Opt-in pre-inference magnitude clipping for NiBr2/Ni and CrI3/Cr.

Input graph columns are [magnetic_flag, magnitude_muB, theta_deg, phi_deg],
confirmed by evaluation.smoothness.inputs.to_cartesian and the original graphs.
No existing inference entry point imports this module implicitly. Atom indices
in records are zero based. Call load_training_range with EACH model's split,
then pass its result as training_range to both diagnostic and clipping calls.
"""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TRAINING_RANGES = ROOT / 'experiments/moment-range-audit-20261018-v1/training-ranges.csv'
MAGNETIC = {'NiBr2': (28, 'Ni'), 'CrI3': (24, 'Cr')}
GRAPHS = {
    'NiBr2': ROOT / 'datasets/NiBr2-graph/NiBr2-mag.train-HSwithM.memory.npz',
    'CrI3': Path('/data/home/deeph/work/xDeepH/CrI3/graph/CrI3-mag.train-HwithM.memory.npz'),
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


@dataclass(frozen=True)
class TrainingRange:
    material: str
    lower: float
    upper: float
    provenance: dict


def load_training_range(material, split=None, *, graph=None, ranges_csv=TRAINING_RANGES):
    """Verify split bytes; a different split is recomputed from its train IDs.

    Omitting split explicitly selects the reference split named by the CSV.
    Recalculation reads x/magmom only, never Hamiltonians or model internals.
    """
    znum, _ = MAGNETIC[material]
    ranges_csv = Path(ranges_csv)
    with ranges_csv.open(newline='') as f:
        rows = [r for r in csv.DictReader(f)
                if r['material'] == material and int(r['atomic_number']) == znum]
    if len(rows) != 1:
        raise ValueError(f'Expected one magnetic-element range for {material}')
    row = rows[0]
    reference = Path(row['split'])
    split = Path(split) if split is not None else reference
    reference_sha, actual_sha = sha256(reference), sha256(split)
    provenance = dict(ranges_csv=str(ranges_csv), ranges_csv_sha256=sha256(ranges_csv),
                      reference_split=str(reference), reference_split_sha256=reference_sha,
                      model_split=str(split), model_split_sha256=actual_sha,
                      split_matches=actual_sha == reference_sha)
    if actual_sha == reference_sha:
        lower, upper = float(row['training_min_muB']), float(row['training_max_muB'])
        provenance['range_source'] = 'training-ranges.csv'
    else:
        graph = Path(graph) if graph is not None else GRAPHS[material]
        training = list(map(str, json.loads(split.read_text())['train']))
        if not training or len(training) != len(set(training)):
            raise ValueError('Training split must be nonempty with unique IDs')
        values = []
        with zipfile.ZipFile(graph) as archive:
            def read(key):
                return np.load(io.BytesIO(archive.read(key + '.npy')), allow_pickle=False)
            lookup = {str(s): i for i, s in enumerate(read('__info__:all_structure_id'))}
            for sid in training:
                index = lookup[sid]  # fail closed on absent training structures
                mag, numbers = read(f'{index}:magmom'), read(f'{index}:x')
                _validate(mag, numbers)
                values.extend(mag[numbers == znum, 1].tolist())
        if not values:
            raise ValueError('No magnetic atoms in training split')
        lower, upper = float(min(values)), float(max(values))
        provenance.update(range_source='recomputed_from_model_training_graph',
                          graph=str(graph), graph_sha256=sha256(graph),
                          training_structures=len(training), training_atoms=len(values))
    if not np.isfinite([lower, upper]).all() or lower < 0 or lower > upper:
        raise ValueError('Invalid training magnitude range')
    return TrainingRange(material, lower, upper, provenance)


def _validate(magmom, atomic_numbers):
    mag, numbers = np.asarray(magmom), np.asarray(atomic_numbers)
    if mag.ndim != 2 or mag.shape[1] != 4 or numbers.shape != (len(mag),):
        raise ValueError('Expected magmom (N,4) and atomic_numbers (N,)')
    if not np.issubdtype(mag.dtype, np.floating) or not np.isfinite(mag).all():
        raise ValueError('magmom must have finite floating-point columns')
    return mag, numbers


def check_moments_in_range(magmom, atomic_numbers, material, *, training_range=None):
    """Report only Ni/Cr atoms outside training range; never modify input."""
    mag, numbers = _validate(magmom, atomic_numbers)
    bounds = training_range if training_range is not None else load_training_range(material)
    if bounds.material != material:
        raise ValueError('Training range material mismatch')
    znum, element = MAGNETIC[material]
    mask = (numbers == znum) & ((mag[:, 1] < bounds.lower) | (mag[:, 1] > bounds.upper))
    return [dict(atom_index=int(i), element=element, atomic_number=znum,
                 original=float(mag[i, 1]),
                 new=float(np.clip(mag[i, 1], bounds.lower, bounds.upper)))
            for i in np.flatnonzero(mask)]


def clip_magnetic_moments(magmom, atomic_numbers, material, enabled=True, *, training_range=None):
    """Return a separate, same-dtype array and records of actual changes only.

    Only column 1 at Ni/Cr sites is assigned. Flag and direction bytes, ligand
    rows and all in-range values are retained exactly. Production fp64 inputs
    represent the CSV limits exactly (which originate from float32 graphs).
    """
    mag, numbers = _validate(magmom, atomic_numbers)
    result = mag.copy()
    if not enabled:
        return result, []
    records = check_moments_in_range(mag, numbers, material, training_range=training_range)
    for row in records:
        result[row['atom_index'], 1] = row['new']
        row['new'] = float(result[row['atom_index'], 1])
    return result, records


def prepare_moments(magmom, atomic_numbers, material, output_dir, *, split,
                    enabled=True, raw_reason=None, graph=None):
    """New-experiment entry: verify model split, clip, always persist JSON.

    A raw-input diagnostic must state its reason. Its outside atoms are saved
    separately, while clipped-moments.json is the actual changes list ([]).
    Use a distinct output_dir per model/structure/state to avoid overwriting.
    """
    if not enabled and not raw_reason:
        raise ValueError('Raw inference requires raw_reason')
    bounds = load_training_range(material, split, graph=graph)
    clipped, records = clip_magnetic_moments(magmom, atomic_numbers, material,
                                            enabled, training_range=bounds)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'clipped-moments.json').write_text(json.dumps(records, indent=2) + '\n')
    metadata = dict(training_range=asdict(bounds), enabled=enabled, raw_reason=raw_reason,
                    outside_atoms=check_moments_in_range(magmom, atomic_numbers, material,
                                                        training_range=bounds))
    (output_dir / 'moment-clip-provenance.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return clipped, records
