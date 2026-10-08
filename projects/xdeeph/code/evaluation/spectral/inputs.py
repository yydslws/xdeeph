"""Lossless endpoint construction for the two fixed-magnitude great circles.

Only NumPy and the standard library are required. Circle 1 uses the historical
full_rotation tangent convention; circle 2 uses its orthogonal tangent.
"""
from pathlib import Path
import zipfile

import numpy as np

from evaluation.directional_benchmark_inputs import (
    from_cartesian, npy_bytes, read_npy, rotate_in_plane, tangent_basis, to_cartesian,
)


def great_circle_moments(magmom, target_index, *, circle):
    """Return 73 moment arrays and geometry, copying both endpoints exactly."""
    original = np.asarray(magmom)
    if original.ndim != 2 or original.shape[1] != 4 or original.dtype.kind != 'f':
        raise ValueError('magmom must be a floating (atoms, 4) array')
    if not np.all(np.isfinite(original)):
        raise ValueError('Non-finite magmom')
    if isinstance(target_index, bool) or not isinstance(target_index, (int, np.integer)) or not 0 <= target_index < len(original):
        raise ValueError('Invalid target index')
    if isinstance(circle, bool) or circle not in (1, 2):
        raise ValueError('circle must be 1 or 2')
    if original[target_index, 0] != 1 or original[target_index, 1] <= 0:
        raise ValueError('Target must have an active nonzero moment')
    vectors = to_cartesian(original)
    base = vectors[target_index]
    radial, first, second = tangent_basis(base)
    tangent = first if circle == 1 else second
    moments = [original.copy()]
    for angle in range(5, 360, 5):
        changed = vectors.copy()
        changed[target_index] = rotate_in_plane(base, tangent, angle)
        converted = from_cartesian(original, changed)
        moment = original.copy()
        moment[target_index, 2:4] = converted[target_index, 2:4]
        # Keep magnitude, active flag and all other atoms bitwise unchanged.
        moments.append(moment)
    moments.append(original.copy())
    return moments, {'radial': radial.tolist(), 'tangent': tangent.tolist(),
                     'tangent_1': first.tolist(), 'tangent_2': second.tolist(),
                     'rotation_axis': np.cross(radial, tangent).tolist(),
                     'circle': int(circle), 'angles_deg': list(range(0, 361, 5))}


def write_great_circle(source_path, destination, source_index, target_index, *, circle, compression=zipfile.ZIP_STORED):
    """Copy every original graph field verbatim at 0°, including its identifier.

At 360° every physical field is copied from the original NPY payload; only
structure_id changes, so DeepH can save a separate closure prediction.
"""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f'Refusing to overwrite {destination}')
    with zipfile.ZipFile(source_path) as source:
        fields = {name.split(':', 1)[1][:-4]: source.read(name)
                  for name in source.namelist()
                  if name.startswith(f'{source_index}:') and name.endswith('.npy')}
        original = read_npy(source, f'{source_index}:magmom.npy')
        moments, geometry = great_circle_moments(original, target_index, circle=circle)
        original_id = str(read_npy(source, f'{source_index}:structure_id.npy').item())
        sid = original_id.split('__', 1)[0]
        records = [{'state_id': original_id if i == 0 else f'{sid}__circle{circle}-{i:03d}',
                    'angle_deg': i * 5} for i in range(73)]
        dynamic = {'__num_graphs__.npy', '__info__:node_num_list.npy',
                   '__info__:edge_num_list.npy', '__info__:structure_num.npy',
                   '__info__:all_structure_id.npy'}
        destination.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(destination, 'w', compression=compression) as out:
            for name in source.namelist():
                if not name.split(':', 1)[0].isdigit() and name not in dynamic:
                    out.writestr(name, source.read(name))
            for name, value in (
                ('__num_graphs__.npy', np.asarray(73, dtype=np.int64)),
                ('__info__:structure_num.npy', np.asarray(73, dtype=np.int64)),
                ('__info__:node_num_list.npy', np.full(73, len(read_npy(source, f'{source_index}:x.npy')), dtype=np.int64)),
                ('__info__:edge_num_list.npy', np.full(73, read_npy(source, f'{source_index}:edge_index.npy').shape[1], dtype=np.int64)),
                ('__info__:all_structure_id.npy', np.asarray([r['state_id'] for r in records])),
            ):
                out.writestr(name, npy_bytes(value))
            for i, record in enumerate(records):
                for field, payload in fields.items():
                    if field == 'structure_id' and i != 0:
                        payload = npy_bytes(np.asarray(record['state_id']))
                    elif field == 'magmom' and i not in (0, 72):
                        payload = npy_bytes(moments[i])
                    out.writestr(f'{i}:{field}.npy', payload)
        with zipfile.ZipFile(destination) as out:
            for field, payload in fields.items():
                if out.read(f'0:{field}.npy') != payload:
                    raise ValueError(f'Original endpoint changed: {field}')
                if field != 'structure_id' and out.read(f'72:{field}.npy') != payload:
                    raise ValueError(f'Closure physical field changed: {field}')
            for i in range(73):
                moment = read_npy(out, f'{i}:magmom.npy')
                if moment[:, :2].tobytes() != original[:, :2].tobytes():
                    raise ValueError('Moment magnitude/flag changed')
                keep = np.arange(len(moment)) != target_index
                if moment[keep].tobytes() != original[keep].tobytes():
                    raise ValueError('Non-target atom changed')
        return {**geometry, 'records': records, 'graph_fields': sorted(fields),
                'target_index': int(target_index), 'source_index': int(source_index),
                'original_id': original_id, 'zero_all_fields_byte_identical': True,
                'closure_physical_fields_byte_identical': True}
