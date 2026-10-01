"""Restore paired Orbax payloads on CPU without inference or checkpoint writes."""

import json
import sys
from pathlib import Path

import jax
import numpy as np
import orbax.checkpoint as ocp


def verify(model, epoch):
    restored = {}
    sharding = jax.sharding.SingleDeviceSharding(jax.devices('cpu')[0])
    for kind in ('params', 'states'):
        directory = Path(model) / kind / 'best.pytree' / f'epoch_{epoch}' / 'default'
        with ocp.PyTreeCheckpointer() as checkpointer:
            metadata = checkpointer.metadata(directory)
            metadata = metadata.item_metadata if hasattr(metadata, 'item_metadata') else metadata
            metadata = metadata.tree if hasattr(metadata, 'tree') else metadata
            args = jax.tree_util.tree_map(
                lambda value: ocp.ArrayRestoreArgs(sharding=sharding)
                if isinstance(value, ocp.metadata.ArrayMetadata) else ocp.RestoreArgs(),
                metadata)
            tree = checkpointer.restore(directory, restore_args=args)
            leaves = jax.tree_util.tree_leaves(tree)
            arrays = [np.asarray(value) for value in leaves if hasattr(value, 'shape')]
            if not arrays or not all(np.all(np.isfinite(array)) for array in arrays):
                raise RuntimeError(f'Empty/nonfinite restored checkpoint: {directory}')
            restored[kind] = {'leaves': len(leaves), 'array_bytes': sum(a.nbytes for a in arrays),
                              'finite': True, 'device': 'cpu'}
            del tree, arrays, leaves
    print(json.dumps(restored), flush=True)


if __name__ == '__main__':
    verify(sys.argv[1], int(sys.argv[2]))
