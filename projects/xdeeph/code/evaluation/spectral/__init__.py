"""Pure NumPy interfaces for the experimental spec-rough-v1 protocol."""

from .metrics import PROTOCOL_ID, curve_metrics, power_spectrum, replicate_spectra
from .partitions import PRIMARY_PARTITION, partition_masks
from .aggregation import aggregate_curves, paired_compare

__all__ = [
    "PROTOCOL_ID", "PRIMARY_PARTITION", "power_spectrum", "replicate_spectra",
    "curve_metrics", "partition_masks", "aggregate_curves", "paired_compare",
]
