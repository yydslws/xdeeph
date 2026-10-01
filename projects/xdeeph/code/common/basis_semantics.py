"""Shared basis-number semantics for configuration and duplicate checks."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))


from collections.abc import Mapping


DEFAULT_GAUSSIAN_BASIS_NUM = 128


def raw_basis_num(value: object = 0) -> int:
    """Return the configured basis number without expanding the Gaussian sentinel."""
    return int(value)


def effective_basis_num(basis_type: str, value: object = 0) -> int:
    """Return the basis size used for comparisons and duplicate detection."""
    number = int(value)
    if basis_type == "gaussian" and number == 0:
        return DEFAULT_GAUSSIAN_BASIS_NUM
    return number


def basis_identity(advanced: Mapping[str, object]) -> tuple[str, int]:
    basis_type = str(advanced.get("basis_type", "gaussian"))
    return basis_type, effective_basis_num(basis_type, advanced.get("basis_num", 0))
