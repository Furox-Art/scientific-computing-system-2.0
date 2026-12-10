"""Shared strict numeric validation helpers for cds2 internals."""

from __future__ import annotations

import math
import numbers
from collections.abc import Iterable

import numpy as np
from numpy.typing import NDArray


def reject_link_components(target: object) -> None:
    """Refuse writes whose existing path components are links/junctions.

    A junction planted at a predictable default output directory would
    otherwise redirect writes outside the lexical workspace. Components
    are checked lexically below the cwd (or, outside the cwd, the final
    component and its parent).
    """
    import os
    from pathlib import Path

    absolute = Path(os.path.abspath(str(target)))
    cwd = Path.cwd().resolve()
    try:
        relative = absolute.relative_to(cwd)
    except ValueError:
        relative = None
    if relative is None:
        for candidate in (absolute.parent, absolute):
            if candidate.is_symlink() or _is_reparse_point(candidate):
                raise ValueError(f"output path traverses a symbolic link: {target}")
        return
    current = cwd
    for part in relative.parts:
        current = current / part
        if current.is_symlink() or _is_reparse_point(current):
            raise ValueError(f"output path traverses a symbolic link: {target}")


def _is_reparse_point(path: object) -> bool:
    import os
    from pathlib import Path

    try:
        st = os.stat(Path(str(path)), follow_symlinks=False)
    except OSError:
        return False
    return bool(getattr(st, "st_file_attributes", 0) & 0x400)


def finite_number(value: object, name: str) -> float:
    """Return ``value`` as a finite ``float`` or raise.

    Booleans and non-numeric types raise :class:`TypeError`; NaN, infinities
    and integers too large to represent as a float raise :class:`ValueError`.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        result = float(value)
    except OverflowError:
        raise ValueError(f"{name} must be finite") from None
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def finite_numbers(values: Iterable[object], name: str) -> list[float]:
    """Validate every element of ``values`` with :func:`finite_number`."""
    return [finite_number(value, name) for value in values]


def require_integer(value: object, name: str) -> int:
    """Return ``value`` as an ``int`` (NumPy integers accepted) or raise TypeError."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    return int(value)


def integer_at_least(value: object, name: str, minimum: int) -> int:
    """Return ``value`` as an ``int`` >= ``minimum`` or raise."""
    result = require_integer(value, name)
    if result < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return result


def finite_array(values: object, name: str) -> NDArray[np.float64]:
    """Coerce ``values`` to a finite float64 array, rejecting strings/bools/NaN."""
    raw = np.asarray(values)
    if raw.dtype.kind not in "iuf":
        raise TypeError(f"{name} must be a numeric array, got dtype {raw.dtype}")
    result = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values")
    return result


def integer_array(values: object, name: str) -> NDArray[np.int64]:
    """Coerce ``values`` to an int64 array, rejecting fractional/non-numeric entries."""
    raw = np.asarray(values)
    if raw.dtype.kind == "i":
        return np.asarray(values, dtype=np.int64)
    if raw.dtype.kind == "u":
        if raw.size and bool(np.any(raw > np.uint64(np.iinfo(np.int64).max))):
            raise ValueError(f"{name} integers out of int64 range")
        return raw.astype(np.int64)
    if raw.dtype.kind == "f":
        result = np.asarray(values, dtype=np.float64)
        if not np.all(np.isfinite(result)):
            raise ValueError(f"{name} must contain only finite integers")
        if not np.all(result == np.trunc(result)):
            raise ValueError(f"{name} must contain only integers")
        if result.size and (
            float(np.max(result)) >= float(2**63) or float(np.min(result)) < float(-(2**63))
        ):
            raise ValueError(f"{name} integers out of int64 range")
        return result.astype(np.int64)
    if raw.dtype.kind == "b":
        return raw.astype(np.int64)
    raise TypeError(f"{name} must be an integer array, got dtype {raw.dtype}")
