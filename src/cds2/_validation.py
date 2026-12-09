"""Shared strict numeric validation helpers for cds2 internals."""

from __future__ import annotations

import math
import numbers
from collections.abc import Iterable

import numpy as np
from numpy.typing import NDArray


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
    if raw.dtype.kind in "iu":
        return np.asarray(values, dtype=np.int64)
    if raw.dtype.kind == "f":
        result = np.asarray(values, dtype=np.float64)
        if not np.all(np.isfinite(result)):
            raise ValueError(f"{name} must contain only finite integers")
        if not np.all(result == np.trunc(result)):
            raise ValueError(f"{name} must contain only integers")
        return result.astype(np.int64)
    if raw.dtype.kind == "b":
        return raw.astype(np.int64)
    raise TypeError(f"{name} must be an integer array, got dtype {raw.dtype}")
