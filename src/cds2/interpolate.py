"""Interpolation — convenience re-export of scipy.interpolate / numpy.interp."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import interpolate as spi

from ._validation import finite_array

__all__ = [
    "linear_interp",
    "cubic_spline",
    "pchip_interpolator",
    "lagrange_poly",
    "grid_interp",
    "regular_grid_interp",
    "rbf_interp",
]


def linear_interp(x_new: object, x_known: Sequence[float], y_known: Sequence[float]) -> np.ndarray:
    """Piecewise-linear interpolation at ``x_new`` through known points."""
    known_x = finite_array(x_known, "x_known").ravel()
    known_y = finite_array(y_known, "y_known").ravel()
    if known_x.size == 0 or known_y.shape != known_x.shape:
        raise ValueError("x_known and y_known must have the same non-zero length")
    if np.any(np.diff(known_x) < 0):
        raise ValueError("x_known must be sorted in ascending order")
    return np.asarray(np.interp(finite_array(x_new, "x_new"), known_x, known_y))


def cubic_spline(x: Sequence[float], y: Sequence[float]) -> spi.CubicSpline:
    """Natural cubic spline interpolant callable on any point in range."""
    return spi.CubicSpline(
        np.asarray(x, dtype=float), np.asarray(y, dtype=float), bc_type="natural"
    )


def pchip_interpolator(x: Sequence[float], y: Sequence[float]) -> spi.PchipInterpolator:
    """Monotone shape-preserving PCHIP interpolant."""
    return spi.PchipInterpolator(np.asarray(x, dtype=float), np.asarray(y, dtype=float))


def lagrange_poly(x: Sequence[float], y: Sequence[float]) -> spi.BarycentricInterpolator:
    """Lagrange polynomial passing exactly through all given points.

    Uses :class:`scipy.interpolate.BarycentricInterpolator` — the
    recommended replacement for the deprecated :func:`scipy.interpolate.lagrange`
    (removed in SciPy 1.20). The returned interpolator is callable and
    evaluates the unique interpolating polynomial at any point.
    """
    return spi.BarycentricInterpolator(np.asarray(x, dtype=float), np.asarray(y, dtype=float))


def grid_interp(
    points: Sequence[Sequence[float]],
    values: Sequence[float],
    query_points: Sequence[Sequence[float]],
    method: str = "linear",
) -> np.ndarray:
    """Interpolate values defined at scattered N-D points onto new locations."""
    result = spi.griddata(
        np.asarray(points, dtype=float),
        np.asarray(values, dtype=float),
        np.asarray(query_points, dtype=float),
        method=method,
    )
    return np.asarray(result)


def regular_grid_interp(
    grid_axes: Sequence[Sequence[float]],
    values: object,
    query_points: object,
) -> np.ndarray:
    """Interpolate on a regular (rectilinear) grid built from axis vectors."""
    axes = [np.asarray(axis, dtype=float) for axis in grid_axes]
    interpolator = spi.RegularGridInterpolator(axes, np.asarray(values, dtype=float))
    query = np.asarray(query_points, dtype=float)
    if query.ndim == 0:
        query = query.reshape(1, 1)
    elif len(axes) == 1:
        query = query.reshape(-1, 1)
    else:
        query = np.atleast_2d(query)
    return np.asarray(interpolator(query), dtype=float)


def rbf_interp(
    points: Sequence[Sequence[float]],
    values: Sequence[float],
    query_points: Sequence[Sequence[float]],
    kernel: str = "thin_plate_spline",
    smoothing: float = 0.0,
    neighbors: int | None = None,
) -> np.ndarray:
    """Radial-basis-function interpolation for scattered N-D data.

    ``neighbors`` (kNN subset per query) keeps large problems tractable at a
    small accuracy cost; ``smoothing > 0`` fits an approximating surface
    instead of passing through the data.
    """
    interpolator = spi.RBFInterpolator(
        np.asarray(points, dtype=float),
        np.asarray(values, dtype=float),
        kernel=kernel,
        smoothing=smoothing,
        neighbors=neighbors,
    )
    return np.asarray(interpolator(np.asarray(query_points, dtype=float)))
