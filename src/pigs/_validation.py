"""Argument checks shared by the configuration classes. Internal."""

from __future__ import annotations

import operator

import numpy as np
from numpy.typing import ArrayLike


def as_int(value: object, name: str) -> int:
    """``value`` as an ``int``. Raises ``TypeError`` for non-integers, including ``bool``
    and integral floats such as ``2.0``; NumPy integers are accepted."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, not bool")
    try:
        return operator.index(value)  # type: ignore[arg-type]  # TypeError is the check
    except TypeError:
        raise TypeError(f"{name} must be an integer, not {type(value).__name__}") from None


def as_count(value: object, name: str, minimum: int) -> int:
    """:func:`as_int`, plus ``ValueError`` if the result is below ``minimum``."""
    result = as_int(value, name)
    if result < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {result}")
    return result


def per_particle_parameter(value: ArrayLike, name: str) -> float | np.ndarray:
    """Check a scalar-or-per-particle parameter (``lam``, ``B``): finite and ``>= 0``.

    Returns a ``float`` for a scalar, or a read-only 1-D float64 copy of an array. The
    length of an array is checked later against ``N`` by :func:`broadcast_per_particle`.
    """
    try:
        arr = np.array(value, dtype=np.float64)
    except (TypeError, ValueError):
        raise TypeError(f"{name} must be a number or an array of numbers") from None
    if arr.ndim > 1:
        raise ValueError(f"{name} must be a scalar or a 1-D array, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)) or np.any(arr < 0):
        raise ValueError(f"{name} must be finite and >= 0, got {arr}")
    if arr.ndim == 0:
        return float(arr)
    arr.flags.writeable = False
    return arr


def broadcast_per_particle(value: float | np.ndarray, n_particles: int, name: str) -> np.ndarray:
    """A new contiguous float64 array of length ``n_particles`` from a value returned by
    :func:`per_particle_parameter`."""
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 1 and arr.shape[0] != n_particles:
        raise ValueError(f"{name} has {arr.shape[0]} values but there are {n_particles} particles")
    return np.array(np.broadcast_to(arr, (n_particles,)), dtype=np.float64)
