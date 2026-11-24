"""Argument checks shared by the configuration classes. Internal."""

from __future__ import annotations

import math
import operator
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

if TYPE_CHECKING:
    from pigs.system import System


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


def finite_scalar(value: object, name: str) -> float:
    """``value`` as a finite ``float``; ``TypeError`` if not a number, ``ValueError`` if
    not finite."""
    try:
        x = float(value)  # type: ignore[arg-type]  # a TypeError is the check
    except (TypeError, ValueError):
        raise TypeError(f"{name} must be a real number, got {value!r}") from None
    if not math.isfinite(x):
        raise ValueError(f"{name} must be finite, got {x}")
    return x


def unit_vector(value: ArrayLike, name: str) -> np.ndarray:
    """``value`` as a normalised float64 3-vector; ``ValueError`` if not (3,), non-finite
    or zero."""
    try:
        v = np.array(value, dtype=np.float64)
    except (TypeError, ValueError):
        raise TypeError(f"{name} must be an array of 3 numbers") from None
    if v.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {v.shape}")
    if not np.all(np.isfinite(v)):
        raise ValueError(f"{name} must be finite, got {v}")
    norm = float(np.linalg.norm(v))
    if norm == 0.0:
        raise ValueError(f"{name} must not be the zero vector")
    return v / norm


def need_translation(system: System, who: str) -> None:
    """``ValueError`` unless ``system`` has a translational DOF (``who`` names the caller)."""
    if system.translation is None:
        raise ValueError(f"{who} needs a translational degree of freedom")


def need_rotation(system: System, who: str) -> None:
    """``ValueError`` unless ``system`` has a rotational DOF (``who`` names the caller)."""
    if system.rotation is None:
        raise ValueError(f"{who} needs a rotational degree of freedom")


def reject_periodic(system: System, who: str) -> None:
    """``ValueError`` if the translation has a periodic dimension: ``who`` is a function
    of the wrapped position, which is discontinuous at the box edge."""
    if system.translation is not None and np.any(
        system.translation.boundary.periodic_dims(system.ndim)
    ):
        raise ValueError(
            f"{who} cannot be used with a periodic dimension: "
            "a function of the wrapped position is discontinuous at the box edge"
        )
