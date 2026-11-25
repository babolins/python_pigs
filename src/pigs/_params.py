"""Ownership of ``params`` by potentials and trial wavefunctions.

``params`` is ``None``, a float64 array, or a tuple of float64 arrays (a sum or product
holds the tuple of its terms' params, entries ``None`` included). The constructor
normalises once; assignment afterwards copies into the existing buffers, so every holder
of those buffers (a built ``Simulation``, an exported plugin, the terms a sum was built
from) sees it.
"""

from __future__ import annotations

from typing import Any

import numpy as np

_FORMS = "None, a float64 array (or anything np.asarray converts to one), or a tuple of those"


def _array(value: Any) -> np.ndarray:
    try:
        if value is None or isinstance(value, tuple) or np.asarray(value).dtype.kind not in "biuf":
            raise TypeError
        return np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        raise TypeError(f"params must be {_FORMS}; got {value!r}") from None


def normalise(value: Any) -> Any:
    """``None``, a float64 array, or a tuple of float64 arrays (no copy if already float64)."""
    if value is None:
        return None
    if isinstance(value, tuple):
        return tuple(_array(v) for v in value)
    return _array(value)


def _pairs(current: Any, value: Any, out: list[tuple[np.ndarray, np.ndarray]]) -> None:
    if current is None:
        ok = value is None
    elif isinstance(current, tuple):
        ok = isinstance(value, tuple) and len(value) == len(current)
        if ok:
            for c, v in zip(current, value, strict=True):
                _pairs(c, v, out)
    else:
        ok = value is not None and not isinstance(value, tuple)
        if ok:
            src = _array(value)
            ok = src.shape == current.shape
            out.append((current, src))
    if not ok:
        raise ValueError(
            "params must keep its structure (None, array shapes, tuple layout); "
            "build a new Potential/TrialWavefunction to change the shape of params"
        )


def assign(current: Any, value: Any) -> None:
    """Copy ``value`` into the buffers of ``current``; ``ValueError`` if the structure
    differs, ``TypeError`` for a non-numeric value. Nothing is written on failure."""
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    _pairs(current, value, pairs)
    for dst, src in pairs:
        np.copyto(dst, src)


def get_params(self: Any) -> Any:
    return self._params


def set_params(self: Any, value: Any) -> None:
    # normalise the first time, copy in place after
    if "_params" in self.__dict__:
        assign(self._params, value)
    else:
        self._params = normalise(value)
