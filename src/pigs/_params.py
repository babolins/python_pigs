"""Ownership of ``params`` by potentials and trial wavefunctions.

``params`` is ``None``, a float64 array, a :class:`CppParams` (the named parameters of a
C++ term), or a tuple of those (a sum or product holds the tuple of its terms' params,
entries ``None`` included). The constructor normalises once; assignment afterwards copies
into the existing buffers, so every holder of those buffers (a built ``Simulation``, an
exported plugin, the terms a sum was built from) sees it.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np

_FORMS = "None, a float64 array (or anything np.asarray converts to one), or a tuple of those"


class CppParams(Mapping):
    """The parameters of a C++ term: a mapping from field name to float64 array (0-d for a
    scalar field), in the order of the term's fields.

    ``params["eps"] = 2.0`` copies into the existing array (the shape must match), and the
    running simulation sees it: the C++ code reads the arrays on every call. Keys cannot be
    added or removed; the values given at construction are copied.
    """

    def __init__(self, values: Mapping[str, Any] | None = None) -> None:
        self._arrays = {
            str(k): np.array(_array(v), dtype=np.float64, order="C")
            for k, v in (values or {}).items()
        }

    def __getitem__(self, key: str) -> np.ndarray:
        return self._arrays[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._arrays)

    def __len__(self) -> int:
        return len(self._arrays)

    def __setitem__(self, key: str, value: Any) -> None:
        dst = self._arrays[key]
        src = _array(value)
        if src.shape != dst.shape:
            raise ValueError(f"params[{key!r}] has shape {dst.shape}, got a value of {src.shape}")
        np.copyto(dst, src)

    def __repr__(self) -> str:
        return f"CppParams({self._arrays!r})"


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
        return tuple(v if isinstance(v, CppParams) else _array(v) for v in value)
    return value if isinstance(value, CppParams) else _array(value)


def _pairs(current: Any, value: Any, out: list[tuple[np.ndarray, np.ndarray]]) -> None:
    if current is None:
        ok = value is None
    elif isinstance(current, CppParams):
        ok = isinstance(value, Mapping) and set(value) == set(current)
        if ok:
            for key, v in value.items():
                src = _array(v)
                ok = src.shape == current[key].shape
                if not ok:
                    break
                out.append((current[key], src))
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


def leaves(params: Any) -> list[Any]:
    """The arrays (or ``None``) of a params structure, flattened."""
    if isinstance(params, tuple):
        return [leaf for p in params for leaf in leaves(p)]
    if isinstance(params, CppParams):
        return list(params.values())
    return [params]


def get_params(self: Any) -> Any:
    return self._params


def set_params(self: Any, value: Any) -> None:
    # normalise the first time, copy in place after
    if "_params" in self.__dict__:
        assign(self._params, value)
    else:
        self._params = normalise(value)
