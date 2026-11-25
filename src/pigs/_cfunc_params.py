"""Parameters of a Numba-exported plugin (internal): a ``double**`` context and its inverse.

A plugin's ``ctx`` is a C array of pointers to the parameter buffers. :func:`context` builds it
from a term's ``params`` (``None``, a float64 array, or a tuple of those); :func:`make_rebuild`
returns an ``@njit`` function that turns the context back into the same structure inside a
``numba.cfunc`` (``carray`` views with the shapes frozen in, values read at call time). So user
kernels see exactly the ``params`` they would get from the Numba engine, and in-place changes
need no recompilation.
"""

from __future__ import annotations

import ctypes
from collections.abc import Callable
from typing import Any

import numpy as np
from numba import njit
from numba.np.numpy_support import carray

_Double = ctypes.POINTER(ctypes.c_double)


def _buffers(params: Any) -> list[np.ndarray]:
    """The arrays of ``params`` in order (``None`` entries have no buffer)."""
    if params is None:
        return []
    if isinstance(params, tuple):
        return [b for item in params for b in _buffers(item)]
    if not (
        isinstance(params, np.ndarray) and params.dtype == np.float64 and params.flags.c_contiguous
    ):
        raise TypeError("plugin params must be None, C-contiguous float64 arrays or tuples of them")
    return [params]


def context(params: Any) -> tuple[Any, list[np.ndarray]]:
    """``(table, buffers)``: a ctypes ``double*`` array pointing at the buffers of ``params``
    (pass ``ctypes.addressof(table)`` as ``ctx``), and the buffers it points at, which the
    caller must keep alive with the table. An empty table still has one (null) slot."""
    buffers = _buffers(params)
    table = (_Double * max(len(buffers), 1))()
    for k, b in enumerate(buffers):
        table[k] = b.ctypes.data_as(_Double)
    return table, buffers


def make_rebuild(params: Any) -> Callable:
    """``@njit`` ``rebuild(ctx) -> params`` for a ``ctx`` of type ``double**`` built by
    :func:`context` from a value with the same structure and shapes as ``params``."""
    shapes: list[tuple[int, ...]] = []

    def expr(item: Any) -> str:
        if item is None:
            return "None"
        if isinstance(item, tuple):
            inner = ", ".join(expr(x) for x in item)
            return f"({inner},)" if len(item) == 1 else f"({inner})"
        shapes.append(tuple(item.shape))
        return f"carray(ctx[{len(shapes) - 1}], SHAPES[{len(shapes) - 1}])"

    _buffers(params)  # validates the structure
    body = expr(params)
    namespace: dict[str, Any] = {"carray": carray, "SHAPES": tuple(shapes)}
    exec(f"def rebuild(ctx):\n    return {body}\n", namespace)  # shapes are compile-time constants
    return njit(nogil=True, forceinline=True)(namespace["rebuild"])
