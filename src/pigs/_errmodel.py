"""Recompile user kernels with Numba's NumPy error model (internal)."""

from __future__ import annotations

import weakref
from collections.abc import Callable
from typing import Any, cast

import numba
from numba.core.dispatcher import Dispatcher

_CACHE: weakref.WeakKeyDictionary[Dispatcher, Dispatcher] = weakref.WeakKeyDictionary()


def _recursive(f: Any) -> bool:
    py = f.py_func
    name = py.__name__
    if name in py.__code__.co_names and py.__globals__.get(name) is f:
        return True
    return name in py.__code__.co_freevars


def numpy_error_model(func: Callable) -> Callable:
    """``f`` recompiled (from ``f.py_func``, same options) with ``error_model="numpy"``.

    With Numba's default ("python") error model every float division can raise
    ``ZeroDivisionError``; the raise path keeps array arguments alive across the call
    (atomic reference counts per pair) and LLVM then does not inline the call chain
    (measured: 5x on a pair term with a division). Under "numpy" a division by zero gives
    ``inf``/``nan``. ``f`` is returned unchanged if the user chose an error model, if it
    is parallel or self-recursive. One recompilation per function (cached).
    """
    f = cast(Dispatcher, func)  # callers pass dispatchers (checked at construction)
    opts = {k: v for k, v in f.targetoptions.items() if k != "nopython"}  # njit warns if given
    if "error_model" in opts or opts.get("parallel") or _recursive(f):
        return func
    g = _CACHE.get(f)
    if g is None:
        g = _CACHE[f] = numba.njit(error_model="numpy", **opts)(f.py_func)
    return g
