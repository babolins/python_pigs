"""Numba-exported physics plugins (internal): ``@njit`` potentials and trial wavefunctions as
``numba.cfunc`` tables for the C++ engine (ABI: ``pigs/include/pigs/abi.h``).

Each plugin wraps the per-bead kernels the Numba engine already builds
(:func:`pigs.potentials.kernels.make_energy_kernels`,
:func:`pigs.trial.kernels.make_trial_kernels`) in C-callable functions. The parameters are
rebuilt inside the cfunc from a ``double**`` context, so their values are read at call time and
in-place changes need no recompilation; their shapes are frozen into the cfunc.
"""

from __future__ import annotations

import ctypes
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
from numba import cfunc, njit, types
from numba.np.numpy_support import carray

from pigs._cfunc_params import context, make_rebuild

PIGS_ABI_VERSION = 2  # pigs/include/pigs/version.h

if TYPE_CHECKING:
    from pigs.boundary import BoundaryKernels
    from pigs.potentials.base import CustomPotential, Potential
    from pigs.trial.base import CustomTrial, TrialWavefunction


class _EnergyTermStruct(ctypes.Structure):
    """``PigsEnergyTerm`` of ``pigs/abi.h``."""

    _fields_ = (
        ("abi_version", ctypes.c_int32),
        ("has_pair", ctypes.c_int32),
        ("pairwise", ctypes.c_int32),
        ("ctx", ctypes.c_void_p),
        ("particle_energy", ctypes.c_void_p),
        ("slice_energy", ctypes.c_void_p),
    )


class EnergyPlugin:
    """A Numba-exported energy term: ``address`` of its ``PigsEnergyTerm`` struct, the two
    ``cfuncs``, and whether the potential is ``pairwise`` / has a pair term (``has_pair``).
    Owns the cfuncs, the context table and the parameter arrays."""

    def __init__(
        self,
        struct: _EnergyTermStruct,
        cfuncs: dict[str, Any],
        table: Any,
        buffers: list[np.ndarray],
        kernels: Any,
        pairwise: bool,
        has_pair: bool,
    ) -> None:
        self._struct = struct
        self.cfuncs = cfuncs
        self._keepalive = (table, buffers, kernels)
        self.pairwise = pairwise
        self.has_pair = has_pair
        self.address: int = ctypes.addressof(struct)


def _energy_cfuncs(kernels: Any, rebuild: Callable) -> dict[str, Any]:
    """The two cfuncs wrapping ``kernels.particle_energy`` / ``kernels.slice_energy``."""
    particle_energy, slice_energy = kernels.particle_energy, kernels.slice_energy
    f64p, i64p = types.CPointer(types.float64), types.CPointer(types.int64)
    ctx_t, i64 = types.CPointer(f64p), types.int64
    particle_sig = types.float64(
        ctx_t, f64p, f64p, i64p, i64, i64, i64, i64, f64p, f64p, f64p, f64p
    )
    slice_sig = types.float64(ctx_t, f64p, f64p, i64p, i64, i64, i64, f64p, f64p)

    @cfunc(particle_sig, error_model="numpy")
    def particle_energy_cfunc(
        ctx: Any,
        x: Any,
        u: Any,
        species: Any,
        n: int,
        d: int,
        w: int,
        p: int,
        xp: Any,
        up: Any,
        pair_out: Any,
        work: Any,
    ) -> float:
        return particle_energy(
            carray(x, (n, d)),
            carray(u, (n, w)),
            p,
            carray(xp, (d,)),
            carray(up, (w,)),
            carray(species, (n,)),
            rebuild(ctx),
            carray(pair_out, (n,)),
            carray(work, (d,)),
        )

    @cfunc(slice_sig, error_model="numpy")
    def slice_energy_cfunc(
        ctx: Any, x: Any, u: Any, species: Any, n: int, d: int, w: int, e_out: Any, work: Any
    ) -> float:
        return slice_energy(
            carray(x, (n, d)),
            carray(u, (n, w)),
            carray(species, (n,)),
            rebuild(ctx),
            carray(e_out, (n,)),
            carray(work, (d,)),
        )

    return {"particle_energy": particle_energy_cfunc, "slice_energy": slice_energy_cfunc}


def energy_plugin(potential: Potential | CustomPotential, boundary: BoundaryKernels) -> Any:
    """The C++ energy plugin of ``potential``: an object with ``address`` (of its
    ``PigsEnergyTerm``), ``cfuncs`` (``"particle_energy"``, ``"slice_energy"``), ``pairwise``
    and ``has_pair``. It keeps the cfuncs, the context table and the parameter arrays alive;
    values of the parameters are read at call time."""
    from pigs.potentials.base import CustomPotential
    from pigs.potentials.kernels import make_energy_kernels

    kernels = make_energy_kernels(potential, boundary, "none")
    table, buffers = context(potential.params)
    cfuncs = _energy_cfuncs(kernels, make_rebuild(potential.params))
    pairwise = bool(getattr(potential, "pairwise", True))
    has_pair = True if isinstance(potential, CustomPotential) else bool(potential.has_pair)
    struct = _EnergyTermStruct(
        PIGS_ABI_VERSION,
        int(has_pair),
        int(pairwise),
        ctypes.addressof(table),
        cfuncs["particle_energy"].address,
        cfuncs["slice_energy"].address,
    )
    return EnergyPlugin(struct, cfuncs, table, buffers, kernels, pairwise, has_pair)


class _TrialStruct(ctypes.Structure):
    """``PigsTrialTerm`` of ``pigs/include/pigs/abi.h``."""

    _fields_ = (
        ("abi_version", ctypes.c_int32),
        ("ctx", ctypes.c_void_p),
        ("log_ratio", ctypes.c_void_p),
        ("kinetic_local", ctypes.c_void_p),
    )


class _TrialPlugin:
    """A trial wavefunction as a ``PigsTrialTerm``: ``address`` of the struct, the ``cfuncs``,
    and the references (context table, param arrays) the function pointers rely on."""

    def __init__(self, cfuncs: dict[str, Any], table: Any, buffers: list[Any]) -> None:
        self.cfuncs = cfuncs
        self._table = table
        self._buffers = buffers
        self._struct = _TrialStruct(
            PIGS_ABI_VERSION,
            ctypes.addressof(table),
            cfuncs["log_ratio"].address,
            cfuncs["kinetic_local"].address,
        )
        self.address: int = ctypes.addressof(self._struct)


def _trial_inline(kernel: Callable) -> Callable:
    """``kernel`` recompiled (from its Python function) with ``forceinline``, so that the
    cfunc contains the whole kernel and LLVM can inline the user's terms into it."""
    py_func = kernel.py_func  # type: ignore[attr-defined]  # kernels are dispatchers
    return njit(nogil=True, error_model="numpy", forceinline=True)(py_func)


def trial_plugin(trial: TrialWavefunction | CustomTrial, boundary: BoundaryKernels) -> Any:
    """The C++ trial plugin of ``trial``. Keeps its cfuncs and parameters alive."""
    from pigs.trial.kernels import make_trial_kernels  # avoids an import cycle

    kernels = make_trial_kernels(trial, boundary)
    inner_log_ratio = _trial_inline(kernels.log_ratio)
    inner_kinetic = _trial_inline(kernels.kinetic_local)
    table, buffers = context(trial.params)
    rebuild = make_rebuild(trial.params)

    f64, i64 = types.float64, types.int64
    ctx_t = types.CPointer(types.CPointer(f64))
    pf, pi = types.CPointer(f64), types.CPointer(i64)

    @cfunc(f64(ctx_t, pf, pf, pi, i64, i64, i64, i64, pf, pf, pf), error_model="numpy")
    def log_ratio(ctx, x_end, u_end, species, n, d, w, p, xp, up, work):  # type: ignore[no-untyped-def]  # cfunc body, compiled
        return inner_log_ratio(
            carray(x_end, (n, d)),
            carray(u_end, (n, w)),
            p,
            carray(xp, (d,)),
            carray(up, (w,)),
            carray(species, (n,)),
            rebuild(ctx),
            carray(work, (d,)),
        )

    @cfunc(f64(ctx_t, pf, pf, pi, i64, i64, i64, pf, pf), error_model="numpy")
    def kinetic_local(ctx, x_end, u_end, species, n, d, w, lam, B):  # type: ignore[no-untyped-def]  # cfunc body, compiled
        return inner_kinetic(
            carray(x_end, (n, d)),
            carray(u_end, (n, w)),
            carray(lam, (n,)),
            carray(B, (n,)),
            carray(species, (n,)),
            rebuild(ctx),
        )

    return _TrialPlugin({"log_ratio": log_ratio, "kinetic_local": kinetic_local}, table, buffers)
