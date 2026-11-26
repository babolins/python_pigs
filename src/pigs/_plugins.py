"""Physics plugins for the C++ engine (internal; ABI: ``pigs/include/pigs/abi.h``).

:func:`energy_plugin` and :func:`trial_plugin` turn a potential or trial wavefunction into the
list of plugins the engine sums (energy) or multiplies (trial), one group per kind of term:

* all ``@njit`` terms: one Numba plugin, ``numba.cfunc`` tables wrapping the per-bead kernels
  (:func:`pigs.potentials.kernels.make_energy_kernels`,
  :func:`pigs.trial.kernels.make_trial_kernels`). The parameters are rebuilt inside the cfunc
  from a ``double**`` context, so their values are read at call time and in-place changes need
  no recompilation; their shapes are frozen into the cfunc;
* all user C++ terms: one run-time compiled module (:mod:`pigs._cxx`), fused;
* each built-in term: its own plugin, precompiled into ``pigs._core``.
"""

from __future__ import annotations

import ctypes
import importlib
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
from numba import cfunc, njit, types
from numba.np.numpy_support import carray

from pigs._cfunc_params import context, make_rebuild
from pigs._cxx import ABI_VERSION, CppTerm, EnergyTermStruct, Module, TrialTermStruct, load_module

if TYPE_CHECKING:
    from pigs.boundary import BoundaryKernels
    from pigs.potentials.base import CustomPotential, Potential
    from pigs.system import System
    from pigs.trial.base import CustomTrial, TrialWavefunction


class EnergyPlugin:
    """A Numba-exported energy term: ``address`` of its ``PigsEnergyTerm`` struct, the two
    ``cfuncs``, and whether the potential is ``pairwise`` / has a pair term (``has_pair``).
    Owns the cfuncs, the context table and the parameter arrays."""

    def __init__(
        self,
        struct: EnergyTermStruct,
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


def numba_energy_plugin(
    potential: Potential | CustomPotential, boundary: BoundaryKernels
) -> EnergyPlugin:
    """The energy plugin of the ``@njit`` ``potential``: an object with ``address`` (of its
    ``PigsEnergyTerm``), ``cfuncs`` (``"particle_energy"``, ``"slice_energy"``), ``pairwise``
    and ``has_pair``. It keeps the cfuncs, the context table and the parameter arrays alive;
    values of the parameters are read at call time."""
    from pigs.potentials.base import CustomPotential
    from pigs.potentials.kernels import make_energy_kernels

    kernels = make_energy_kernels(potential, boundary)
    table, buffers = context(potential.params)
    cfuncs = _energy_cfuncs(kernels, make_rebuild(potential.params))
    pairwise = bool(getattr(potential, "pairwise", True))
    has_pair = True if isinstance(potential, CustomPotential) else bool(potential.has_pair)
    struct = EnergyTermStruct(
        ABI_VERSION,
        int(has_pair),
        int(pairwise),
        ctypes.addressof(table),
        cfuncs["particle_energy"].address,
        cfuncs["slice_energy"].address,
    )
    return EnergyPlugin(struct, cfuncs, table, buffers, kernels, pairwise, has_pair)


class _TrialPlugin:
    """A trial wavefunction as a ``PigsTrialTerm``: ``address`` of the struct, the ``cfuncs``,
    and the references (context table, param arrays) the function pointers rely on."""

    def __init__(self, cfuncs: dict[str, Any], table: Any, buffers: list[Any]) -> None:
        self.cfuncs = cfuncs
        self._table = table
        self._buffers = buffers
        self.family = "trial"
        self._struct = TrialTermStruct(
            ABI_VERSION,
            ctypes.addressof(table),
            cfuncs["log_ratio"].address,
            cfuncs["derivs"].address if "derivs" in cfuncs else None,
            cfuncs["kinetic_local"].address if "kinetic_local" in cfuncs else None,
        )
        self.address: int = ctypes.addressof(self._struct)


def _trial_inline(kernel: Callable) -> Callable:
    """``kernel`` recompiled (from its Python function) with ``forceinline``, so that the
    cfunc contains the whole kernel and LLVM can inline the user's terms into it."""
    py_func = kernel.py_func  # type: ignore[attr-defined]  # kernels are dispatchers
    return njit(nogil=True, error_model="numpy", forceinline=True)(py_func)


def numba_trial_plugin(
    trial: TrialWavefunction | CustomTrial, boundary: BoundaryKernels
) -> _TrialPlugin:
    """The trial plugin of the ``@njit`` ``trial``: ``derivs`` for a
    :class:`~pigs.trial.base.TrialWavefunction`, ``kinetic_local`` for a
    :class:`~pigs.trial.base.CustomTrial`. Keeps its cfuncs and parameters alive."""
    from pigs.trial.kernels import make_trial_kernels  # avoids an import cycle

    kernels = make_trial_kernels(trial, boundary)
    inner_log_ratio = _trial_inline(kernels.log_ratio)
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

    cfuncs: dict[str, Any] = {"log_ratio": log_ratio}
    if kernels.derivs is not None:
        inner_derivs = _trial_inline(kernels.derivs)

        @cfunc(types.void(ctx_t, pf, pf, pi, i64, i64, i64, pf, pf, pf, pf), error_model="numpy")
        def derivs(ctx, x_end, u_end, species, n, d, w, grad_x, grad_u, lap_x, lap_u):  # type: ignore[no-untyped-def]  # cfunc body, compiled
            inner_derivs(
                carray(x_end, (n, d)),
                carray(u_end, (n, w)),
                carray(species, (n,)),
                rebuild(ctx),
                carray(grad_x, (n, d)),
                carray(grad_u, (n, w)),
                carray(lap_x, (n,)),
                carray(lap_u, (n,)),
            )

        cfuncs["derivs"] = derivs
    if kernels.kinetic_local is not None:
        inner_kinetic = _trial_inline(kernels.kinetic_local)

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

        cfuncs["kinetic_local"] = kinetic_local
    return _TrialPlugin(cfuncs, table, buffers)


# ---------------------------------------------------------------------------- C++ terms

_Entry = tuple[CppTerm | None, float, Any]


def _entries(obj: Any) -> list[_Entry]:
    """``(cpp term or None, pair cutoff, params)`` for each term of a potential or trial
    (``None``: an ``@njit`` term). A custom potential has one entry."""
    if hasattr(obj, "terms"):
        return [(t.cpp, t.cutoff, p) for t, p in zip(obj.terms, obj._term_params(), strict=True)]
    return [(obj.cpp, float("inf"), obj.params)]


def _user_module(
    entries: list[_Entry], family: str, boundary: BoundaryKernels, ndim: int
) -> tuple[Module | None, list[tuple[int, _Entry]]]:
    """The compiled module of the user C++ terms among ``entries`` (``None`` if there are
    none) and those terms with their indices."""
    users = [(k, e) for k, e in enumerate(entries) if e[0] is not None and e[0].source]
    if not users:
        return None, users
    terms = [e[0] for _, e in users if e[0] is not None]
    periodic = bool(np.isfinite(boundary.box).any())
    return load_module(terms, family, ndim, periodic), users


def term_infos(obj: Any, family: str, system: System) -> list[dict[str, Any] | None]:
    """The ``PigsTermInfo`` (as a dict) of each term of a potential or trial for ``system``,
    ``None`` for ``@njit`` terms. Compiles the user C++ terms (the module is cached) and checks
    their ``params`` keys against the struct's fields (``ValueError``)."""
    from pigs._assembly import boundary_of

    boundary = boundary_of(system).build_kernels(max(system.ndim, 1))
    entries = _entries(obj)
    out: list[dict[str, Any] | None] = [None] * len(entries)
    core = importlib.import_module("pigs._core")
    for k, (term, _, _) in enumerate(entries):
        if term is not None and term.source is None:
            out[k] = core.builtin_terms()[term.name]
    module, users = _user_module(entries, family, boundary, system.ndim)
    if module is not None:
        for (k, entry), info in zip(users, module.terms, strict=True):
            module.check_params(info, entry[2])
            out[k] = info
    return out


def _cpp_plugins(obj: Any, family: str, boundary: BoundaryKernels, ndim: int) -> list[Any]:
    """One precompiled plugin per built-in term of ``obj`` and ONE plugin for all its user
    terms (a fused module), for ``ndim`` (0 allowed) spatial dimensions."""
    entries = _entries(obj)
    box = boundary.box[:ndim]
    periodic = bool(np.isfinite(box).any())
    core = importlib.import_module("pigs._core")
    plugins = [
        core.builtin_plugin(term.name, ndim, periodic, box, cutoff, list(params.values()))
        for term, cutoff, params in entries
        if term is not None and term.source is None
    ]
    module, users = _user_module(entries, family, boundary, ndim)
    if module is not None:
        plugin = module.plugin(ndim, box, [e[2] for _, e in users], [e[1] for _, e in users])
        plugins.append(plugin)
    return plugins


def energy_plugin(
    potential: Potential | CustomPotential, boundary: BoundaryKernels, ndim: int | None = None
) -> list[Any]:
    """The energy plugins of ``potential`` (summed by the engine) for a system with the
    ``boundary`` kernels and ``ndim`` spatial dimensions (0 allowed; default: the boundary's):
    its ``@njit`` terms as one Numba plugin, its C++ terms as above."""
    from pigs.potentials.base import CustomPotential, Potential

    plugins = _cpp_plugins(
        potential, "energy", boundary, boundary.box.shape[0] if ndim is None else ndim
    )
    njit_part: Potential | CustomPotential | None
    if isinstance(potential, CustomPotential):
        njit_part = potential if potential.cpp is None else None
    else:
        njit_part = potential._njit_part()
    if njit_part is None and not plugins:
        njit_part = Potential()  # no terms: V = 0
    if njit_part is not None:
        plugins.append(numba_energy_plugin(njit_part, boundary))
    return plugins


def trial_plugin(
    trial: TrialWavefunction | CustomTrial, boundary: BoundaryKernels, ndim: int | None = None
) -> list[Any]:
    """The trial plugins of ``trial`` (multiplied by the engine; ``ndim`` as in
    :func:`energy_plugin`): its ``@njit`` terms as one
    Numba plugin, its C++ terms as above. None for ``Psi = 1``."""
    from pigs.trial.base import TrialWavefunction

    njit_part: TrialWavefunction | CustomTrial | None = trial
    plugins: list[Any] = []
    if isinstance(trial, TrialWavefunction):
        plugins = _cpp_plugins(
            trial, "trial", boundary, boundary.box.shape[0] if ndim is None else ndim
        )
        njit_part = trial._njit_part()
    if njit_part is not None:
        plugins.append(numba_trial_plugin(njit_part, boundary))
    return plugins
