"""Energy-cache strategies, the cache arrays and the per-bead energy kernels (internal).

ΔV for moving particle ``p`` at slice ``s`` is ``particle_energy(new) - e_particle[s, p]``:
``N - 1`` pair evaluations per proposal instead of ``2(N - 1)``. On acceptance
the other particles' cache entries need the old pair values, which is what the strategies
trade off. The C++ engine (``cpp/energy.h``) implements the strategies; here are the cache
arrays it maintains and the ``@njit`` per-bead kernels of a potential that it calls (through
:mod:`pigs._plugins`).

The kernels take a caller-owned scratch vector ``work`` (float64, length ``d``) for the
displacement, and ``pair_out`` (length ``N``) for the partner terms, so none of them
allocates.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Literal, NamedTuple

import numpy as np
from numba import njit

from pigs._errmodel import numpy_error_model
from pigs.potentials.base import CustomPotential

if TYPE_CHECKING:
    from pigs.boundary import BoundaryKernels
    from pigs.path import Path
    from pigs.potentials.base import Potential

#: ``"none"``: no per-particle cache (2(N-1) evaluations per proposal).
#: ``"particle"``: cache e[s, p] (memory M*N); N-1 evaluations, plus N-1 on acceptance.
#: ``"pair"``: cache every pair term (memory M*N^2); N-1 evaluations; small N only.
CacheStrategy = Literal["none", "particle", "pair"]

_STRATEGIES = ("none", "particle", "pair")


class EnergyCache(NamedTuple):
    """The energy arrays the kernels maintain, passed to them as one argument."""

    #: ``(M,)``: total energy of each slice (the ``Path``'s array, not a copy). Every
    #: strategy maintains it.
    v_slice: np.ndarray
    #: ``(M, N)``: energy of each particle (the ``Path``'s array). Maintained by
    #: ``"particle"`` and ``"pair"``; ``"none"`` never reads or writes it.
    e_particle: np.ndarray
    #: ``(M, N, N)``, symmetric with a zero diagonal, for ``"pair"``; shape ``(0, 0, 0)``
    #: for the other strategies.
    pair: np.ndarray


class EnergyKernels(NamedTuple):
    """Compiled per-bead energy kernels (``@njit``), which :mod:`pigs._plugins` exports to
    the C++ engine. ``x_s``/``u_s`` are one slice of the path, shapes ``(N, d)`` and
    ``(N, 3)``; ``work`` is a float64 scratch vector of length ``d``; ``pair_out`` a float64
    vector of length ``N``."""

    #: ``(x_s, u_s, p, xp, up, species, params, pair_out, work) -> float``: energy of
    #: particle ``p`` placed at ``(xp, up)``: one-body plus every pair term with the other
    #: particles. Writes partner ``j``'s term to ``pair_out[j]`` (``pair_out[p]`` is left
    #: untouched; nothing is written if the potential has no pair term).
    particle_energy: Callable
    #: ``(x_s, u_s, species, params, e_out, work) -> float``: total energy of the slice,
    #: each pair counted once; ``e_out[p]`` is the energy of particle ``p``, so
    #: ``sum(e_out) = V_one + 2 V_pair``.
    slice_energy: Callable


def allocate_cache(
    path: Path, strategy: CacheStrategy, *, max_pair_cache_bytes: int = 2**30
) -> EnergyCache:
    """The :class:`EnergyCache` for ``path``, sharing its ``v_slice`` and ``e_particle``.

    Does not compute energies: call ``engine.recompute()`` to fill the cache.

    Raises
    ------
    ValueError
        For an unknown ``strategy``, or if ``"pair"`` needs ``M * N**2 * 8`` bytes and
        that exceeds ``max_pair_cache_bytes``.
    """
    _check_strategy(strategy)
    pair_shape = (0, 0, 0)
    if strategy == "pair":
        m, n = path.e_particle.shape
        pair_shape = (m, n, n)
        size = m * n * n * 8
        if size > max_pair_cache_bytes:
            raise ValueError(
                f'the "pair" cache for M={m}, N={n} needs {size} bytes, more than '
                f"max_pair_cache_bytes={max_pair_cache_bytes}; use the 'particle' strategy"
            )
    return EnergyCache(path.v_slice, path.e_particle, np.zeros(pair_shape))


def make_energy_kernels(
    potential: Potential | CustomPotential, boundary: BoundaryKernels
) -> EnergyKernels:
    """Build the per-bead energy kernels by closing over the potential's ``@njit``
    functions (kernel-factory pattern). The C++ engine (cache strategies, ΔV, commits,
    recomputation) is built on these.

    For a :class:`~pigs.potentials.base.CustomPotential` the user's two kernels are used
    as they are (wrapped to take ``work``). The ``"particle"`` and ``"pair"`` cache
    strategies then assume that ``pair_out[j]`` is exactly the change of particle ``j``'s
    energy, i.e. the potential is pairwise; for a many-body potential use ``"none"``.
    """
    displacement = boundary.displacement
    # ``particle_energy`` is ``inline="always"``: called as a separate function, each array
    # argument costs an atomic incref/decref pair on every call, which LLVM does not remove.

    if isinstance(potential, CustomPotential):
        has_pair = True
        user_particle_energy = numpy_error_model(potential.particle_energy)
        user_slice_energy = numpy_error_model(potential.slice_energy)

        @njit(nogil=True, inline="always")
        def particle_energy(
            x_s: np.ndarray,
            u_s: np.ndarray,
            p: int,
            xp: np.ndarray,
            up: np.ndarray,
            species: np.ndarray,
            params: object,
            pair_out: np.ndarray,
            work: np.ndarray,
        ) -> float:
            return user_particle_energy(x_s, u_s, p, xp, up, species, params, pair_out)

        @njit(nogil=True)
        def slice_energy(
            x_s: np.ndarray,
            u_s: np.ndarray,
            species: np.ndarray,
            params: object,
            e_out: np.ndarray,
            work: np.ndarray,
        ) -> float:
            return user_slice_energy(x_s, u_s, species, params, e_out)

    else:
        has_pair = potential.has_pair
        one_body = potential.one_body
        pair, pair_params = potential.pair_split, potential.pair_params

        @njit(nogil=True, inline="always")
        def particle_energy(
            x_s: np.ndarray,
            u_s: np.ndarray,
            p: int,
            xp: np.ndarray,
            up: np.ndarray,
            species: np.ndarray,
            params: object,
            pair_out: np.ndarray,
            work: np.ndarray,
        ) -> float:
            e = one_body(xp, up, p, species[p], params)
            if has_pair:
                pp = pair_params(params)
                for j in range(x_s.shape[0]):
                    if j != p:
                        displacement(xp, x_s[j], work)
                        v = pair(work, up, u_s[j], p, j, species[p], species[j], pp)
                        pair_out[j] = v
                        e += v
            return e

        @njit(nogil=True)
        def slice_energy(
            x_s: np.ndarray,
            u_s: np.ndarray,
            species: np.ndarray,
            params: object,
            e_out: np.ndarray,
            work: np.ndarray,
        ) -> float:
            n = x_s.shape[0]
            total = 0.0
            for p in range(n):
                e_out[p] = one_body(x_s[p], u_s[p], p, species[p], params)
                total += e_out[p]
            if has_pair:
                pp = pair_params(params)
                for i in range(n):
                    for j in range(i):
                        displacement(x_s[i], x_s[j], work)
                        v = pair(work, u_s[i], u_s[j], i, j, species[i], species[j], pp)
                        e_out[i] += v
                        e_out[j] += v
                        total += v
            return total

    return EnergyKernels(particle_energy, slice_energy)


def _check_strategy(strategy: str) -> None:
    if strategy not in _STRATEGIES:
        raise ValueError(f"strategy must be one of {_STRATEGIES}, got {strategy!r}")
