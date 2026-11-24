"""Energy-cache strategies and ΔV kernel factories (internal).

ΔV for moving particle ``p`` at slice ``s`` is ``particle_energy(new) - e_particle[s, p]``:
``N - 1`` pair evaluations per proposal instead of the legacy ``2(N - 1)``. On acceptance
the other particles' cache entries need the old pair values, which is what the strategies
trade off. See ARCHITECTURE.md §5.3.

All kernels take a caller-owned scratch vector ``work`` (float64, length ``d``) for the
displacement, and ``pair_out`` (length ``N``) for the partner terms, so none of them
allocates (IMPLEMENTATION_PLAN Phase 6 intro). A move holds one ``work`` and one
``pair_out`` per thread and reuses them across calls.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Literal, NamedTuple

import numpy as np
from numba import njit

from pigs.potentials.base import CustomPotential

if TYPE_CHECKING:
    from pigs.boundary import BoundaryKernels
    from pigs.path import Path
    from pigs.potentials.base import Potential

#: ``"none"``: no per-particle cache (legacy behaviour, 2(N-1) evaluations per proposal).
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
    """Compiled energy kernels (``@njit``). ``x_s``/``u_s`` are one slice of the path,
    shapes ``(N, d)`` and ``(N, 3)``; ``work`` is a float64 scratch vector of length
    ``d``; ``pair_out`` a float64 vector of length ``N``."""

    #: ``(x_s, u_s, p, xp, up, species, params, pair_out, work) -> float``: energy of
    #: particle ``p`` placed at ``(xp, up)``: one-body plus every pair term with the other
    #: particles. Writes partner ``j``'s term to ``pair_out[j]`` (``pair_out[p]`` is left
    #: untouched; nothing is written if the potential has no pair term).
    particle_energy: Callable
    #: ``(x_s, u_s, species, params, e_out, work) -> float``: total energy of the slice,
    #: each pair counted once; ``e_out[p]`` is the energy of particle ``p``, so
    #: ``sum(e_out) = V_one + 2 V_pair``.
    slice_energy: Callable
    #: ``(x_s, u_s, s, p, xp, up, species, params, cache, pair_out, work) -> float``: ΔV
    #: of moving particle ``p`` of slice ``s`` to ``(xp, up)``; fills ``pair_out`` with
    #: the new pair terms. Changes neither the cache nor the path.
    delta: Callable
    #: ``(x_s, u_s, s, p, xp, up, species, params, cache, dv, pair_out, work) -> None``:
    #: accept the move just evaluated by ``delta`` (same arguments; ``dv`` and
    #: ``pair_out`` are its result). Updates the cache of slice ``s``, then writes
    #: ``xp``, ``up`` into ``x_s[p]``, ``u_s[p]`` (which they may alias). May overwrite
    #: ``pair_out``.
    commit: Callable
    #: ``(x, u, species, params, cache) -> float``: recompute every entry the strategy
    #: maintains from the full path (``x`` of shape ``(M, N, d)``) and return the largest
    #: absolute change. Allocates; meant to run rarely, and to fill a new cache.
    recompute: Callable


def allocate_cache(
    path: Path, strategy: CacheStrategy, *, max_pair_cache_bytes: int = 2**30
) -> EnergyCache:
    """The :class:`EnergyCache` for ``path``, sharing its ``v_slice`` and ``e_particle``.

    Does not compute energies: call ``kernels.recompute`` to fill the cache.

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
    potential: Potential | CustomPotential,
    boundary: BoundaryKernels,
    strategy: CacheStrategy = "particle",
) -> EnergyKernels:
    """Build the energy kernels by closing over the potential's ``@njit`` functions
    (kernel-factory pattern, ARCHITECTURE.md §5.1).

    Strategies, for a move of particle ``p`` at slice ``s`` (``v_slice[s]`` is always
    advanced by ``dv``):

    - ``"none"``: ``delta`` evaluates the particle's old and new energy (2(N-1) pair
      calls); ``commit`` has nothing more to update.
    - ``"particle"``: ``delta`` reads the old energy from ``e_particle[s, p]`` (N-1 pair
      calls); ``commit`` adds ``dv`` to ``e_particle[s, p]`` and ``new - old`` pair term
      to every other ``e_particle[s, j]``, recomputing the old terms (N-1 pair calls).
    - ``"pair"``: as ``"particle"``, but the old terms come from ``cache.pair[s, p, j]``
      (no extra pair calls), which ``commit`` then overwrites with the new ones.

    For a :class:`~pigs.potentials.base.CustomPotential` the user's two kernels are used
    as they are (wrapped to take ``work``). ``"particle"`` and ``"pair"`` then assume
    that ``pair_out[j]`` is exactly the change of particle ``j``'s energy, i.e. the
    potential is pairwise; for a many-body potential use ``"none"``.

    Raises
    ------
    ValueError
        For an unknown ``strategy``.
    """
    _check_strategy(strategy)
    displacement = boundary.displacement
    # ``particle_energy``, ``delta`` and ``commit`` are ``inline="always"``: called as
    # separate functions, each array argument costs an atomic incref/decref pair on every
    # call, which LLVM does not remove. Inlined, a move's energy evaluations compile into
    # the move (step 7.6: open boundary 4.5x -> 1.7x of hand-written C at N = 8).
    tracks_particle = strategy != "none"
    uses_pair_cache = strategy == "pair"

    if isinstance(potential, CustomPotential):
        has_pair = True
        user_particle_energy, user_slice_energy = potential.particle_energy, potential.slice_energy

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

    @njit(nogil=True, inline="always")
    def delta(
        x_s: np.ndarray,
        u_s: np.ndarray,
        s: int,
        p: int,
        xp: np.ndarray,
        up: np.ndarray,
        species: np.ndarray,
        params: object,
        cache: EnergyCache,
        pair_out: np.ndarray,
        work: np.ndarray,
    ) -> float:
        if tracks_particle:
            old = cache.e_particle[s, p]
        else:
            # pair_out is overwritten by the call for the new position, which comes last.
            old = particle_energy(x_s, u_s, p, x_s[p], u_s[p], species, params, pair_out, work)
        new = particle_energy(x_s, u_s, p, xp, up, species, params, pair_out, work)
        return new - old

    @njit(nogil=True, inline="always")
    def commit(
        x_s: np.ndarray,
        u_s: np.ndarray,
        s: int,
        p: int,
        xp: np.ndarray,
        up: np.ndarray,
        species: np.ndarray,
        params: object,
        cache: EnergyCache,
        dv: float,
        pair_out: np.ndarray,
        work: np.ndarray,
    ) -> None:
        cache.v_slice[s] += dv
        if tracks_particle:
            cache.e_particle[s, p] += dv
            if has_pair:
                n = x_s.shape[0]
                if uses_pair_cache:
                    for j in range(n):
                        if j != p:
                            cache.e_particle[s, j] += pair_out[j] - cache.pair[s, p, j]
                            cache.pair[s, p, j] = pair_out[j]
                            cache.pair[s, j, p] = pair_out[j]
                else:
                    # The old terms come from the same kernel (the only one a
                    # CustomPotential has); it overwrites pair_out, so add the new first.
                    for j in range(n):
                        if j != p:
                            cache.e_particle[s, j] += pair_out[j]
                    particle_energy(x_s, u_s, p, x_s[p], u_s[p], species, params, pair_out, work)
                    for j in range(n):
                        if j != p:
                            cache.e_particle[s, j] -= pair_out[j]
        # Last, because the old coordinates were needed above.
        for a in range(xp.shape[0]):
            x_s[p, a] = xp[a]
        for a in range(up.shape[0]):
            u_s[p, a] = up[a]

    @njit(nogil=True)
    def recompute(
        x: np.ndarray, u: np.ndarray, species: np.ndarray, params: object, cache: EnergyCache
    ) -> float:
        n_slices, n = x.shape[0], x.shape[1]
        work = np.empty(x.shape[2])
        e_out = np.empty(n)
        pair_out = np.empty(n)
        drift = 0.0
        for s in range(n_slices):
            v = slice_energy(x[s], u[s], species, params, e_out, work)
            drift = max(drift, abs(v - cache.v_slice[s]))
            cache.v_slice[s] = v
            if tracks_particle:
                for p in range(n):
                    drift = max(drift, abs(e_out[p] - cache.e_particle[s, p]))
                    cache.e_particle[s, p] = e_out[p]
            if uses_pair_cache and has_pair:
                for p in range(n):
                    particle_energy(
                        x[s], u[s], p, x[s, p], u[s, p], species, params, pair_out, work
                    )
                    for j in range(n):
                        if j != p:
                            drift = max(drift, abs(pair_out[j] - cache.pair[s, p, j]))
                            cache.pair[s, p, j] = pair_out[j]
        return drift

    return EnergyKernels(particle_energy, slice_energy, delta, commit, recompute)


def drift_exceeds(old: float, new: float, *, rtol: float = 1e-8, atol: float = 1e-10) -> bool:
    """Whether ``new`` differs from ``old`` by more than ``atol + rtol * max(|old|, |new|)``.

    Absolute plus relative tolerance, so a zero energy is fine (the legacy check divided
    by V, B8). A NaN anywhere counts as exceeding.
    """
    return not abs(new - old) <= atol + rtol * max(abs(old), abs(new))


def _check_strategy(strategy: str) -> None:
    if strategy not in _STRATEGIES:
        raise ValueError(f"strategy must be one of {_STRATEGIES}, got {strategy!r}")
