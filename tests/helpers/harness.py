"""Kernel test harness: exercise compiled kernels without a ``Simulation``.

The harness lets kernels and moves be tested before the driver exists (IMPLEMENTATION_PLAN
step 0.5, ARCHITECTURE.md §5.2). It grows step by step as kernels appear, and its tests live
with the kernels it serves:

- compilation bookkeeping for the closure-factory pattern (§5.1): this module, now;
- ``Path`` construction for a ``System`` and ``TimeGrid``: this module, now;
- DOF kernel bundles, and compiled loops that run one kernel many times (so statistical
  tests do not pay a Python call per draw): this module, now;
- energy-cache kernels, consistent with the path: this module, now;
- move kernels with action, trial and energy kernels, assembled in ``Simulation.__init__``
  order, and a compiled sampling loop: this module, from Phase 6.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import NamedTuple

import numpy as np
from numba import njit
from numba.core.dispatcher import Dispatcher

from pigs.action.base import Action
from pigs.boundary import OpenBoundary, PeriodicBox
from pigs.dof import DOFKernels, LinearRotor, Translation
from pigs.moves.base import (
    DOF_INDEX,
    Move,
    MoveContext,
    MoveScratch,
    MoveState,
    allocate_scratch,
    counter_width,
)
from pigs.path import InitialCondition, Path, TimeGrid
from pigs.potentials.base import CustomPotential, Potential
from pigs.potentials.kernels import (
    CacheStrategy,
    EnergyCache,
    EnergyKernels,
    allocate_cache,
    make_energy_kernels,
)
from pigs.system import System
from pigs.trial.base import CustomTrial, TrialWavefunction
from pigs.trial.kernels import make_trial_kernels


def signature_count(dispatcher: Dispatcher) -> int:
    """Number of type signatures ``dispatcher`` has compiled so far."""
    return len(dispatcher.signatures)


@contextmanager
def no_new_compilation(*dispatchers: Dispatcher) -> Iterator[None]:
    """Assert that the block compiles no new specialisation of any of ``dispatchers``.

    Use it to check that runtime parameters (``params``) are arguments rather than closure
    constants: changing their values must not trigger a recompilation.
    """
    before = [signature_count(d) for d in dispatchers]
    yield
    after = [signature_count(d) for d in dispatchers]
    grown = [
        f"{d.py_func.__qualname__}: {b} -> {a} signatures"
        for d, b, a in zip(dispatchers, before, after, strict=True)
        if a != b
    ]
    assert not grown, "unexpected recompilation: " + "; ".join(grown)


def translation_of(system: System) -> Translation:
    """The system's translational DOF; fails the test if it is absent."""
    assert system.translation is not None, "system has no translational DOF"
    return system.translation


def rotation_of(system: System) -> LinearRotor:
    """The system's rotational DOF; fails the test if it is absent."""
    assert system.rotation is not None, "system has no rotational DOF"
    return system.rotation


def random_configuration(system: System, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """A random single configuration ``(x0, u0)`` for ``system``.

    Positions are uniform in the box for periodic dimensions and standard normal for open
    ones; orientations are uniform on the sphere. Absent DOFs get zero-width arrays.
    """
    n = system.n_particles
    x0 = rng.standard_normal((n, system.ndim))
    if system.translation is not None and isinstance(system.translation.boundary, PeriodicBox):
        lengths = system.translation.boundary.box_lengths(system.ndim)
        periodic = np.isfinite(lengths)
        x0[:, periodic] = rng.uniform(0.0, 1.0, (n, int(periodic.sum()))) * lengths[periodic]
    u0 = rng.standard_normal((n, system.orientation_width))
    if system.orientation_width:
        u0 /= np.linalg.norm(u0, axis=1, keepdims=True)
    return x0, u0


def make_path(
    system: System,
    grid: TimeGrid,
    initial: InitialCondition | None = None,
    *,
    seed: int = 0,
) -> Path:
    """A ``Path`` for ``system`` on ``grid``; by default every slice starts from one
    :func:`random_configuration` drawn with ``seed``."""
    rng = np.random.Generator(np.random.PCG64DXSM(seed))
    return Path.from_initial(
        grid, system, random_configuration if initial is None else initial, rng
    )


# ------------------------------------------------------------------------ DOF kernels


def dof_kernels(system: System, grid: TimeGrid, dof: str) -> DOFKernels:
    """The compiled kernel bundle of the system's ``dof`` ("translation" or "rotation")."""
    if dof == "translation":
        return translation_of(system).build_kernels(grid, system)
    if dof == "rotation":
        return rotation_of(system).build_kernels(grid, system)
    raise ValueError(f"unknown DOF {dof!r}")


def near_sampler(kernels: DOFKernels) -> Callable:
    """``draw(olds (n, w), sigma, rng) -> news (n, w)``: one ``sample_near`` per row."""
    sample_near = kernels.sample_near

    @njit
    def draw(olds, sigma, rng):
        out = np.empty_like(olds)
        for i in range(olds.shape[0]):
            sample_near(olds[i], sigma, rng, out[i])
        return out

    return draw


def bridge_sampler(kernels: DOFKernels) -> Callable:
    """``draw(a, b, sigma, rng, n) -> (n, w)``: ``n`` draws of ``sample_bridge(a, b)``."""
    sample_bridge = kernels.sample_bridge

    @njit
    def draw(a, b, sigma, rng, n):
        out = np.empty((n, a.shape[0]))
        for i in range(n):
            sample_bridge(a, b, sigma, rng, out[i])
        return out

    return draw


def bridge_log_densities(kernels: DOFKernels) -> Callable:
    """``f(xs (n, w), a, b, sigma) -> (n,)``: ``log_bridge_density`` of each row."""
    log_bridge_density = kernels.log_bridge_density

    @njit
    def f(xs, a, b, sigma):
        out = np.empty(xs.shape[0])
        for i in range(xs.shape[0]):
            out[i] = log_bridge_density(xs[i], a, b, sigma)
        return out

    return f


def near_log_densities(kernels: DOFKernels) -> Callable:
    """``f(xs (n, w), centre, sigma) -> (n,)``: ``log_near_density`` of each row."""
    log_near_density = kernels.log_near_density

    @njit
    def f(xs, centre, sigma):
        out = np.empty(xs.shape[0])
        for i in range(xs.shape[0]):
            out[i] = log_near_density(xs[i], centre, sigma)
        return out

    return f


def link_values(kernels: DOFKernels) -> Callable:
    """``f(a (n, w), b (n, w), p, k) -> (n,)``: ``log_link`` of each pair of rows."""
    log_link = kernels.log_link

    @njit
    def f(a, b, p, k):
        out = np.empty(a.shape[0])
        for i in range(a.shape[0]):
            out[i] = log_link(a[i], b[i], p, k)
        return out

    return f


def rigid_sampler(kernels: DOFKernels, size: int) -> Callable:
    """``draw(sigma, rng, n) -> (n, size)``: ``n`` transforms from ``sample_rigid``."""
    sample_rigid = kernels.sample_rigid

    @njit
    def draw(sigma, rng, n):
        out = np.empty((n, size))
        for i in range(n):
            sample_rigid(sigma, rng, out[i])
        return out

    return draw


def rigid_applier(kernels: DOFKernels) -> Callable:
    """``f(transform, xs (n, w)) -> (n, w)``: ``apply_rigid`` to every row."""
    apply_rigid = kernels.apply_rigid

    @njit
    def f(transform, xs):
        out = np.empty_like(xs)
        for i in range(xs.shape[0]):
            apply_rigid(transform, xs[i], out[i])
        return out

    return f


# -------------------------------------------------------------------- energy kernels


class EnergySetup(NamedTuple):
    """Everything an energy-kernel test needs, consistent with each other."""

    path: Path
    kernels: EnergyKernels
    cache: EnergyCache  # filled by ``kernels.recompute``, so it matches ``path``
    species: np.ndarray
    work: np.ndarray  # scratch of length ``d`` for the kernels
    pair_out: np.ndarray  # scratch of length ``N`` for the kernels


def energy_setup(
    system: System,
    grid: TimeGrid,
    potential: Potential | CustomPotential,
    strategy: CacheStrategy = "particle",
    *,
    seed: int = 0,
    kernels: EnergyKernels | None = None,
) -> EnergySetup:
    """A random path for ``system`` with the energy kernels of ``potential`` and a cache
    for ``strategy`` already filled. Call the kernels with ``potential.params``.

    Pass ``kernels`` (built for the same potential, boundary and strategy) to reuse their
    compilation across systems that differ only in ``N`` or the seed."""
    path = make_path(system, grid, seed=seed)
    if kernels is None:
        boundary = system.translation.boundary if system.translation else OpenBoundary()
        boundary_kernels = boundary.build_kernels(max(system.ndim, 1))
        kernels = make_energy_kernels(potential, boundary_kernels, strategy)
    cache = allocate_cache(path, strategy)
    species = system.species_array()
    kernels.recompute(path.x, path.u, species, potential.params, cache)
    return EnergySetup(
        path, kernels, cache, species, np.empty(system.ndim), np.empty(system.n_particles)
    )


# ---------------------------------------------------------------------- move kernels


class MoveSetup(NamedTuple):
    """One move kernel with everything it runs on, assembled in ``Simulation.__init__``
    order (ARCHITECTURE.md §5.2) but without a ``Simulation``."""

    path: Path
    state: MoveState  # shares x, u, v_slice and e_particle with ``path``
    scratch: MoveScratch
    kernel: Callable  # (state, scratch, rng, scale, counts) -> None
    counts: np.ndarray  # int64 counter row of length counter_width(move.n_levels)
    context: MoveContext
    move: Move


def move_setup(
    system: System,
    grid: TimeGrid,
    potential: Potential | CustomPotential,
    trial: TrialWavefunction | CustomTrial,
    action: Action,
    move: Move,
    *,
    strategy: CacheStrategy = "particle",
    initial: InitialCondition | None = None,
    seed: int = 0,
) -> MoveSetup:
    """Build ``move``'s kernel for ``system`` and a path with a filled energy cache.

    The path starts from ``initial`` (default: one :func:`random_configuration` drawn with
    ``seed``, replicated to every slice). Run the kernel as
    ``setup.kernel(setup.state, setup.scratch, rng, scale, setup.counts)``, or many times
    with :func:`move_sampler`."""
    path = make_path(system, grid, initial, seed=seed)
    boundary = system.translation.boundary if system.translation else OpenBoundary()
    boundary_kernels = boundary.build_kernels(max(system.ndim, 1))
    energy = make_energy_kernels(potential, boundary_kernels, strategy)
    cache = allocate_cache(path, strategy)
    species = system.species_array()
    energy.recompute(path.x, path.u, species, potential.params, cache)
    context = MoveContext(
        grid=grid,
        dof=dof_kernels(system, grid, move.dof),
        dof_index=DOF_INDEX[move.dof],
        action=action.build_kernels(grid),
        energy=energy,
        trial=make_trial_kernels(trial, boundary_kernels),
    )
    state = MoveState(path.x, path.u, species, cache, potential.params, trial.params)
    return MoveSetup(
        path,
        state,
        allocate_scratch(system, grid),
        move.build_kernel(context),
        np.zeros(counter_width(move.n_levels), dtype=np.int64),
        context,
        move,
    )


def move_sampler(setup: MoveSetup) -> Callable:
    """``run(rng, scale, n_samples, attempts_between) -> samples``: in one compiled call,
    repeat ``n_samples`` times: make ``attempts_between`` attempts, then record a copy of
    the coordinates the move acts on (``x`` or ``u``). ``samples`` has shape
    ``(n_samples, M, N, width)``. Counters accumulate in ``setup.counts``; the path and
    cache keep the final state, so a second call continues the chain."""
    kernel = setup.kernel
    state, scratch, counts = setup.state, setup.scratch, setup.counts
    coords = setup.path.x if setup.context.dof_index == 0 else setup.path.u

    @njit
    def run_loop(state, scratch, coords, rng, scale, counts, n_samples, attempts_between):
        m, n, w = coords.shape
        out = np.empty((n_samples, m, n, w))
        for i in range(n_samples):
            for _ in range(attempts_between):
                kernel(state, scratch, rng, scale, counts)
            out[i] = coords
        return out

    def run(rng: np.random.Generator, scale: float, n_samples: int, attempts_between: int):
        return run_loop(state, scratch, coords, rng, scale, counts, n_samples, attempts_between)

    return run
