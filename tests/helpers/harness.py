"""Kernel test harness: exercise compiled kernels without a ``Simulation``.

The harness lets kernels and moves be tested before the driver exists.
It covers the pieces below, and its tests live with the kernels it serves:

- compilation bookkeeping for the closure-factory pattern;
- ``Path`` construction for a ``System`` and ``TimeGrid``;
- DOF kernel bundles, and compiled loops that run one kernel many times (so statistical
  tests do not pay a Python call per draw);
- energy-cache kernels, consistent with the path;
- move kernels with action, trial and energy kernels, assembled in ``Simulation.__init__``
  order, and a compiled sampling loop;
- compiled schedules (several moves in one sweep), and a fresh path for an existing setup
  without recompiling;
- a ``Simulation`` built once and restored to its just-built state for each test
  (``SharedSimulation``).
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, NamedTuple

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
    MoveStats,
    allocate_scratch,
    counter_width,
)
from pigs.moves.schedule import MoveSchedule
from pigs.path import InitialCondition, Path, TimeGrid
from pigs.potentials.base import CustomPotential, Potential
from pigs.potentials.kernels import (
    CacheStrategy,
    EnergyCache,
    EnergyKernels,
    allocate_cache,
    make_energy_kernels,
)
from pigs.rng import default_rng
from pigs.simulation import Simulation
from pigs.state import rng_state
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


#: Implementations of the DOF kernels: the Numba engine and the C++ core (``pigs._core``).
BACKENDS = ("numba", "cpp")


def dof_kernels(system: System, grid: TimeGrid, dof: str, backend: str = "numba") -> Any:
    """The kernels of the system's ``dof`` ("translation" or "rotation").

    ``backend="numba"`` gives the :class:`DOFKernels` bundle; ``backend="cpp"`` gives the C++
    DOF object from ``pigs._cpp.dof_kernels``, which has the same single-call methods plus the
    vectorised helpers that the factories below return for it.
    """
    if dof == "translation":
        d: Any = translation_of(system)
    elif dof == "rotation":
        d = rotation_of(system)
    else:
        raise ValueError(f"unknown DOF {dof!r}")
    if backend == "numba":
        return d.build_kernels(grid, system)
    if backend == "cpp":
        return importlib.import_module("pigs._cpp").dof_kernels(d, grid, system)
    raise ValueError(f"unknown backend {backend!r}")


def _is_cpp(kernels: Any) -> bool:
    """Whether ``kernels`` is a C++ DOF object (anything but a Numba :class:`DOFKernels`)."""
    return not isinstance(kernels, DOFKernels)


def near_sampler(kernels: Any) -> Callable:
    """``draw(olds (n, w), sigma, rng) -> news (n, w)``: one ``sample_near`` per row."""
    if _is_cpp(kernels):
        return kernels.draw_near
    sample_near = kernels.sample_near

    @njit
    def draw(olds, sigma, rng):
        out = np.empty_like(olds)
        for i in range(olds.shape[0]):
            sample_near(olds[i], sigma, rng, out[i])
        return out

    return draw


def bridge_sampler(kernels: Any) -> Callable:
    """``draw(a, b, sigma, rng, n) -> (n, w)``: ``n`` draws of ``sample_bridge(a, b)``."""
    if _is_cpp(kernels):
        return kernels.draw_bridge
    sample_bridge = kernels.sample_bridge

    @njit
    def draw(a, b, sigma, rng, n):
        out = np.empty((n, a.shape[0]))
        for i in range(n):
            sample_bridge(a, b, sigma, rng, out[i])
        return out

    return draw


def bridge_log_densities(kernels: Any) -> Callable:
    """``f(xs (n, w), a, b, sigma) -> (n,)``: ``log_bridge_density`` of each row."""
    if _is_cpp(kernels):
        return kernels.bridge_log_densities
    log_bridge_density = kernels.log_bridge_density

    @njit
    def f(xs, a, b, sigma):
        out = np.empty(xs.shape[0])
        for i in range(xs.shape[0]):
            out[i] = log_bridge_density(xs[i], a, b, sigma)
        return out

    return f


def near_log_densities(kernels: Any) -> Callable:
    """``f(xs (n, w), centre, sigma) -> (n,)``: ``log_near_density`` of each row."""
    if _is_cpp(kernels):
        return kernels.near_log_densities
    log_near_density = kernels.log_near_density

    @njit
    def f(xs, centre, sigma):
        out = np.empty(xs.shape[0])
        for i in range(xs.shape[0]):
            out[i] = log_near_density(xs[i], centre, sigma)
        return out

    return f


def link_values(kernels: Any) -> Callable:
    """``f(a (n, w), b (n, w), p, k) -> (n,)``: ``log_link`` of each pair of rows."""
    if _is_cpp(kernels):
        return kernels.link_values
    log_link = kernels.log_link

    @njit
    def f(a, b, p, k):
        out = np.empty(a.shape[0])
        for i in range(a.shape[0]):
            out[i] = log_link(a[i], b[i], p, k)
        return out

    return f


def rigid_sampler(kernels: Any, size: int) -> Callable:
    """``draw(sigma, rng, n) -> (n, size)``: ``n`` transforms from ``sample_rigid``."""
    if _is_cpp(kernels):
        return kernels.draw_rigid
    sample_rigid = kernels.sample_rigid

    @njit
    def draw(sigma, rng, n):
        out = np.empty((n, size))
        for i in range(n):
            sample_rigid(sigma, rng, out[i])
        return out

    return draw


def rigid_applier(kernels: Any) -> Callable:
    """``f(transform, xs (n, w)) -> (n, w)``: ``apply_rigid`` to every row."""
    if _is_cpp(kernels):
        return kernels.apply_rigid_rows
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
    kernels: Any  # EnergyKernels or CppEnergyKernels
    cache: EnergyCache  # filled by ``kernels.recompute``, so it matches ``path``
    species: np.ndarray
    work: np.ndarray  # scratch of length ``d`` for the kernels
    pair_out: np.ndarray  # scratch of length ``N`` for the kernels


class CppEnergyKernels:
    """The C++ ``Energy`` cache (``pigs._core.testing.Energy``) behind the call signatures of
    :class:`EnergyKernels`, so one set of assertions runs on both backends.

    ``params``, ``cache`` and ``work`` arguments are accepted and ignored: the parameters live
    in the plugins and the cache arrays are shared with the ``Energy`` at :meth:`bind`.

    The binding API (fixed by the tests): ``Energy(plugins: list, strategy: str, v_slice,
    e_particle, pair)`` with methods ``particle_energy(x_s, u_s, p, xp, up, species, pair_out)``,
    ``slice_energy(x_s, u_s, species, e_out)``, ``delta(x_s, u_s, s, p, xp, up, species,
    pair_out)``, ``commit(x_s, u_s, s, p, xp, up, species, dv, pair_out)`` and
    ``recompute(x, u, species) -> drift``.
    """

    def __init__(self, plugins: list, strategy: CacheStrategy, cache: EnergyCache | None = None):
        self.plugins = plugins  # keeps the plugins (and their cfuncs) alive
        self.strategy: CacheStrategy = strategy
        self.energy: Any = None
        if cache is not None:
            self.energy = importlib.import_module("pigs._core").testing.Energy(
                plugins, strategy, cache.v_slice, cache.e_particle, cache.pair
            )

    def bind(self, cache: EnergyCache, strategy: CacheStrategy | None = None) -> CppEnergyKernels:
        """A new object sharing the plugins, with an ``Energy`` over ``cache``'s arrays (and
        optionally another cache ``strategy``: the plugins do not depend on it)."""
        return CppEnergyKernels(self.plugins, strategy or self.strategy, cache)

    def particle_energy(self, x_s, u_s, p, xp, up, species, params, pair_out, work):
        return self.energy.particle_energy(x_s, u_s, p, xp, up, species, pair_out)

    def slice_energy(self, x_s, u_s, species, params, e_out, work):
        return self.energy.slice_energy(x_s, u_s, species, e_out)

    def delta(self, x_s, u_s, s, p, xp, up, species, params, cache, pair_out, work):
        return self.energy.delta(x_s, u_s, s, p, xp, up, species, pair_out)

    def commit(self, x_s, u_s, s, p, xp, up, species, params, cache, dv, pair_out, work):
        self.energy.commit(x_s, u_s, s, p, xp, up, species, dv, pair_out)

    def recompute(self, x, u, species, params, cache):
        return self.energy.recompute(x, u, species)


def energy_setup(
    system: System,
    grid: TimeGrid,
    potential: Potential | CustomPotential,
    strategy: CacheStrategy = "particle",
    *,
    seed: int = 0,
    kernels: Any = None,
    backend: str = "numba",
) -> EnergySetup:
    """A random path for ``system`` with the energy kernels of ``potential`` and a cache
    for ``strategy`` already filled. Call the kernels with ``potential.params``.

    ``backend="cpp"`` gives a :class:`CppEnergyKernels` over the Numba-exported plugin of
    ``potential`` (same call signatures; ``params`` and ``work`` are ignored).

    Pass ``kernels`` (built for the same potential, boundary and strategy) to reuse their
    compilation across systems that differ only in ``N`` or the seed."""
    path = make_path(system, grid, seed=seed)
    cache = allocate_cache(path, strategy)
    if kernels is None:
        boundary = system.translation.boundary if system.translation else OpenBoundary()
        boundary_kernels = boundary.build_kernels(max(system.ndim, 1))
        if backend == "cpp":
            plugin = importlib.import_module("pigs._plugins").energy_plugin(
                potential, boundary_kernels
            )
            kernels = CppEnergyKernels([plugin], strategy)
        else:
            kernels = make_energy_kernels(potential, boundary_kernels, strategy)
    if isinstance(kernels, CppEnergyKernels):
        kernels = kernels.bind(cache, strategy)
    species = system.species_array()
    kernels.recompute(path.x, path.u, species, potential.params, cache)
    return EnergySetup(
        path, kernels, cache, species, np.empty(system.ndim), np.empty(system.n_particles)
    )


# ---------------------------------------------------------------------- move kernels


class MoveSetup(NamedTuple):
    """One move kernel with everything it runs on, assembled in ``Simulation.__init__``
    order but without a ``Simulation``."""

    path: Path
    state: MoveState  # shares x, u, v_slice and e_particle with ``path``
    scratch: MoveScratch
    kernel: Callable  # (state, scratch, rng, scale, counts) -> None
    counts: np.ndarray  # int64 counter row of length counter_width(move.n_stages)
    context: MoveContext
    move: Move


class _Assembly(NamedTuple):
    path: Path
    state: MoveState
    contexts: dict[str, MoveContext]  # one per DOF present in the system


def _assemble(
    system: System,
    grid: TimeGrid,
    potential: Potential | CustomPotential,
    trial: TrialWavefunction | CustomTrial,
    action: Action,
    strategy: CacheStrategy,
    initial: InitialCondition | None,
    seed: int,
) -> _Assembly:
    """Path with a filled cache, the move state, and a ``MoveContext`` per present DOF."""
    path = make_path(system, grid, initial, seed=seed)
    boundary = system.translation.boundary if system.translation else OpenBoundary()
    boundary_kernels = boundary.build_kernels(max(system.ndim, 1))
    energy = make_energy_kernels(potential, boundary_kernels, strategy)
    cache = allocate_cache(path, strategy)
    species = system.species_array()
    energy.recompute(path.x, path.u, species, potential.params, cache)
    action_kernels = action.build_kernels(grid)
    trial_kernels = make_trial_kernels(trial, boundary_kernels)
    contexts = {
        dof: MoveContext(
            grid=grid,
            dof=dof_kernels(system, grid, dof),
            dof_index=index,
            action=action_kernels,
            energy=energy,
            trial=trial_kernels,
        )
        for dof, index in DOF_INDEX.items()
        if getattr(system, dof) is not None
    }
    state = MoveState(path.x, path.u, species, cache, potential.params, trial.params)
    return _Assembly(path, state, contexts)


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

    Runs ``move.validate(grid)`` first. The path starts from ``initial`` (default: one
    :func:`random_configuration` drawn with ``seed``, replicated to every slice). Run the
    kernel as ``setup.kernel(setup.state, setup.scratch, rng, scale, setup.counts)``, or
    many times with :func:`move_sampler`. :func:`reset_path` starts a new chain with the
    same compiled kernels."""
    move.validate(grid)
    if getattr(system, move.dof) is None:
        raise ValueError(f"the system has no {move.dof} DOF")
    a = _assemble(system, grid, potential, trial, action, strategy, initial, seed)
    context = a.contexts[move.dof]
    return MoveSetup(
        a.path,
        a.state,
        allocate_scratch(system, grid),
        move.build_kernel(context),
        np.zeros(counter_width(move.n_stages), dtype=np.int64),
        context,
        move,
    )


def reset_path(
    setup: MoveSetup | ScheduleSetup,
    initial: InitialCondition | None = None,
    *,
    seed: int = 0,
    trial_params: object = None,
    potential_params: object = None,
) -> MoveSetup | ScheduleSetup:
    """Start a new chain on an existing setup without compiling anything.

    The path is overwritten *in place* (so samplers built for ``setup`` keep working) from
    ``initial`` and ``seed`` as in :func:`move_setup`, the cache is recomputed and the
    counters are zeroed. ``trial_params`` / ``potential_params`` (if not ``None``) replace
    the runtime parameters; they must have the same Numba type as before (e.g.
    ``pigs.GaussianTrial(0.3).params`` for a ``GaussianTrial`` setup). Returns the setup
    with the new state; use the returned object (its ``state`` may be a new tuple)."""
    path = setup.path
    fresh = make_path(path.system, path.grid, initial, seed=seed)
    path.x[...] = fresh.x
    path.u[...] = fresh.u
    state = setup.state
    if trial_params is not None:
        state = state._replace(trial_params=trial_params)
    if potential_params is not None:
        state = state._replace(potential_params=potential_params)
    energy = setup.context.energy if isinstance(setup, MoveSetup) else setup.energy
    energy.recompute(state.x, state.u, state.species, state.potential_params, state.cache)
    setup.counts[...] = 0
    return setup._replace(state=state)


def move_sampler(setup: MoveSetup) -> Callable:
    """``run(rng, scale, n_samples, attempts_between, state=None) -> samples``: in one
    compiled call, repeat ``n_samples`` times: make ``attempts_between`` attempts, then
    record a copy of the coordinates the move acts on (``x`` or ``u``). ``samples`` has
    shape ``(n_samples, M, N, width)``. Counters accumulate in ``setup.counts``; the path
    and cache keep the final state, so a second call continues the chain. Pass the
    ``state`` returned by :func:`reset_path` when it replaced the parameters."""
    kernel = setup.kernel
    default_state, scratch, counts = setup.state, setup.scratch, setup.counts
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

    def run(
        rng: np.random.Generator,
        scale: float,
        n_samples: int,
        attempts_between: int,
        state: MoveState | None = None,
    ):
        st = default_state if state is None else state
        return run_loop(st, scratch, coords, rng, scale, counts, n_samples, attempts_between)

    return run


# ------------------------------------------------------------------ schedule kernels


class ScheduleSetup(NamedTuple):
    """A compiled sweep over a :class:`MoveSchedule`, without a ``Simulation``."""

    path: Path
    state: MoveState
    scratch: MoveScratch
    run_steps: Callable  # (state, scratch, rng, scales, n_steps, counts) -> None
    counts: np.ndarray  # int64, (n_moves, width), from schedule.new_stats()
    stats: tuple[MoveStats, ...]  # views of ``counts`` rows
    scales: np.ndarray  # float64 per move, initialised from move.scale; edit in place
    energy: EnergyKernels
    contexts: dict[str, MoveContext]
    schedule: MoveSchedule
    steps_per_sweep: int


def schedule_setup(
    system: System,
    grid: TimeGrid,
    potential: Potential | CustomPotential,
    trial: TrialWavefunction | CustomTrial,
    action: Action,
    schedule: MoveSchedule,
    *,
    strategy: CacheStrategy = "particle",
    initial: InitialCondition | None = None,
    seed: int = 0,
) -> ScheduleSetup:
    """Validate ``schedule`` against ``grid`` and ``system``, then compile its sweep on a
    path with a filled energy cache (path as in :func:`move_setup`). Run it as
    ``setup.run_steps(setup.state, setup.scratch, rng, setup.scales, n_steps, setup.counts)``
    or with :func:`schedule_sampler`."""
    schedule.validate(grid, system)
    a = _assemble(system, grid, potential, trial, action, strategy, initial, seed)
    counts, stats = schedule.new_stats()
    return ScheduleSetup(
        a.path,
        a.state,
        allocate_scratch(system, grid),
        schedule.build_runner(a.contexts),
        counts,
        stats,
        np.array([m.scale for m in schedule.moves], dtype=np.float64),
        next(iter(a.contexts.values())).energy,
        a.contexts,
        schedule,
        schedule.resolve_steps_per_sweep(system.n_particles, grid),
    )


def schedule_sampler(setup: ScheduleSetup, dof: str = "translation") -> Callable:
    """``run(rng, n_samples, steps_between, state=None) -> samples``: in one compiled
    call, repeat ``n_samples`` times: run ``steps_between`` schedule steps, then record a
    copy of the ``dof`` coordinates (``x`` or ``u``), shape ``(n_samples, M, N, width)``.
    Counters accumulate in ``setup.counts`` and the chain continues across calls."""
    run_steps = setup.run_steps
    default_state, scratch, counts, scales = setup.state, setup.scratch, setup.counts, setup.scales
    coords = setup.path.x if DOF_INDEX[dof] == 0 else setup.path.u

    @njit
    def run_loop(state, scratch, coords, rng, scales, counts, n_samples, steps_between):
        m, n, w = coords.shape
        out = np.empty((n_samples, m, n, w))
        for i in range(n_samples):
            run_steps(state, scratch, rng, scales, steps_between, counts)
            out[i] = coords
        return out

    def run(
        rng: np.random.Generator,
        n_samples: int,
        steps_between: int,
        state: MoveState | None = None,
    ):
        st = default_state if state is None else state
        return run_loop(st, scratch, coords, rng, scales, counts, n_samples, steps_between)

    return run


def _copy_params(params: Any) -> Any:
    """Copy of ``params``: an array, or a tuple of them (a sum of terms)."""
    if isinstance(params, tuple):
        return tuple(_copy_params(p) for p in params)
    return None if params is None else np.array(params)


def _write_params(params: Any, values: Any) -> None:
    """Write ``values`` into ``params`` in place (the state aliases the arrays); ``None``
    entries of a tuple are left alone; parameterless terms (``None``) have nothing to restore."""
    if params is None:
        return
    if isinstance(params, tuple):
        for p, v in zip(params, values, strict=True):
            if v is not None:
                _write_params(p, v)
    else:
        params[...] = values


class SharedSimulation:
    """A ``Simulation`` compiled once and snapshotted right after construction.

    Wrap the build in a cached factory (``functools.cache``) so a module compiles each
    configuration once, and start every test from :meth:`fresh`, so that tests sharing the
    object do not depend on the order they run in.

    The runtime parameters (``sim.trial.params``, ``sim.potential.params``) are arguments
    of the compiled kernels, not closure constants, and the simulation's state aliases
    these arrays; so one build serves configurations that differ only in their values.
    """

    def __init__(self, sim: Simulation) -> None:
        self.sim = sim
        #: ``sim.get_state()`` right after construction.
        self.initial_state = sim.get_state()
        self._trial_params = _copy_params(sim.trial.params)
        self._potential_params = _copy_params(sim.potential.params)

    def fresh(
        self,
        seed: int | None = None,
        *,
        trial_params: object = None,
        potential_params: object = None,
    ) -> Simulation:
        """The shared simulation restored to its just-built state (path, caches, counters,
        scales, runtime parameters and RNG); with ``seed``, the RNG is that of
        ``pigs.default_rng(seed)`` instead, giving an independent chain. It is always the
        same object: don't keep it across another ``fresh`` call.

        ``trial_params`` / ``potential_params`` (if not ``None``) are written in place into
        the parameter arrays (same shape as the built ones; for a sum of terms, which has
        a tuple of arrays, give a tuple with ``None`` for the terms to leave alone) and the
        energy caches are recomputed; the next ``fresh`` restores the built values."""
        sim = self.sim
        _write_params(sim.trial.params, self._trial_params)
        _write_params(sim.potential.params, self._potential_params)
        state = dict(self.initial_state)
        if seed is not None:
            bit_generator = type(sim.rng.bit_generator)
            state["rng"] = rng_state(default_rng(seed, bit_generator=bit_generator))
        sim.set_state(state)
        if trial_params is not None or potential_params is not None:
            if trial_params is not None:
                _write_params(sim.trial.params, trial_params)
            if potential_params is not None:
                _write_params(sim.potential.params, potential_params)
            sim.recompute_energies()
        return sim
