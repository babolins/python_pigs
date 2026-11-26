"""Test harness: exercise the C++ components and engine without a ``Simulation``.

Everything runs on the C++ core (``pigs._core``); the harness covers:

- ``Path`` construction for a ``System`` and ``TimeGrid``;
- C++ DOF objects, and vectorised loops that run one kernel many times (so statistical
  tests do not pay a Python call per draw);
- the C++ energy cache, consistent with the path;
- one move, or a schedule of moves, on a ``pigs._core.Engine`` (``pigs._cpp.build_engine``)
  behind call shapes that also serve Python oracles of the moves, and sampling loops;
- a fresh path for an existing setup without rebuilding;
- a ``Simulation`` built once and restored to its just-built state for each test
  (``SharedSimulation``).
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

import numpy as np

from pigs.action import ExtrapolatedAction, PrimitiveAction
from pigs.action.base import Action
from pigs.boundary import OpenBoundary, PeriodicBox
from pigs.dof import LinearRotor, Translation
from pigs.moves.base import DOF_INDEX, Move, MoveStats, counter_width
from pigs.moves.schedule import MoveSchedule
from pigs.path import InitialCondition, Path, TimeGrid
from pigs.potentials.base import CustomPotential, Potential
from pigs.potentials.kernels import CacheStrategy, EnergyCache, allocate_cache
from pigs.rng import default_rng
from pigs.simulation import Simulation
from pigs.state import rng_state
from pigs.system import System
from pigs.trial.base import CustomTrial, TrialWavefunction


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


def dof_kernels(system: System, grid: TimeGrid, dof: str) -> Any:
    """The C++ DOF object (``pigs._cpp.dof_kernels``) of the system's ``dof`` ("translation"
    or "rotation"): single-call methods plus the vectorised helpers that the factories below
    return."""
    if dof == "translation":
        d: Any = translation_of(system)
    elif dof == "rotation":
        d = rotation_of(system)
    else:
        raise ValueError(f"unknown DOF {dof!r}")
    return importlib.import_module("pigs._cpp").dof_kernels(d, grid, system)


def near_sampler(kernels: Any) -> Callable:
    """``draw(olds (n, w), sigma, rng) -> news (n, w)``: one ``sample_near`` per row."""
    return kernels.draw_near


def bridge_sampler(kernels: Any) -> Callable:
    """``draw(a, b, sigma, rng, n) -> (n, w)``: ``n`` draws of ``sample_bridge(a, b)``."""
    return kernels.draw_bridge


def bridge_log_densities(kernels: Any) -> Callable:
    """``f(xs (n, w), a, b, sigma) -> (n,)``: ``log_bridge_density`` of each row."""
    return kernels.bridge_log_densities


def near_log_densities(kernels: Any) -> Callable:
    """``f(xs (n, w), centre, sigma) -> (n,)``: ``log_near_density`` of each row."""
    return kernels.near_log_densities


def link_values(kernels: Any) -> Callable:
    """``f(a (n, w), b (n, w), p, k) -> (n,)``: ``log_link`` of each pair of rows."""
    return kernels.link_values


def rigid_sampler(kernels: Any, size: int) -> Callable:
    """``draw(sigma, rng, n) -> (n, size)``: ``n`` transforms from ``sample_rigid``."""
    return kernels.draw_rigid


def rigid_applier(kernels: Any) -> Callable:
    """``f(transform, xs (n, w)) -> (n, w)``: ``apply_rigid`` to every row."""
    return kernels.apply_rigid_rows


# -------------------------------------------------------------------- energy kernels


class EnergySetup(NamedTuple):
    """Everything an energy-kernel test needs, consistent with each other."""

    path: Path
    kernels: CppEnergyKernels
    cache: EnergyCache  # filled by ``kernels.recompute``, so it matches ``path``
    species: np.ndarray
    work: np.ndarray  # scratch of length ``d`` for the kernels
    pair_out: np.ndarray  # scratch of length ``N`` for the kernels


class CppEnergyKernels:
    """The C++ ``Energy`` cache (``pigs._core.testing.Energy``) behind the call signatures of
    the old Numba energy kernels (``particle_energy``, ``slice_energy``, ``delta``, ``commit``,
    ``recompute``).

    ``params``, ``cache`` and ``work`` arguments are accepted and ignored: the parameters live
    in the plugins and the cache arrays are shared with the ``Energy`` at :meth:`bind`.

    The binding API: ``Energy(plugins: list, strategy: str, v_slice, e_particle, pair)`` with
    methods ``particle_energy(x_s, u_s, p, xp, up, species, pair_out)``,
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


def _boundary_kernels(system: System) -> Any:
    boundary = system.translation.boundary if system.translation else OpenBoundary()
    return boundary.build_kernels(max(system.ndim, 1))


def _as_list(plugins: Any) -> list:
    return list(plugins) if isinstance(plugins, list | tuple) else [plugins]


def energy_plugins(potential: Potential | CustomPotential, system: System) -> list:
    """The C++ energy plugins of ``potential`` for ``system``'s boundary (built-in, user C++
    and Numba terms each get their own), as a list for :class:`CppEnergyKernels`."""
    plugins = importlib.import_module("pigs._plugins")
    return _as_list(plugins.energy_plugin(potential, _boundary_kernels(system), system.ndim))


def cpp_trial(trial: TrialWavefunction | CustomTrial, system: System) -> Any:
    """The C++ ``Trial`` (``pigs._core.testing.Trial``) over the plugins of ``trial``, with
    methods ``log_ratio(x, u, p, xp, up, species)`` and ``kinetic_local(x, u, lam, B, species)``."""
    plugins = importlib.import_module("pigs._plugins")
    made = _as_list(plugins.trial_plugin(trial, _boundary_kernels(system), system.ndim))
    return importlib.import_module("pigs._core").testing.Trial(made)


def _build_plugins(
    system: System, potential: Potential | CustomPotential, trial: TrialWavefunction | CustomTrial
) -> tuple[Any, Any]:
    """``(energy_plugin, trial_plugin)`` of the physics, each built (compiled) once."""
    plugins = importlib.import_module("pigs._plugins")
    boundary = _boundary_kernels(system)
    return (
        plugins.energy_plugin(potential, boundary, system.ndim),
        plugins.trial_plugin(trial, boundary, system.ndim),
    )


def energy_setup(
    system: System,
    grid: TimeGrid,
    potential: Potential | CustomPotential,
    strategy: CacheStrategy = "particle",
    *,
    seed: int = 0,
    kernels: CppEnergyKernels | None = None,
) -> EnergySetup:
    """A random path for ``system`` with the C++ energy cache (:class:`CppEnergyKernels`, over
    the Numba-exported plugin of ``potential``) for ``strategy``, already filled. Call the
    kernels with ``potential.params`` (ignored).

    Pass ``kernels`` (built for the same potential, boundary and strategy) to reuse their
    compilation across systems that differ only in ``N`` or the seed."""
    path = make_path(system, grid, seed=seed)
    cache = allocate_cache(path, strategy)
    if kernels is None:
        kernels = CppEnergyKernels(energy_plugins(potential, system), strategy)
    kernels = kernels.bind(cache, strategy)
    species = system.species_array()
    kernels.recompute(path.x, path.u, species, potential.params, cache)
    return EnergySetup(
        path, kernels, cache, species, np.empty(system.ndim), np.empty(system.n_particles)
    )


# ---------------------------------------------------------------------- move kernels


def random_index(rng: np.random.Generator, n: int) -> int:
    """Uniform integer in ``0..n-1`` from one ``rng.random()``: the engine's index rule."""
    return min(int(rng.random() * n), n - 1)


class MoveState(NamedTuple):
    """The mutable path state and runtime parameters of a move (for Python oracles)."""

    x: np.ndarray  # (M, N, d) positions (the ``Path``'s array)
    u: np.ndarray  # (M, N, 3) orientations, trailing dimension 0 if absent
    species: np.ndarray  # (N,) int64
    cache: EnergyCache  # shares ``v_slice`` and ``e_particle`` with the ``Path``
    potential_params: Any
    trial_params: Any


class MoveScratch(NamedTuple):
    """Scratch arrays for Python oracles of the moves (float64)."""

    v_new: np.ndarray  # (M,) proposed slice energies
    pair_out: np.ndarray  # (N,) new pair terms
    work: np.ndarray  # (d,) displacement scratch
    x_new: np.ndarray  # (d,) a proposed position
    u_new: np.ndarray  # (w,) a proposed orientation
    x_path: np.ndarray  # (M, d) proposed positions of the moved particle, row s for slice s
    u_path: np.ndarray  # (M, w)
    pair_rows: np.ndarray  # (M, N) row s is the ``pair_out`` of the ``delta`` at slice s
    dv: np.ndarray  # (M,) ``dv[s]`` is the ΔV of ``delta`` at slice s
    x_transform: np.ndarray  # (rigid_transform_size,) of the translation DOF
    u_transform: np.ndarray  # (rigid_transform_size,) of the rotation DOF


def allocate_scratch(system: System, grid: TimeGrid) -> MoveScratch:
    """A :class:`MoveScratch` sized for ``system`` on ``grid``."""
    d, n, m = system.ndim, system.n_particles, grid.n_slices
    w = system.orientation_width
    translation, rotation = system.translation, system.rotation
    return MoveScratch(
        v_new=np.zeros(m),
        pair_out=np.zeros(n),
        work=np.zeros(d),
        x_new=np.zeros(d),
        u_new=np.zeros(w),
        x_path=np.zeros((m, d)),
        u_path=np.zeros((m, w)),
        pair_rows=np.zeros((m, n)),
        dv=np.zeros(m),
        x_transform=np.zeros(translation.rigid_transform_size if translation else 0),
        u_transform=np.zeros(rotation.rigid_transform_size if rotation else 0),
    )


class MoveContext(NamedTuple):
    """The C++ components a move works with, for Python oracles of the moves."""

    grid: TimeGrid
    dof: Any  # C++ DOF object
    dof_index: int  # which coordinate array the DOF occupies (0 = x, 1 = u), DOF_INDEX
    action: Any  # C++ action object
    energy: CppEnergyKernels
    trial: _CppTrial


class _CppTrial:
    """The C++ ``Trial`` behind the call shapes of the old Numba trial kernels (``params`` and
    ``work`` are ignored: the plugin reads the live parameters)."""

    def __init__(self, trial: Any) -> None:
        self.trial = trial

    def log_ratio(self, x_end, u_end, p, xp, up, species, params, work):
        return self.trial.log_ratio(x_end, u_end, p, xp, up, species)

    def kinetic_local(self, x_end, u_end, lam, B, species, params):
        return self.trial.kinetic_local(x_end, u_end, lam, B, species)


class _CppMoveEnergy(CppEnergyKernels):
    """:class:`CppEnergyKernels` whose ``delta``, ``commit`` and ``recompute`` act on the
    ``cache`` they are given: oracles run on copies of the state and ``recompute`` fills a
    fresh cache. The C++ ``Energy`` is bound to one cache, so an ``Energy`` is bound (and
    kept, a few at a time) for each cache passed in."""

    _KEPT = 8

    def __init__(self, plugins: list, strategy: CacheStrategy, cache: EnergyCache) -> None:
        super().__init__(plugins, strategy, cache)
        self._primary = (cache, self.energy)
        self._others: dict[tuple[int, ...], tuple[EnergyCache, Any]] = {}

    def _energy_for(self, cache: EnergyCache) -> Any:
        # A cache from ``allocate_cache(path, ...)`` shares ``v_slice`` and ``e_particle``
        # with the path, so a cache is identified by all three of its arrays.
        key = tuple(id(a) for a in cache)
        if key == tuple(id(a) for a in self._primary[0]):
            return self._primary[1]
        hit = self._others.get(key)
        if hit is None:
            if len(self._others) >= self._KEPT:
                del self._others[next(iter(self._others))]
            hit = (cache, self.bind(cache).energy)  # holding ``cache`` keeps its ids unique
            self._others[key] = hit
        return hit[1]

    def delta(self, x_s, u_s, s, p, xp, up, species, params, cache, pair_out, work):
        return self._energy_for(cache).delta(x_s, u_s, s, p, xp, up, species, pair_out)

    def commit(self, x_s, u_s, s, p, xp, up, species, params, cache, dv, pair_out, work):
        self._energy_for(cache).commit(x_s, u_s, s, p, xp, up, species, dv, pair_out)

    def recompute(self, x, u, species, params, cache):
        return self._energy_for(cache).recompute(x, u, species)


class _Assembly(NamedTuple):
    path: Path
    state: MoveState
    contexts: dict[str, MoveContext]  # one per DOF present in the system
    plugins: tuple[Any, Any]  # (energy plugin, trial plugin), passed to ``build_engine``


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
    """Path, move state and a ``MoveContext`` per present DOF, with the C++ components. The
    cache is filled by :func:`_build_engine`."""
    path = make_path(system, grid, initial, seed=seed)
    energy_plugins_, trial_plugins = plugins = _build_plugins(system, potential, trial)
    cache = allocate_cache(path, strategy)
    energy = _CppMoveEnergy(energy_plugins_, strategy, cache)
    trial_adapter = _CppTrial(importlib.import_module("pigs._core").testing.Trial(trial_plugins))
    action_object = _cpp_action(action, grid)
    contexts = {
        dof: MoveContext(
            grid=grid,
            dof=dof_kernels(system, grid, dof),
            dof_index=index,
            action=action_object,
            energy=energy,
            trial=trial_adapter,
        )
        for dof, index in DOF_INDEX.items()
        if getattr(system, dof) is not None
    }
    state = MoveState(path.x, path.u, system.species_array(), cache, potential.params, trial.params)
    return _Assembly(path, state, contexts, plugins)


def _cpp_action(action: Action, grid: TimeGrid) -> Any:
    """The C++ action object of ``action``."""
    testing = importlib.import_module("pigs._core").testing
    if isinstance(action, PrimitiveAction):
        return testing.PrimitiveAction(grid.tau, grid.n_slices)
    if isinstance(action, ExtrapolatedAction):
        return testing.ExtrapolatedAction(
            grid.tau, grid.n_slices, action.negative_policy == "raise"
        )
    raise TypeError(f"no C++ action for {type(action).__name__}")


class CppRuntime(NamedTuple):
    """The C++ engine of a setup and what restores it."""

    engine: Any  # pigs._core.Engine
    scales: np.ndarray  # shared with the engine: set before each attempt
    potential_defaults: Any  # copies of the built params, restored by reset_path
    trial_defaults: Any


def _build_engine(
    system: System,
    grid: TimeGrid,
    potential: Potential | CustomPotential,
    trial: TrialWavefunction | CustomTrial,
    action: Action,
    schedule: MoveSchedule,
    a: _Assembly,
    strategy: CacheStrategy,
    scales: np.ndarray,
    counts: np.ndarray,
) -> CppRuntime:
    """The ``Engine`` of ``schedule`` on the assembly's path and cache, with its cache filled."""
    cpp = importlib.import_module("pigs._cpp")
    engine = cpp.build_engine(
        system, grid, potential, trial, action, schedule,
        a.path.x, a.path.u, a.state.cache, strategy, scales, counts, plugins=a.plugins,
    )  # fmt: skip
    engine.recompute()
    return CppRuntime(engine, scales, _copy_params(potential.params), _copy_params(trial.params))


class MoveSetup(NamedTuple):
    """One move on a one-move C++ ``Engine`` with everything it runs on, built without a
    ``Simulation``."""

    path: Path
    state: MoveState  # shares x, u, v_slice and e_particle with ``path``
    scratch: MoveScratch
    kernel: Callable  # (state, scratch, rng, scale, counts) -> None: one attempt
    counts: np.ndarray  # int64 counter row of length counter_width(move.n_stages)
    context: MoveContext
    move: Move
    cpp: CppRuntime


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
    """Build a one-move C++ ``Engine`` for ``system`` on a path with a filled energy cache.

    ``context`` holds the C++ components (DOF object, action, and adapters with the call
    shapes of the old Numba energy and trial kernels), so Python oracles of the moves can run
    on them. ``kernel`` sets the engine's scale and makes one attempt (its ``state``,
    ``scratch`` and ``counts`` arguments are ignored: the engine works on the path and counters
    of the setup). Parameters replaced by :func:`reset_path` are written in place (the plugins
    read them live).

    Runs ``move.validate(grid)`` first. The path starts from ``initial`` (default: one
    :func:`random_configuration` drawn with ``seed``, replicated to every slice). Run the
    kernel as ``setup.kernel(setup.state, setup.scratch, rng, scale, setup.counts)``, or
    many times with :func:`move_sampler`. :func:`reset_path` starts a new chain on the same
    engine."""
    move.validate(grid)
    if getattr(system, move.dof) is None:
        raise ValueError(f"the system has no {move.dof} DOF")
    a = _assemble(system, grid, potential, trial, action, strategy, initial, seed)
    schedule = MoveSchedule([(move, 1.0)])
    counts2d = np.zeros((1, counter_width(move.n_stages)), dtype=np.int64)
    scales = np.array([move.scale], dtype=np.float64)
    runtime = _build_engine(
        system, grid, potential, trial, action, schedule, a, strategy, scales, counts2d
    )
    engine = runtime.engine

    def kernel(state, scratch, rng, scale, counts):
        scales[0] = scale
        engine.attempt(rng, 0, 1)

    return MoveSetup(
        a.path,
        a.state,
        allocate_scratch(system, grid),
        kernel,
        counts2d[0],
        a.contexts[move.dof],
        move,
        runtime,
    )


def reset_path(
    setup: MoveSetup | ScheduleSetup,
    initial: InitialCondition | None = None,
    *,
    seed: int = 0,
    trial_params: object = None,
    potential_params: object = None,
) -> MoveSetup | ScheduleSetup:
    """Start a new chain on an existing setup without rebuilding anything.

    The path is overwritten *in place* (so samplers built for ``setup`` keep working) from
    ``initial`` and ``seed`` as in :func:`move_setup`, and the counters are zeroed.
    ``trial_params`` / ``potential_params`` (if not ``None``) replace the runtime parameters:
    they are written in place into the arrays the plugins read, after restoring the built
    values (same shapes as before, e.g. ``pigs.GaussianTrial(0.3).params`` for a
    ``GaussianTrial`` setup); the engine then recomputes the cache. Returns the setup."""
    path = setup.path
    fresh = make_path(path.system, path.grid, initial, seed=seed)
    path.x[...] = fresh.x
    path.u[...] = fresh.u
    state = setup.state
    _write_params(state.potential_params, setup.cpp.potential_defaults)
    _write_params(state.trial_params, setup.cpp.trial_defaults)
    if trial_params is not None:
        _write_params(state.trial_params, trial_params)
    if potential_params is not None:
        _write_params(state.potential_params, potential_params)
    setup.cpp.engine.recompute()
    setup.counts[...] = 0
    return setup


def move_sampler(setup: MoveSetup) -> Callable:
    """``run(rng, scale, n_samples, attempts_between, state=None) -> samples``: repeat
    ``n_samples`` times: make ``attempts_between`` attempts, then record a copy of the
    coordinates the move acts on (``x`` or ``u``). ``samples`` has shape
    ``(n_samples, M, N, width)``. Counters accumulate in ``setup.counts``; the path and cache
    keep the final state, so a second call continues the chain. ``state`` is ignored."""
    engine, scales = setup.cpp.engine, setup.cpp.scales
    coord = setup.context.dof_index

    def run(
        rng: np.random.Generator,
        scale: float,
        n_samples: int,
        attempts_between: int,
        state: MoveState | None = None,
    ):
        scales[0] = scale
        return engine.sample(rng, n_samples, attempts_between, coord, 0)

    return run


# ------------------------------------------------------------------ schedule kernels


class ScheduleSetup(NamedTuple):
    """A sweep over a :class:`MoveSchedule` on a C++ ``Engine``, without a ``Simulation``."""

    path: Path
    state: MoveState
    scratch: MoveScratch
    run_steps: Callable  # (state, scratch, rng, scales, n_steps, counts) -> None
    counts: np.ndarray  # int64, (n_moves, width), from schedule.new_stats()
    stats: tuple[MoveStats, ...]  # views of ``counts`` rows
    scales: np.ndarray  # float64 per move, initialised from move.scale; edit in place
    energy: CppEnergyKernels
    contexts: dict[str, MoveContext]
    schedule: MoveSchedule
    steps_per_sweep: int
    cpp: CppRuntime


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
    """Validate ``schedule`` against ``grid`` and ``system``, then build its C++ ``Engine`` on
    a path with a filled energy cache (path as in :func:`move_setup`). Run it as
    ``setup.run_steps(setup.state, setup.scratch, rng, setup.scales, n_steps, setup.counts)``
    or with :func:`schedule_sampler` (``run_steps`` ignores ``state``, ``scratch`` and
    ``counts``; the engine reads ``setup.scales`` and counts into ``setup.counts``)."""
    schedule.validate(grid, system)
    a = _assemble(system, grid, potential, trial, action, strategy, initial, seed)
    counts, stats = schedule.new_stats()
    scales = np.array([m.scale for m in schedule.moves], dtype=np.float64)
    runtime = _build_engine(
        system, grid, potential, trial, action, schedule, a, strategy, scales, counts
    )
    engine = runtime.engine

    def run_steps(state, scratch, rng, scales_in, n_steps, counts_in):
        scales[...] = scales_in
        engine.run_steps(rng, n_steps)

    return ScheduleSetup(
        a.path,
        a.state,
        allocate_scratch(system, grid),
        run_steps,
        counts,
        stats,
        scales,
        next(iter(a.contexts.values())).energy,
        a.contexts,
        schedule,
        schedule.resolve_steps_per_sweep(system.n_particles, grid),
        runtime,
    )


def schedule_sampler(setup: ScheduleSetup, dof: str = "translation") -> Callable:
    """``run(rng, n_samples, steps_between, state=None) -> samples``: repeat ``n_samples``
    times: run ``steps_between`` schedule steps, then record a copy of the ``dof`` coordinates
    (``x`` or ``u``), shape ``(n_samples, M, N, width)``. Counters accumulate in
    ``setup.counts`` and the chain continues across calls."""
    engine = setup.cpp.engine
    coord = DOF_INDEX[dof]

    def run(
        rng: np.random.Generator,
        n_samples: int,
        steps_between: int,
        state: MoveState | None = None,
    ):
        return engine.sample(rng, n_samples, steps_between, coord, -1)

    return run


def _copy_params(params: Any) -> Any:
    """Copy of ``params``: an array, a ``CppParams`` mapping, or a tuple of them (a sum)."""
    if isinstance(params, Mapping):
        return {k: np.array(v) for k, v in params.items()}
    if isinstance(params, tuple):
        return tuple(_copy_params(p) for p in params)
    return None if params is None else np.array(params)


def _write_params(params: Any, values: Any) -> None:
    """Write ``values`` into ``params`` in place (the state aliases the arrays); ``None``
    entries of a tuple are left alone; parameterless terms (``None``) have nothing to restore."""
    if params is None:
        return
    if isinstance(params, Mapping):
        for k, v in values.items():
            params[k][...] = v
    elif isinstance(params, tuple):
        for p, v in zip(params, values, strict=True):
            if v is not None:
                _write_params(p, v)
    else:
        params[...] = values


class SharedSimulation:
    """A ``Simulation`` built once and snapshotted right after construction.

    Wrap the build in a cached factory (``functools.cache``) so a module compiles each
    configuration once, and start every test from :meth:`fresh`, so that tests sharing the
    object do not depend on the order they run in.

    The runtime parameters (``sim.trial.params``, ``sim.potential.params``) are read live by
    the engine, and it aliases these arrays; so one build serves configurations that differ
    only in their values.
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
