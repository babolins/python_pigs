"""Simulation driver.

A ``Simulation`` owns its path, energy caches, statistics and random generator. It is
single-threaded; independent simulations may run in separate threads or processes
(compiled kernels release the GIL), but must never share a generator.

Sweep bookkeeping: every :meth:`Simulation.sweep` (also those made by
:meth:`~Simulation.equilibrate` and :meth:`~Simulation.run`) adds one to a count of
sweeps since the last check; :meth:`~Simulation.step` does not. When the count reaches
``check_interval`` (the attribute, read at every sweep) it is reset to 0 and the
simulation projects every bead back onto its manifold (``DOFKernels.project``: wrap
positions, renormalise orientations), then recomputes every cached energy
(:meth:`~Simulation.recompute_energies`) and records the drift, the largest absolute
change of any cache entry. A drift above ``1e-10 +
1e-8 * max|v_slice|`` (the recomputed values) emits a ``RuntimeWarning`` naming its
size; the recomputation has already repaired the cache.
"""

from __future__ import annotations

import threading
import time
import warnings
import weakref
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from pigs._assembly import assemble, check_initial_path, warn_bridge_width
from pigs._validation import as_count
from pigs.accumulators import BlockAccumulator
from pigs.action import ExtrapolatedAction
from pigs.action.base import Action
from pigs.moves import Bisection
from pigs.moves.base import ACCEPTS, ATTEMPTS, COARSE_DOMINATED, MoveState, allocate_scratch
from pigs.moves.schedule import MoveSchedule, default_schedule
from pigs.observables.base import Observable
from pigs.path import InitialCondition, Path, PathView, TimeGrid
from pigs.potentials.base import CustomPotential, Potential
from pigs.potentials.kernels import CacheStrategy, EnergyKernels
from pigs.rng import as_generator
from pigs.state import STATE_VERSION, restore_rng_state, rng_state, validate_state
from pigs.system import System
from pigs.trial.base import CustomTrial, TrialWavefunction
from pigs.trial.kernels import TrialKernels

# The one deliberate piece of module-level mutable state: bit
# generators cannot be weak-referenced, but a live Simulation keeps its generator alive, so
# id(bit_generator) -> owning Simulation cannot go stale while the entry exists.
_RNG_OWNERS: weakref.WeakValueDictionary[int, Simulation] = weakref.WeakValueDictionary()
_RNG_OWNERS_LOCK = threading.Lock()

#: ``equilibrate(tune=True)`` warns about a bisection accepted less often than this (its
#: scale is not tuned; fewer levels would raise it).
BISECTION_LOW_ACCEPTANCE = 0.1


@dataclass(frozen=True)
class BlockResult:
    """Results of one production block. Contains plain data only; saving it is up to the
    user."""

    #: Number of production blocks this simulation completed before this one (it carries
    #: on across :meth:`Simulation.run` calls and is restored by ``set_state``).
    index: int
    #: Sweeps in the block (``sweeps_per_block``).
    n_sweeps: int
    #: Observable name -> block mean.
    means: dict[str, np.ndarray]
    #: Move name -> ``MoveStats.to_dict()``: a snapshot of the counters at the end of the
    #: block, cumulative since construction or the end of the last ``equilibrate``.
    move_stats: dict[str, dict]
    #: Largest energy-cache drift found by the periodic recomputation during the block
    #: (0.0 if no recomputation fell in the block).
    energy_drift: float
    #: Wall-clock seconds spent in the block.
    wall_time: float


def _leaves(params: Any) -> list[Any]:
    """The arrays (or ``None``) of a params structure, flattened."""
    if isinstance(params, tuple):
        return [leaf for p in params for leaf in _leaves(p)]
    return [params]


class Simulation:
    """A PIGS simulation.

    Parameters
    ----------
    system
        Particles and degrees of freedom.
    potential
        Potential energy.
    trial
        Trial wavefunction at the path ends.
    grid
        Imaginary-time grid.
    action
        Potential action (default :class:`~pigs.action.ExtrapolatedAction`).
    moves
        Move schedule (default :func:`~pigs.moves.default_schedule`).
    observables
        Observables measured once per production sweep.
    rng
        Generator, bit generator, seed or ``None`` (see :func:`pigs.rng.as_generator`).
        The simulation takes ownership of it. Simulations must not share a generator:
        if another live ``Simulation`` already uses the same bit generator (an identity
        check, so only sharing is detected, not equal seeds), a ``UserWarning`` is
        emitted.
    initial
        Initial condition (see :data:`pigs.path.InitialCondition`).
    cache
        Energy-cache strategy (see :mod:`pigs.potentials.kernels`).
    check_interval
        Project the path and recompute all energies every this many sweeps (>= 1; see
        the module docstring).

    Attributes
    ----------
    system, potential, trial, grid, action, rng
        As given (``action`` and ``rng`` resolved to their defaults).
    schedule : MoveSchedule
        The move schedule.
    path : Path
        The path state, with its energy cache filled.
    steps_per_sweep : int
        Move attempts per :meth:`sweep`.
    check_interval : int
        As given.
    energy_kernels : EnergyKernels
        Compiled energy kernels.
    trial_kernels : TrialKernels
        Compiled trial kernels (``MixedEnergy`` uses ``kinetic_local``).
    """

    system: System
    potential: Potential | CustomPotential
    trial: TrialWavefunction | CustomTrial
    grid: TimeGrid
    action: Action
    rng: np.random.Generator
    schedule: MoveSchedule
    path: Path
    steps_per_sweep: int
    energy_kernels: EnergyKernels
    trial_kernels: TrialKernels

    def __init__(
        self,
        system: System,
        potential: Potential | CustomPotential,
        trial: TrialWavefunction | CustomTrial,
        grid: TimeGrid,
        *,
        action: Action | None = None,
        moves: MoveSchedule | None = None,
        observables: Sequence[Observable] = (),
        rng: np.random.Generator | np.random.BitGenerator | int | None = None,
        initial: InitialCondition | None = None,
        cache: CacheStrategy = "particle",
        check_interval: int = 100,
    ) -> None:
        """Validate the inputs, build the path, then assemble and compile kernels

        In order: ``potential.validate(system)``, ``trial.validate(system)``,
        ``action.validate(grid)`` and ``moves.validate(grid, system)`` (``moves=None`` is
        :func:`~pigs.moves.default_schedule` for the system and grid); observable names
        must be unique; ``check_interval`` goes through ``as_count(..., 1)``. The path
        comes from ``initial`` (``None``: every position at the origin and every
        orientation along ``+z``). A particle with a zero kinetic constant (``lam = 0``
        or ``B = 0``, see :class:`~pigs.dof.DOFKernels`) must start from a worldline that
        is constant in imaginary time in that DOF (every slice exactly equal). Then the
        energy cache is filled; the initial slice energies must be finite, and the
        initial path must have a positive action weight in every block. Then the
        kernels are compiled, and ``bind`` is called once on every observable that has
        it.

        Warns (``UserWarning``) if the translation has a periodic dimension and the RMS
        width of the coarsest translation bridge of the schedule,
        ``sqrt(2 * d * max(lam) * 2**L * tau)`` with ``L`` the largest ``levels`` of a
        translation :class:`~pigs.moves.Bisection`, exceeds ``L_min / 4`` (the smallest
        periodic box length). No warning without such a bisection.
        Also warns if the generator is shared (see ``rng``). Every check and warning
        except those on the initial energies and weights comes before any kernel is
        built (in :func:`pigs._assembly.assemble`).

        Raises
        ------
        ValueError
            For any failed validation, a duplicate observable name, a worldline of a
            zero-kinetic particle that is not constant (naming the particle and DOF), a
            non-finite initial energy (naming the slice) or a negative initial weight
            (naming the block).
        TypeError
            If ``check_interval`` is not an integer.
        """
        potential.validate(system)
        trial.validate(system)
        action = ExtrapolatedAction() if action is None else action
        action.validate(grid)
        if moves is None:
            moves = default_schedule(system, grid)
        moves.validate(grid, system)
        names = [obs.name for obs in observables]
        if len(set(names)) != len(names):
            raise ValueError(f"observable names must be unique, got {names}")

        self.system, self.potential, self.trial, self.grid = system, potential, trial, grid
        self.action, self.schedule = action, moves
        self.rng = as_generator(rng)
        if id(self.rng.bit_generator) in _RNG_OWNERS:
            warnings.warn(
                "this random generator is shared with another live Simulation; each "
                "simulation needs its own (e.g. from pigs.spawn_rngs)",
                UserWarning,
                stacklevel=2,
            )
        self.check_interval = as_count(check_interval, "check_interval", 1)
        self._sweeps_since_check = 0
        self._blocks_done = 0
        self._block_drift = 0.0
        self._observables = tuple(observables)

        if initial is None:
            self.path = Path(grid, system)
        else:
            self.path = Path.from_initial(grid, system, initial, self.rng)
        check_initial_path(self.path, system)
        warn_bridge_width(system, grid, moves)

        self._cache_strategy = cache
        kernels = assemble(system, potential, trial, grid, action, moves, self.path, cache)
        self.energy_kernels, self.trial_kernels = kernels.energy, kernels.trial
        self._run_steps, self._projectors = kernels.run_steps, kernels.projectors
        self._counts, self._stats = moves.new_stats()
        self._scales = np.array([m.scale for m in moves.moves], dtype=np.float64)
        self.steps_per_sweep = moves.resolve_steps_per_sweep(system.n_particles, grid)
        self._state = MoveState(
            self.path.x,
            self.path.u,
            system.species_array(),
            kernels.cache,
            potential.params,
            trial.params,
        )
        self._snapshot_params()
        self._scratch = allocate_scratch(system, grid)
        self._view = self.path.view()
        for obs in self._observables:
            bind = getattr(obs, "bind", None)
            if bind is not None:
                bind(self, system, grid)
        # Registered only once construction has succeeded (a failed construction kept
        # alive by a traceback must not count as an owner); the first owner stays.
        with _RNG_OWNERS_LOCK:
            _RNG_OWNERS.setdefault(id(self.rng.bit_generator), self)

    # -- driving -------------------------------------------------------------------------

    def sweep(self) -> None:
        """Run one sweep (``steps_per_sweep`` move attempts) in compiled code, then the
        periodic check if it is due (module docstring)."""
        self.step(self.steps_per_sweep)
        self._sweeps_since_check += 1
        if self._sweeps_since_check >= self.check_interval:
            self._sweeps_since_check = 0
            self._check()

    def _check(self) -> None:
        """Project every bead onto its manifold, recompute the energy cache and record
        (and, above the tolerance, warn about) the drift found."""
        coords = (self._state.x, self._state.u)
        for index, project_all in self._projectors:
            project_all(coords[index])
        drift = self.recompute_energies()
        self._block_drift = max(self._block_drift, drift)
        scale = float(np.max(np.abs(self.path.v_slice)))
        if drift > 1e-10 + 1e-8 * scale:
            warnings.warn(
                f"energy cache drift {drift:.3g} found at the periodic check (with "
                "ExtrapolatedAction and a steep repulsive potential the usual cause is "
                "coarse-dominated blocks; see the coarse_dominated move statistic)",
                RuntimeWarning,
                stacklevel=3,
            )

    def step(self, n: int) -> None:
        """Run ``n`` move attempts (for custom drivers). Does not count as a sweep."""
        self._sync_potential_params()
        self._run_steps(self._state, self._scratch, self.rng, self._scales, n, self._counts)

    def _snapshot_params(self) -> None:
        """Remember the potential's parameter values the energy caches correspond to."""
        self._params_snapshot = [np.array(a) for a in _leaves(self._state.potential_params)]

    def _sync_potential_params(self) -> None:
        """Recompute the energy caches if the potential's params changed since they were
        computed (a sweep on stale caches would mix old and new physics)."""
        live = _leaves(self._state.potential_params)
        if any(not np.array_equal(a, b) for a, b in zip(live, self._params_snapshot, strict=True)):
            self.recompute_energies()

    def equilibrate(
        self, n_sweeps: int, *, tune: bool = False, target_acceptance: float = 0.5
    ) -> None:
        """Run ``n_sweeps`` sweeps without measuring, then zero every move counter (so
        :attr:`move_stats` and production statistics start afresh).

        With ``tune=True`` the sweeps are split into ``R = min(20, n_sweeps)`` rounds of
        consecutive sweeps, as equal as possible (the first ``n_sweeps % R`` rounds have
        one sweep more). After each round, every tuned move (``move.tuned``: all but
        :class:`~pigs.moves.Bisection`) with at least one attempt in that round updates
        its scale from its acceptance ``a`` in the round (accepted attempts / attempts)::

            scale = clip(scale * exp(a - target_acceptance), lo, hi)

        with ``lo = s0 / 100`` and ``hi = 100 * s0``, ``s0`` being the move's scale when
        ``equilibrate`` was called. A wider proposal is accepted less often for every
        move, so this moves the acceptance towards the target. The scales are then
        frozen: only another ``equilibrate(tune=True)`` changes them (adapting during
        production would break detailed balance). For every tuned move whose final scale
        is at ``lo`` with its last-round acceptance below the target, or at ``hi`` with it
        above, a ``UserWarning`` names the move, the acceptance and the bound.

        A bisection keeps its scale (its natural widths are the efficient choice; the
        move size is set by ``levels``). If its acceptance over all the sweeps of this
        call (attempts accepted at every stage) is below
        :data:`BISECTION_LOW_ACCEPTANCE`, a ``UserWarning`` names it and suggests fewer
        ``levels``.

        Raises
        ------
        ValueError
            If ``n_sweeps < 0`` (0 is allowed and only zeroes the counters), or
            ``target_acceptance`` is not strictly between 0 and 1.
        TypeError
            If ``n_sweeps`` is not an integer.
        """
        as_count(n_sweeps, "n_sweeps", 0)
        if not 0.0 < target_acceptance < 1.0:
            raise ValueError(f"target_acceptance must be in (0, 1), got {target_acceptance}")
        moves = self.schedule.moves
        tuned = np.array([m.tuned for m in moves], dtype=bool)
        s0 = self._scales.copy()
        lo, hi = s0 / 100.0, 100.0 * s0
        start = self._counts[:, [ATTEMPTS, ACCEPTS]].copy()
        # Without tuning, all sweeps form one round and nothing is updated.
        n_rounds = min(20, n_sweeps) if tune else min(1, n_sweeps)
        last = np.full(len(moves), np.nan)  # acceptance in the last round with attempts
        for r in range(n_rounds):
            before = self._counts[:, [ATTEMPTS, ACCEPTS]].copy()
            for _ in range(n_sweeps // n_rounds + (1 if r < n_sweeps % n_rounds else 0)):
                self.sweep()
            if tune:
                attempts, accepts = (self._counts[:, [ATTEMPTS, ACCEPTS]] - before).T
                seen = (attempts > 0) & tuned
                last[seen] = accepts[seen] / attempts[seen]
                self._scales[seen] = np.clip(
                    self._scales[seen] * np.exp(last[seen] - target_acceptance),
                    lo[seen],
                    hi[seen],
                )
        if tune:
            attempts, accepts = (self._counts[:, [ATTEMPTS, ACCEPTS]] - start).T
            self._warn_after_tuning(last, lo, hi, target_acceptance, attempts, accepts)
        self._counts[...] = 0

    def _warn_after_tuning(
        self,
        last: np.ndarray,
        lo: np.ndarray,
        hi: np.ndarray,
        target: float,
        attempts: np.ndarray,
        accepts: np.ndarray,
    ) -> None:
        """One ``UserWarning`` per tuned move whose scale is stuck at a bound with its
        last-round acceptance on the wrong side of the target, and per bisection whose
        acceptance during tuning was below :data:`BISECTION_LOW_ACCEPTANCE`."""
        for i, move in enumerate(self.schedule.moves):
            if not move.tuned:
                a = accepts[i] / attempts[i] if attempts[i] else np.nan
                if isinstance(move, Bisection) and a < BISECTION_LOW_ACCEPTANCE:
                    warnings.warn(
                        f"{move.name}: acceptance {a:.3f} during tuning. Use fewer levels.",
                        UserWarning,
                        stacklevel=3,  # the caller of equilibrate
                    )
                continue
            a, scale = last[i], self._scales[i]
            if scale <= lo[i] and a < target:
                bound, kind = lo[i], "lower"
            elif scale >= hi[i] and a > target:
                bound, kind = hi[i], "upper"
            else:
                continue
            warnings.warn(
                f"{move.name}: acceptance {a:.3f} (target {target}) with the scale "
                f"at its {kind} bound {bound:g}.",
                UserWarning,
                stacklevel=3,  # the caller of equilibrate
            )

    def run(self, n_blocks: int, sweeps_per_block: int) -> Iterator[BlockResult]:
        """Production run: yield one :class:`BlockResult` per block.

        The arguments are checked when ``run`` is called (``as_count``: ``n_blocks >=
        0``, ``sweeps_per_block >= 1``), not when iteration starts. Each block runs
        ``sweeps_per_block`` sweeps; after each sweep every observable is measured once
        (:meth:`measure`) and added to a :class:`~pigs.accumulators.BlockAccumulator`,
        which raises if a sample has the wrong shape. Move counters are never reset by
        ``run``. An exception from an observable propagates; the simulation stays usable
        (``run`` can be called again). ``n_blocks = 0`` yields nothing.
        """
        n_blocks = as_count(n_blocks, "n_blocks", 0)
        sweeps_per_block = as_count(sweeps_per_block, "sweeps_per_block", 1)
        return self._run(n_blocks, sweeps_per_block)

    def _run(self, n_blocks: int, sweeps_per_block: int) -> Iterator[BlockResult]:
        accumulator = BlockAccumulator(self._observables)
        for _ in range(n_blocks):
            start = time.perf_counter()
            accumulator.reset()
            self._block_drift = 0.0
            before = self._counts[:, [ACCEPTS, COARSE_DOMINATED]].copy()
            for _ in range(sweeps_per_block):
                self.sweep()
                accumulator.add(self.measure())
            self._warn_coarse_dominated(before)
            result = BlockResult(
                index=self._blocks_done,
                n_sweeps=sweeps_per_block,
                means=accumulator.means(),
                move_stats=self.move_stats,
                energy_drift=self._block_drift,
                wall_time=time.perf_counter() - start,
            )
            self._blocks_done += 1
            yield result

    def _warn_coarse_dominated(self, before: np.ndarray) -> None:
        """Warn, per move, if over the block more than 1e-3 of the accepts were
        coarse-dominated (``before``: the ACCEPTS and COARSE_DOMINATED columns at its start)."""
        used = self._counts[:, [ACCEPTS, COARSE_DOMINATED]] - before
        for move, (accepts, coarse) in zip(self.schedule.moves, used, strict=True):
            if accepts > 0 and coarse / accepts > 1e-3:
                warnings.warn(
                    f"{move.name}: {coarse / accepts:.3g} of the accepted proposals in this "
                    "block have a coarse-dominated block (ExtrapolatedAction): its coarse "
                    "term sees only block-end slices, so overlapping interior beads, e.g. "
                    "at a steep repulsive core, are accepted and results are biased. Use "
                    "PrimitiveAction or a smaller tau.",
                    RuntimeWarning,
                    stacklevel=3,
                )

    def measure(self) -> dict[str, np.ndarray]:
        """Evaluate every observable on the current path (one sample each)."""
        self._sync_potential_params()
        return {obs.name: np.asarray(obs.measure(self._view)) for obs in self._observables}

    # -- inspection ----------------------------------------------------------------------

    @property
    def view(self) -> PathView:
        """Read-only view of the current path."""
        return self._view

    @property
    def move_stats(self) -> dict[str, dict]:
        """Current acceptance statistics, by move name."""
        return {stats.name: stats.to_dict() for stats in self._stats}

    @property
    def scales(self) -> dict[str, float]:
        """Current move scales by move name (a copy). They start at each ``move.scale``
        and change only in :meth:`equilibrate` with ``tune=True``; the :class:`Move`
        objects themselves are never modified."""
        return {m.name: float(s) for m, s in zip(self.schedule.moves, self._scales, strict=True)}

    def recompute_energies(self) -> float:
        """Recompute every cached energy from scratch; return the largest drift found."""
        st = self._state
        drift = self.energy_kernels.recompute(st.x, st.u, st.species, st.potential_params, st.cache)
        self._snapshot_params()
        return drift

    # -- checkpointing -------------------------------------------------------------------

    def get_state(self) -> dict[str, Any]:
        """Plain-data snapshot, a flat dict described in :mod:`pigs.state`: copies of the
        path and energy-cache arrays, move counters and scales, the RNG state, the sweep
        count towards the next check, the number of completed blocks, the state version
        and the configuration keys used to check compatibility."""
        cache = self._state.cache
        return {
            "version": STATE_VERSION,
            "x": self.path.x.copy(),
            "u": self.path.u.copy(),
            "v_slice": cache.v_slice.copy(),
            "e_particle": cache.e_particle.copy(),
            "pair": cache.pair.copy(),
            "counts": self._counts.copy(),
            "scales": self._scales.copy(),
            "rng": rng_state(self.rng),
            "sweeps_since_check": self._sweeps_since_check,
            "blocks_done": self._blocks_done,
            **self._config(),
        }

    def _config(self) -> dict[str, Any]:
        system = self.system
        return {
            "n_particles": system.n_particles,
            "n_slices": self.grid.n_slices,
            "ndim": system.ndim,
            "orientation_width": system.orientation_width,
            "cache": self._cache_strategy,
            "moves": "|".join(m.name for m in self.schedule.moves),
            "bit_generator": type(self.rng.bit_generator).__name__,
        }

    def set_state(self, state: Mapping[str, Any]) -> None:
        """Restore a snapshot from :meth:`get_state`, as returned or as reloaded (for
        example the mapping ``np.load`` returns, whose scalars and strings are 0-d
        arrays). The simulation then continues the same
        Markov chain exactly, bit for bit, whatever it ran before. The simulation must be
        configured like the one that took the snapshot: the same physics objects and
        schedule (not checked beyond the configuration keys).

        Raises
        ------
        ValueError
            If :func:`pigs.state.validate_state` rejects ``state``, or a configuration
            key differs; the message lists every differing key with both values. Nothing
            is changed in that case.
        """
        validate_state(state)
        cache = self._state.cache
        arrays = {
            "x": self.path.x,
            "u": self.path.u,
            "v_slice": cache.v_slice,
            "e_particle": cache.e_particle,
            "pair": cache.pair,
            "counts": self._counts,
            "scales": self._scales,
        }
        problems = []
        for key, mine in self._config().items():
            theirs = state[key]
            theirs = int(theirs) if isinstance(mine, int) else str(theirs)
            if theirs != mine:
                problems.append(f"{key}: state has {theirs!r}, simulation has {mine!r}")
        for key, arr in arrays.items():
            shape = np.shape(state[key])
            if shape != arr.shape:
                problems.append(f"{key} shape: state has {shape}, simulation has {arr.shape}")
        if problems:
            raise ValueError("state does not match this simulation: " + "; ".join(problems))
        # The bit-generator type was compared above, so nothing below can fail.
        restore_rng_state(self.rng, str(state["rng"]))
        for key, arr in arrays.items():
            arr[...] = state[key]
        self._snapshot_params()  # the restored caches correspond to the current params
        self._sweeps_since_check = int(state["sweeps_since_check"])
        self._blocks_done = int(state["blocks_done"])
