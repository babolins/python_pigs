"""Simulation driver. See ARCHITECTURE.md §7.

A ``Simulation`` owns its path, energy caches, statistics and random generator. It is
single-threaded; independent simulations may run in separate threads or processes
(compiled kernels release the GIL), but must never share a generator.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from pigs.action import ExtrapolatedAction
from pigs.action.base import Action
from pigs.boundary import OpenBoundary
from pigs.moves.base import DOF_INDEX, MoveContext, MoveState, allocate_scratch
from pigs.moves.schedule import MoveSchedule
from pigs.observables.base import Observable
from pigs.path import InitialCondition, Path, PathView, TimeGrid
from pigs.potentials.base import CustomPotential, Potential
from pigs.potentials.kernels import (
    CacheStrategy,
    EnergyKernels,
    allocate_cache,
    make_energy_kernels,
)
from pigs.rng import as_generator
from pigs.system import System
from pigs.trial.base import CustomTrial, TrialWavefunction
from pigs.trial.kernels import TrialKernels, make_trial_kernels


@dataclass(frozen=True)
class BlockResult:
    """Results of one production block. Contains plain data only; saving it is up to the
    user."""

    index: int
    n_sweeps: int
    #: Observable name -> block mean.
    means: dict[str, np.ndarray]
    #: Move name -> ``MoveStats.to_dict()`` (cumulative over production).
    move_stats: dict[str, dict]
    #: Largest energy-cache drift found by the periodic recomputation during the block.
    energy_drift: float
    wall_time: float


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
        The simulation takes ownership of it.
    initial
        Initial condition (see :data:`pigs.path.InitialCondition`).
    cache
        Energy-cache strategy (see :mod:`pigs.potentials.kernels`).
    check_interval
        Recompute all energies and renormalise orientations every this many sweeps.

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
        (ARCHITECTURE.md §5.2).

        In order: ``potential.validate(system)``, ``trial.validate(system)``,
        ``action.validate(grid)`` and ``moves.validate(grid, system)``; observable names
        must be unique. The path comes from ``initial`` (``None``: every position at the
        origin and every orientation along ``+z``) and its energy cache is filled. The
        initial slice energies must be finite, and the initial path must have a positive
        action weight in every block. Then the kernels are compiled, and ``bind`` is
        called on every observable that has it.

        Raises
        ------
        ValueError
            For any failed validation, a duplicate observable name, a non-finite initial
            energy (naming the slice) or a negative initial weight (naming the block).
        NotImplementedError
            If ``moves`` is ``None`` (the default schedule arrives in Phase 7).
        """
        potential.validate(system)
        trial.validate(system)
        action = ExtrapolatedAction() if action is None else action
        action.validate(grid)
        if moves is None:
            raise NotImplementedError("the default move schedule arrives in Phase 7")
        moves.validate(grid, system)
        names = [obs.name for obs in observables]
        if len(set(names)) != len(names):
            raise ValueError(f"observable names must be unique, got {names}")

        self.system, self.potential, self.trial, self.grid = system, potential, trial, grid
        self.action, self.schedule = action, moves
        self.rng = as_generator(rng)
        self.check_interval = check_interval
        self._observables = tuple(observables)

        translation = system.translation
        boundary = translation.boundary if translation else OpenBoundary()
        boundary_kernels = boundary.build_kernels(max(system.ndim, 1))
        if initial is None:
            self.path = Path(grid, system)
        else:
            self.path = Path.from_initial(grid, system, initial, self.rng)
        self.energy_kernels = make_energy_kernels(potential, boundary_kernels, cache)
        energy_cache = allocate_cache(self.path, cache)
        species = system.species_array()
        self.energy_kernels.recompute(
            self.path.x, self.path.u, species, potential.params, energy_cache
        )
        bad = np.flatnonzero(~np.isfinite(self.path.v_slice))
        if bad.size:
            raise ValueError(
                f"the initial energy is not finite at slice {bad[0]} "
                f"(V = {self.path.v_slice[bad[0]]})"
            )

        action_kernels = action.build_kernels(grid)
        v = self.path.v_slice
        try:
            action_kernels.delta_full(v, v, 0, grid.n_slices - 1)
        except RuntimeError as err:
            # The action's message names the block; Numba keeps its parts as separate args.
            raise ValueError("initial path: " + " ".join(map(str, err.args))) from err

        self.trial_kernels = make_trial_kernels(trial, boundary_kernels)
        contexts: dict[str, MoveContext] = {}
        for dof in DOF_INDEX:
            dof_obj = getattr(system, dof)
            if dof_obj is not None:
                contexts[dof] = MoveContext(
                    grid,
                    dof_obj.build_kernels(grid, system),
                    DOF_INDEX[dof],
                    action_kernels,
                    self.energy_kernels,
                    self.trial_kernels,
                )
        self._sweep = moves.build_sweep(contexts)
        self._counts, self._stats = moves.new_stats()
        self._scales = np.array([m.scale for m in moves.moves], dtype=np.float64)
        self.steps_per_sweep = moves.resolve_steps_per_sweep(system.n_particles, grid)
        self._state = MoveState(
            self.path.x, self.path.u, species, energy_cache, potential.params, trial.params
        )
        self._scratch = allocate_scratch(system, grid)
        self._view = self.path.view()
        for obs in self._observables:
            bind = getattr(obs, "bind", None)
            if bind is not None:
                bind(self, system, grid)

    # -- driving -------------------------------------------------------------------------

    def sweep(self) -> None:
        """Run one sweep (``steps_per_sweep`` move attempts) in compiled code."""
        self.step(self.steps_per_sweep)

    def step(self, n: int) -> None:
        """Run ``n`` move attempts (for custom drivers)."""
        self._sweep(self._state, self._scratch, self.rng, self._scales, n, self._counts)

    def equilibrate(
        self, n_sweeps: int, *, tune: bool = False, target_acceptance: float = 0.5
    ) -> None:
        """Equilibrate. With ``tune=True``, adapt each move's ``scale`` towards
        ``target_acceptance`` and freeze it at the end (adaptation is not allowed during
        production, because it breaks detailed balance)."""
        raise NotImplementedError

    def run(self, n_blocks: int, sweeps_per_block: int) -> Iterator[BlockResult]:
        """Production run: yield one :class:`BlockResult` per block."""
        raise NotImplementedError

    def measure(self) -> dict[str, np.ndarray]:
        """Evaluate every observable on the current path (one sample each)."""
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

    def recompute_energies(self) -> float:
        """Recompute every cached energy from scratch; return the largest drift found."""
        st = self._state
        return self.energy_kernels.recompute(st.x, st.u, st.species, st.potential_params, st.cache)

    # -- checkpointing -------------------------------------------------------------------

    def get_state(self) -> dict[str, Any]:
        """Plain-data snapshot: path arrays, energy caches, statistics, tuned scales,
        accumulator state, RNG state and a state version (see :mod:`pigs.state`)."""
        raise NotImplementedError

    def set_state(self, state: dict[str, Any]) -> None:
        """Restore a snapshot from :meth:`get_state`; the run then continues the same
        Markov chain exactly."""
        raise NotImplementedError
