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

from pigs.action.base import Action
from pigs.moves.schedule import MoveSchedule
from pigs.observables.base import Observable
from pigs.path import InitialCondition, PathView, TimeGrid
from pigs.potentials.base import CustomPotential, Potential
from pigs.potentials.kernels import CacheStrategy
from pigs.system import System
from pigs.trial.base import TrialWavefunction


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
    """

    def __init__(
        self,
        system: System,
        potential: Potential | CustomPotential,
        trial: TrialWavefunction,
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
        (ARCHITECTURE.md §5.2)."""
        raise NotImplementedError

    # -- driving -------------------------------------------------------------------------

    def sweep(self) -> None:
        """Run one sweep (``steps_per_sweep`` move attempts) in compiled code."""
        raise NotImplementedError

    def step(self, n: int) -> None:
        """Run ``n`` move attempts (for custom drivers)."""
        raise NotImplementedError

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
        raise NotImplementedError

    # -- inspection ----------------------------------------------------------------------

    @property
    def view(self) -> PathView:
        """Read-only view of the current path."""
        raise NotImplementedError

    @property
    def move_stats(self) -> dict[str, dict]:
        """Current acceptance statistics, by move name."""
        raise NotImplementedError

    def recompute_energies(self) -> float:
        """Recompute every cached energy from scratch; return the largest drift found."""
        raise NotImplementedError

    # -- checkpointing -------------------------------------------------------------------

    def get_state(self) -> dict[str, Any]:
        """Plain-data snapshot: path arrays, energy caches, statistics, tuned scales,
        accumulator state, RNG state and a state version (see :mod:`pigs.state`)."""
        raise NotImplementedError

    def set_state(self, state: dict[str, Any]) -> None:
        """Restore a snapshot from :meth:`get_state`; the run then continues the same
        Markov chain exactly."""
        raise NotImplementedError
