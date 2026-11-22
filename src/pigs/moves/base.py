"""Move interface and acceptance statistics.

A move factory combines one DOF's kernels with the action, energy and trial kernels into
a single compiled move function::

    move(path_arrays, scratch, rng, scale, stats_row) -> None

Acceptance tests draw ``u = rng.random()`` (half-open [0, 1), legacy B6) and compare in
log space: ``log(u) < log_A``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

if TYPE_CHECKING:
    from pigs.action.base import ActionKernels
    from pigs.dof.base import DOFKernels
    from pigs.path import TimeGrid
    from pigs.potentials.kernels import EnergyKernels
    from pigs.trial.kernels import TrialKernels


class MoveContext(NamedTuple):
    """Everything a move factory needs to build its kernel."""

    grid: TimeGrid
    dof: DOFKernels
    dof_index: int  # which coordinate slot the DOF occupies (0 = x, 1 = u)
    action: ActionKernels
    energy: EnergyKernels
    trial: TrialKernels


@dataclass
class MoveStats:
    """Acceptance statistics for one move. All counters are ``int64`` (legacy B4).

    Attributes
    ----------
    attempts, accepts
        Totals.
    level_attempts, level_accepts
        Per bisection level (length ``levels + 1``; level 0 is the endpoint move). Empty
        for moves without levels.
    negative_weights
        Proposals rejected because the extrapolated action weight was negative.
    """

    name: str
    attempts: int = 0
    accepts: int = 0
    level_attempts: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    level_accepts: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    negative_weights: int = 0

    @property
    def acceptance(self) -> float:
        """``accepts / attempts`` (``nan`` if there were no attempts)."""
        raise NotImplementedError

    def to_dict(self) -> dict:
        """Plain-data representation, for results and checkpoints."""
        raise NotImplementedError


class Move(ABC):
    """Base class for moves.

    Parameters
    ----------
    dof
        Name of the DOF this move acts on ("translation" or "rotation").
    scale
        Width multiplier (or absolute width, for rigid moves). Tuned during
        :meth:`Simulation.equilibrate` with ``tune=True`` and frozen afterwards.
    name
        Label used in statistics; defaults to a descriptive name.
    """

    def __init__(self, dof: str, scale: float = 1.0, name: str | None = None) -> None:
        self.dof = dof
        self.scale = scale
        self.name = name

    @property
    def n_levels(self) -> int:
        """Number of per-level counters this move records (0 if none)."""
        return 0

    def validate(self, grid: TimeGrid) -> None:  # noqa: B027 (default: no constraints)
        """Raise ``ValueError`` if the grid is incompatible with this move."""

    @abstractmethod
    def build_kernel(self, context: MoveContext) -> Callable:
        """Compile and return this move's kernel."""

    @abstractmethod
    def steps_hint(self, n_particles: int, grid: TimeGrid) -> float:
        """Steps of this move needed to propose every (particle, bead) about once; used
        by :class:`MoveSchedule` to choose a default ``steps_per_sweep``."""
