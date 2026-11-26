"""Move interface and acceptance statistics.

A move is configuration (the DOF it acts on, a scale, its levels): the C++ engine
(``cpp/moves.h``) implements the attempt, and the moves' docstrings state its contract,
including the exact order of random draws. One attempt is
``move(rng, scale, counts)``:

- It changes the path coordinates and the energy cache only on acceptance; a rejected
  attempt leaves them unchanged bit for bit.
- ``rng`` is a ``numpy.random.Generator``.
- ``scale`` is the move's width multiplier (see :class:`Move`).
- ``counts`` is the move's row of ``int64`` counters, laid out as described at
  :data:`ATTEMPTS`; the engine increments it in place.

Acceptance tests draw ``u = rng.random()`` (half-open [0, 1)) and compare in
log space: ``log(u) < log_A``. A particle or slice index is drawn as
``min(int(rng.random() * n), n - 1)``.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from pigs.path import TimeGrid

#: DOF names a move may act on, and the coordinate array each one occupies
#: (0 is ``x``, 1 is ``u``).
DOF_INDEX = {"translation": 0, "rotation": 1}

#: Column layout of a move's ``int64`` counter row. ``counts[ATTEMPTS]``,
#: ``counts[ACCEPTS]``, ``counts[NEGATIVE_WEIGHTS]`` and ``counts[COARSE_DOMINATED]`` are
#: totals; for a move with
#: ``n_stages`` stages, ``counts[STAGES + k]`` counts attempts at stage ``k`` and
#: ``counts[STAGES + n_stages + k]`` acceptances at stage ``k``. A row is at least
#: :func:`counter_width` long; extra columns (in a schedule's shared array) stay zero.
ATTEMPTS = 0
ACCEPTS = 1
NEGATIVE_WEIGHTS = 2
COARSE_DOMINATED = 3
STAGES = 4


def counter_width(n_stages: int) -> int:
    """Length of the counter row of a move with ``n_stages`` per-stage counters."""
    return STAGES + 2 * n_stages


class MoveStats:
    """Acceptance statistics of one move: a view of its ``int64`` counter row.

    Parameters
    ----------
    name
        Label of the move.
    n_stages
        Number of per-stage counters (``Move.n_stages``; 0 for moves without stages).
    counts
        The counter row (``int64``, 1-D, at least ``counter_width(n_stages)`` long, layout
        at :data:`ATTEMPTS`). It is used in place, not copied, so this object always shows
        what the engine has counted. ``None`` allocates a new zero row.

    Raises
    ------
    ValueError
        If ``n_stages < 0``, or ``counts`` is not a 1-D ``int64`` array of sufficient
        length.
    """

    def __init__(self, name: str, n_stages: int = 0, counts: np.ndarray | None = None) -> None:
        if n_stages < 0:
            raise ValueError(f"n_stages must be >= 0, got {n_stages}")
        width = counter_width(n_stages)
        if counts is None:
            counts = np.zeros(width, dtype=np.int64)
        elif counts.dtype != np.int64:
            raise ValueError(f"counts must have dtype int64, got {counts.dtype}")
        elif counts.ndim != 1:
            raise ValueError(f"counts must be 1-D, got shape {counts.shape}")
        elif counts.shape[0] < width:
            raise ValueError(f"counts needs at least {width} columns, got {counts.shape[0]}")
        self.name = name
        self.n_stages = n_stages
        self.counts = counts

    @property
    def attempts(self) -> int:
        """Total attempts, as a Python ``int``."""
        return int(self.counts[ATTEMPTS])

    @property
    def accepts(self) -> int:
        """Total acceptances, as a Python ``int``."""
        return int(self.counts[ACCEPTS])

    @property
    def negative_weights(self) -> int:
        """Proposals rejected because the action weight was negative (a Python ``int``)."""
        return int(self.counts[NEGATIVE_WEIGHTS])

    @property
    def coarse_dominated(self) -> int:
        """Accepted proposals that leave a coarse-dominated block (``tau (a - c) > ln 64``)
        among the blocks they changed, as a Python ``int``. Always 0 for
        ``PrimitiveAction``; with ``ExtrapolatedAction`` any nonzero count means the action
        is invalid there (steep repulsive core), see :class:`ExtrapolatedAction`."""
        return int(self.counts[COARSE_DOMINATED])

    @property
    def stage_attempts(self) -> np.ndarray:
        """Attempts per stage, an ``int64`` view of length ``n_stages``."""
        return self.counts[STAGES : STAGES + self.n_stages]

    @property
    def stage_accepts(self) -> np.ndarray:
        """Acceptances per stage, an ``int64`` view of length ``n_stages``."""
        return self.counts[STAGES + self.n_stages : STAGES + 2 * self.n_stages]

    @property
    def acceptance(self) -> float:
        """``accepts / attempts`` (``nan`` if there were no attempts)."""
        return self.accepts / self.attempts if self.attempts else math.nan

    def to_dict(self) -> dict[str, Any]:
        """Plain data only (``str``, ``int``, ``float``, lists of ``int``), with keys
        ``name``, ``attempts``, ``accepts``, ``negative_weights``, ``coarse_dominated``,
        ``acceptance``, ``stage_attempts`` and ``stage_accepts``."""
        return {
            "name": self.name,
            "attempts": self.attempts,
            "accepts": self.accepts,
            "negative_weights": self.negative_weights,
            "coarse_dominated": self.coarse_dominated,
            "acceptance": self.acceptance,
            "stage_attempts": self.stage_attempts.tolist(),
            "stage_accepts": self.stage_accepts.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MoveStats:
        """Inverse of :meth:`to_dict` (``acceptance`` is ignored); exact for counts of any
        size that fits in ``int64``."""
        stage_attempts = [int(v) for v in data["stage_attempts"]]
        stage_accepts = [int(v) for v in data["stage_accepts"]]
        n = len(stage_attempts)
        row = [
            int(data["attempts"]),
            int(data["accepts"]),
            int(data["negative_weights"]),
            int(data["coarse_dominated"]),
        ]
        counts = np.array(row + stage_attempts + stage_accepts, dtype=np.int64)
        return cls(data["name"], n, counts)


class Move(ABC):
    """Base class for moves.

    Parameters
    ----------
    dof
        Name of the DOF this move acts on: ``"translation"`` or ``"rotation"``.
    scale
        Width multiplier (or absolute width, for rigid moves); finite and > 0. Tuned
        during :meth:`Simulation.equilibrate` with ``tune=True`` (if :attr:`tuned`) and
        frozen afterwards.
    name
        Label used in statistics; defaults to ``f"{type(self).__name__}({dof})"``.

    Raises
    ------
    ValueError
        If ``dof`` is not a DOF name in :data:`DOF_INDEX`, or ``scale`` is not finite
        and positive.
    """

    def __init__(self, dof: str, scale: float = 1.0, name: str | None = None) -> None:
        if dof not in DOF_INDEX:
            raise ValueError(f"dof must be one of {tuple(DOF_INDEX)}, got {dof!r}")
        scale = float(scale)
        if not (math.isfinite(scale) and scale > 0):
            raise ValueError(f"scale must be finite and > 0, got {scale}")
        self.dof = dof
        self.scale = scale
        self.name = f"{type(self).__name__}({dof})" if name is None else name

    #: Whether ``Simulation.equilibrate(tune=True)`` adjusts this move's scale. ``False``
    #: for moves whose scale is not a step size (:class:`~pigs.moves.Bisection`).
    tuned: bool = True

    @property
    def n_stages(self) -> int:
        """Number of per-stage counters this move records (0 if none)."""
        return 0

    def validate(self, grid: TimeGrid) -> None:  # noqa: B027 (default: no constraints)
        """Raise ``ValueError`` if the grid is incompatible with this move."""

    @abstractmethod
    def steps_hint(self, n_particles: int, grid: TimeGrid) -> float:
        """Steps of this move needed to propose every (particle, bead) about once; used
        by :class:`MoveSchedule` to choose a default ``steps_per_sweep``."""
