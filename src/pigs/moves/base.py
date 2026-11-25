"""Move interface and acceptance statistics.

A move factory combines one DOF's kernels with the action, energy and trial kernels into
a single compiled move function::

    move(state, scratch, rng, scale, counts) -> None

- ``state`` is a :class:`MoveState`: the path coordinates, the energy cache and the
  runtime parameters. The move changes ``state.x``/``state.u`` and the cache only through
  the energy kernel ``commit``, and only on acceptance; a rejected attempt leaves them
  unchanged bit for bit.
- ``scratch`` is a :class:`MoveScratch`, owned by the caller and shared by every move of
  a schedule (they run one after another), so no move allocates.
- ``rng`` is a ``numpy.random.Generator``.
- ``scale`` is the move's width multiplier (see :class:`Move`).
- ``counts`` is the move's row of ``int64`` counters, laid out as described at
  :data:`ATTEMPTS`; the kernel increments it in place.

Acceptance tests draw ``u = rng.random()`` (half-open [0, 1)) and compare in
log space: ``log(u) < log_A``.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from numba import njit

if TYPE_CHECKING:
    from pigs.action.base import ActionKernels
    from pigs.dof.base import DOFKernels
    from pigs.path import TimeGrid
    from pigs.potentials.kernels import EnergyCache, EnergyKernels
    from pigs.system import System
    from pigs.trial.kernels import TrialKernels

#: DOF names a move may act on, and the coordinate array each one occupies
#: (``MoveContext.dof_index``: 0 is ``x``, 1 is ``u``).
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


@njit(nogil=True)
def random_index(rng: Any, n: int) -> int:
    """Uniform integer in ``0..n-1`` from one ``rng.random()``. Compiled (``@njit``).

    Inside Numba, ``rng.integers`` makes a heap allocation on every call, which the move
    kernels must not do; this does not. (The ``min`` guards against rounding up to ``n``.)
    """
    return min(int(rng.random() * n), n - 1)


def counter_width(n_stages: int) -> int:
    """Length of the counter row of a move with ``n_stages`` per-stage counters."""
    return STAGES + 2 * n_stages


class MoveState(NamedTuple):
    """The mutable path state and runtime parameters a move kernel works on."""

    #: ``(M, N, d)`` positions (the ``Path``'s array).
    x: np.ndarray
    #: ``(M, N, 3)`` orientations, trailing dimension 0 if absent (the ``Path``'s array).
    u: np.ndarray
    #: ``(N,)`` int64 species labels.
    species: np.ndarray
    #: Energy cache of the path (shares ``v_slice`` and ``e_particle`` with the ``Path``).
    cache: EnergyCache
    #: ``Potential.params`` (``None``, a float64 array, or a tuple of arrays).
    potential_params: Any
    #: ``TrialWavefunction.params`` (``None``, a float64 array, or a tuple of arrays).
    trial_params: Any


class MoveScratch(NamedTuple):
    """Caller-owned scratch arrays for move kernels (float64). Contents on entry are
    arbitrary; kernels may overwrite every entry."""

    #: ``(M,)``: proposed slice energies for the action kernels.
    v_new: np.ndarray
    #: ``(N,)``: the new pair terms that ``delta`` hands to ``commit``.
    pair_out: np.ndarray
    #: ``(d,)``: displacement scratch for the energy and trial kernels.
    work: np.ndarray
    #: ``(d,)``: a proposed position.
    x_new: np.ndarray
    #: ``(3,)`` (or ``(0,)`` without rotation): a proposed orientation.
    u_new: np.ndarray
    # Moves that change several slices of one particle (bisection, rigid) keep one entry
    # per slice, indexed by the slice itself, because ``commit`` needs the ``dv`` and
    # ``pair_out`` of its own ``delta``.
    #: ``(M, d)``: proposed positions of the moved particle, row ``s`` for slice ``s``.
    x_path: np.ndarray
    #: ``(M, 3)`` (or ``(M, 0)``): proposed orientations of the moved particle.
    u_path: np.ndarray
    #: ``(M, N)``: row ``s`` is the ``pair_out`` of the ``delta`` call at slice ``s``.
    pair_rows: np.ndarray
    #: ``(M,)``: ``dv[s]`` is the ΔV returned by ``delta`` at slice ``s``.
    dv: np.ndarray
    #: ``(rigid_transform_size,)`` of the translation DOF (``(0,)`` if absent).
    x_transform: np.ndarray
    #: ``(rigid_transform_size,)`` of the rotation DOF (``(0,)`` if absent).
    u_transform: np.ndarray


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
    """Everything a move factory needs to build its kernel."""

    grid: TimeGrid
    dof: DOFKernels
    dof_index: int  # which coordinate array the DOF occupies (0 = x, 1 = u), DOF_INDEX
    action: ActionKernels
    energy: EnergyKernels
    trial: TrialKernels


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
        what the compiled kernels have counted. ``None`` allocates a new zero row.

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
    def build_kernel(self, context: MoveContext) -> Callable:
        """Compile and return this move's kernel (signature in the module docstring)."""

    @abstractmethod
    def steps_hint(self, n_particles: int, grid: TimeGrid) -> float:
        """Steps of this move needed to propose every (particle, bead) about once; used
        by :class:`MoveSchedule` to choose a default ``steps_per_sweep``."""
