"""Assembly of a simulation's C++ engine from its validated inputs.

:class:`~pigs.simulation.Simulation` calls :func:`check_initial_path` and
:func:`warn_bridge_width` before anything is built, then :func:`assemble`.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from pigs._cpp import _action_object
from pigs.boundary import Boundary, OpenBoundary
from pigs.moves.bisection import Bisection
from pigs.potentials.kernels import CacheStrategy, EnergyCache, allocate_cache

if TYPE_CHECKING:
    from pigs.action.base import Action
    from pigs.moves.schedule import MoveSchedule
    from pigs.path import Path, TimeGrid
    from pigs.potentials.base import CustomPotential, Potential
    from pigs.system import System
    from pigs.trial.base import CustomTrial, TrialWavefunction


class Assembly(NamedTuple):
    """The pieces a simulation runs on."""

    #: The ``pigs._core.Engine`` over the path, the cache, the scales and the counts.
    engine: Any
    #: Energy cache of the path, filled.
    cache: EnergyCache


def boundary_of(system: System) -> Boundary:
    """The translation's boundary (open if there is no translation)."""
    return system.translation.boundary if system.translation else OpenBoundary()


def check_initial_path(path: Path, system: System) -> None:
    """A particle with a zero kinetic constant must have a constant worldline."""
    for arr, constants, dof in (
        (path.x, system.lam_array(), "translation (lam = 0)"),
        (path.u, system.B_array(), "rotation (B = 0)"),
    ):
        for p in np.flatnonzero(constants == 0.0):
            if arr.shape[2] and np.any(arr[:, p] != arr[0, p]):
                raise ValueError(
                    f"particle {p} has a zero kinetic constant, so its {dof} worldline "
                    "must be constant in imaginary time, but the initial path varies"
                )


def warn_bridge_width(system: System, grid: TimeGrid, moves: MoveSchedule) -> None:
    """Warn if the coarsest translation bridge is wide against a periodic box."""
    boundary = boundary_of(system)
    levels = [m.levels for m in moves.moves if isinstance(m, Bisection) and m.dof == "translation"]
    if not levels or not np.any(boundary.periodic_dims(system.ndim)):
        return
    width = np.sqrt(2 * system.ndim * system.lam_array().max() * 2 ** max(levels) * grid.tau)
    if width > boundary.min_periodic_length / 4:
        warnings.warn(
            f"the RMS width {width:.3g} of the coarsest translation bridge exceeds "
            f"L_min / 4 = {boundary.min_periodic_length / 4:.3g}: use fewer bisection "
            "levels or a larger box",
            UserWarning,
            stacklevel=3,  # the caller of Simulation(...)
        )


def assemble(
    system: System,
    potential: Potential | CustomPotential,
    trial: TrialWavefunction | CustomTrial,
    grid: TimeGrid,
    action: Action,
    moves: MoveSchedule,
    path: Path,
    cache: CacheStrategy,
    scales: np.ndarray,
    counts: np.ndarray,
) -> Assembly:
    """Build the C++ engine over ``path`` (and the shared ``scales`` and ``counts`` of
    ``moves``), filling the path's energy cache on the way.

    Raises
    ------
    ValueError
        If an initial slice energy is not finite (naming the slice), or the initial path
        has a negative action weight (naming the block).
    """
    from pigs._cpp import build_engine

    energy_cache = allocate_cache(path, cache)
    engine = build_engine(
        system, grid, potential, trial, action, moves, path.x, path.u, energy_cache, cache,
        scales, counts,
    )  # fmt: skip
    engine.recompute()
    bad = np.flatnonzero(~np.isfinite(path.v_slice))
    if bad.size:
        raise ValueError(
            f"the initial energy is not finite at slice {bad[0]} (V = {path.v_slice[bad[0]]})"
        )
    v = path.v_slice
    try:
        _action_object(action, grid).log_ratio_full(v, v, 0, grid.n_slices - 1)
    except RuntimeError as err:
        raise ValueError(f"initial path: {err}") from err
    return Assembly(engine, energy_cache)
