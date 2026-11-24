"""Assembly of a simulation's kernels from its validated inputs (ARCHITECTURE.md §5.2).

:class:`~pigs.simulation.Simulation` calls :func:`check_initial_path` and
:func:`warn_bridge_width` before anything is compiled, then :func:`assemble`.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from numba import njit

from pigs.boundary import Boundary, OpenBoundary
from pigs.moves.base import DOF_INDEX, MoveContext
from pigs.moves.bisection import Bisection
from pigs.potentials.kernels import (
    CacheStrategy,
    EnergyCache,
    EnergyKernels,
    allocate_cache,
    make_energy_kernels,
)
from pigs.trial.kernels import TrialKernels, make_trial_kernels

if TYPE_CHECKING:
    from pigs.action.base import Action
    from pigs.moves.schedule import MoveSchedule
    from pigs.path import Path, TimeGrid
    from pigs.potentials.base import CustomPotential, Potential
    from pigs.system import System
    from pigs.trial.base import CustomTrial, TrialWavefunction


class Assembly(NamedTuple):
    """The compiled pieces a simulation runs on."""

    energy: EnergyKernels
    trial: TrialKernels
    #: Energy cache of the path, filled.
    cache: EnergyCache
    #: ``run_steps(state, scratch, rng, scales, n_steps, counts)`` of the schedule.
    run_steps: Callable
    #: ``(coordinate index, project_all)`` per DOF present (``DOF_INDEX``).
    projectors: tuple[tuple[int, Callable], ...]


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
    """Warn if the coarsest translation bridge is wide against a periodic box (§4.4)."""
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
) -> Assembly:
    """Build every kernel, filling the path's energy cache on the way.

    Raises
    ------
    ValueError
        If an initial slice energy is not finite (naming the slice), or the initial path
        has a negative action weight (naming the block).
    """
    boundary_kernels = boundary_of(system).build_kernels(max(system.ndim, 1))
    energy = make_energy_kernels(potential, boundary_kernels, cache)
    energy_cache = allocate_cache(path, cache)
    energy.recompute(path.x, path.u, system.species_array(), potential.params, energy_cache)
    bad = np.flatnonzero(~np.isfinite(path.v_slice))
    if bad.size:
        raise ValueError(
            f"the initial energy is not finite at slice {bad[0]} (V = {path.v_slice[bad[0]]})"
        )

    action_kernels = action.build_kernels(grid)
    v = path.v_slice
    try:
        action_kernels.log_ratio_full(v, v, 0, grid.n_slices - 1)
    except RuntimeError as err:
        # The action's message names the block; Numba keeps its parts as separate args.
        raise ValueError("initial path: " + " ".join(map(str, err.args))) from err

    trial_kernels = make_trial_kernels(trial, boundary_kernels)
    contexts: dict[str, MoveContext] = {}
    for dof, index in DOF_INDEX.items():
        dof_obj = getattr(system, dof)
        if dof_obj is not None:
            contexts[dof] = MoveContext(
                grid,
                dof_obj.build_kernels(grid, system),
                index,
                action_kernels,
                energy,
                trial_kernels,
            )
    projectors = tuple(
        (DOF_INDEX[dof], _make_projector(ctx.dof.project)) for dof, ctx in contexts.items()
    )
    return Assembly(energy, trial_kernels, energy_cache, moves.build_runner(contexts), projectors)


def _make_projector(project: Any) -> Callable:
    """A compiled loop applying ``project`` to every ``(slice, particle)`` bead."""

    @njit(nogil=True)
    def project_all(arr: np.ndarray) -> None:
        for s in range(arr.shape[0]):
            for p in range(arr.shape[1]):
                project(arr[s, p])

    return project_all
