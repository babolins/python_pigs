"""Python side of the C++ engine (``pigs._core``): builds C++ objects from pigs configuration.

Internal. ``Simulation`` runs on the ``Engine`` built by :func:`build_engine`; the other
builders give the tests the C++ components (DOFs, actions) one at a time.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

    from pigs.action.base import Action
    from pigs.dof import LinearRotor, Translation
    from pigs.moves.schedule import MoveSchedule
    from pigs.path import TimeGrid
    from pigs.potentials.base import CustomPotential, Potential
    from pigs.potentials.kernels import EnergyCache
    from pigs.system import System
    from pigs.trial.base import CustomTrial, TrialWavefunction


def dof_kernels(dof: Translation | LinearRotor, grid: TimeGrid, system: System) -> Any:
    """The C++ kernels of ``dof`` for ``grid`` and ``system`` (a ``pigs._core.testing`` object
    with the DOF's proposal, density, link and rigid-transform methods)."""
    from pigs.dof import LinearRotor, Translation

    if isinstance(dof, Translation):
        return _translation_kernels(dof, grid, system)
    if isinstance(dof, LinearRotor):
        return _rotor_kernels(dof, grid, system)
    raise TypeError(f"no C++ kernels for {type(dof).__name__}")


def _translation_kernels(dof: Translation, grid: TimeGrid, system: System) -> Any:
    """``pigs._core.testing.TranslationDOF`` for ``dof``. Raises ``ValueError`` unless
    ``ndim`` is 1, 2 or 3."""

    import numpy as np

    if dof.ndim not in (1, 2, 3):
        raise ValueError(f"the C++ translation DOF supports ndim 1, 2 or 3, not {dof.ndim}")
    lengths = dof.boundary.box_lengths(dof.ndim)
    periodic = np.isfinite(lengths)
    box = np.where(periodic, lengths, 1.0)
    tables = [np.ascontiguousarray(t, dtype=np.float64) for t in dof.tables(grid, system)]
    return importlib.import_module("pigs._core").testing.TranslationDOF(
        dof.ndim, box, periodic, *tables
    )


def _rotor_kernels(dof: LinearRotor, grid: TimeGrid, system: System) -> Any:
    """``pigs._core.testing.LinearRotorDOF`` for ``dof`` (team T3)."""

    core = importlib.import_module("pigs._core").testing

    def build_table(B: float, taus: np.ndarray, n_bins: int) -> np.ndarray:
        return core.rotor_propagator_table(B * taus, n_bins)

    t = dof.prepare_tables(grid, system.n_particles, build_table)
    return core.LinearRotorDOF(t.sigma, t.link_sigma, t.table_of, t.tables)


def _action_object(action: Action, grid: TimeGrid) -> Any:
    """``pigs._core.testing`` action object for ``action`` on ``grid``."""

    from pigs.action import ExtrapolatedAction, PrimitiveAction

    core = importlib.import_module("pigs._core").testing
    if isinstance(action, PrimitiveAction):
        return core.PrimitiveAction(grid.tau, grid.n_slices)
    if isinstance(action, ExtrapolatedAction):
        return core.ExtrapolatedAction(grid.tau, grid.n_slices, action.negative_policy == "raise")
    raise TypeError(f"no C++ action for {type(action).__name__}")


def _move_spec(move: Any) -> tuple[str, str, int]:
    """``(kind, dof, levels)`` of a move for ``Engine`` (``levels`` is 0 unless bisection)."""
    from pigs.moves.bisection import Bisection
    from pigs.moves.rigid import RigidMove
    from pigs.moves.single_bead import SingleBead

    if isinstance(move, SingleBead):
        return "single_bead", move.dof, 0
    if isinstance(move, Bisection):
        return "bisection", move.dof, move.levels
    if isinstance(move, RigidMove):
        return "rigid", move.dof, 0
    raise TypeError(
        f"the C++ engine supports SingleBead, Bisection and RigidMove, not {type(move).__name__}"
    )


def build_engine(
    system: System,
    grid: TimeGrid,
    potential: Potential | CustomPotential,
    trial: TrialWavefunction | CustomTrial,
    action: Action,
    schedule: MoveSchedule,
    x: np.ndarray,
    u: np.ndarray,
    cache: EnergyCache,
    strategy: str,
    scales: np.ndarray,
    counts: np.ndarray,
    plugins: tuple[list[Any], list[Any]] | None = None,
) -> Any:
    """A ``pigs._core.Engine`` over the path arrays ``x``, ``u`` (written in place), the energy
    ``cache`` (an :class:`~pigs.potentials.kernels.EnergyCache` from ``allocate_cache``, not yet
    filled: call ``engine.recompute()``), and the shared ``scales`` and ``counts`` of
    ``schedule`` (``counts`` from ``schedule.new_stats()``). ``plugins`` is an optional
    ``(energy_plugins, trial_plugins)`` pair of lists already built by
    :func:`pigs._plugins.energy_plugin` and :func:`~pigs._plugins.trial_plugin` (for callers
    that build an engine repeatedly over one potential and trial); by default they are built
    here.

    Raises
    ------
    TypeError
        If a move is not a ``SingleBead``, ``Bisection`` or ``RigidMove``.
    """

    from pigs._assembly import boundary_of
    from pigs._plugins import energy_plugin, trial_plugin

    core_module = importlib.import_module("pigs._core")
    core = core_module.testing
    specs = [_move_spec(move) for move in schedule.moves]
    if plugins is None:
        boundary = boundary_of(system).build_kernels(max(system.ndim, 1))
        plugins = (
            energy_plugin(potential, boundary, system.ndim),
            trial_plugin(trial, boundary, system.ndim),
        )
    energy_terms, trial_terms = plugins
    energy = core.Energy(energy_terms, strategy, cache.v_slice, cache.e_particle, cache.pair)
    dofs = {"translation": system.translation, "rotation": system.rotation}
    kernels = {
        name: None if dof is None else dof_kernels(dof, grid, system) for name, dof in dofs.items()
    }
    return core_module.Engine(
        x=x,
        u=u,
        species=system.species_array(),
        lam=system.lam_array(),
        B=system.B_array(),
        translation=kernels["translation"],
        rotation=kernels["rotation"],
        action=_action_object(action, grid),
        energy=energy,
        trial=core.Trial(trial_terms),
        moves=specs,
        weights=schedule.weights,
        scales=scales,
        counts=counts,
    )
