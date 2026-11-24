"""Energy estimators."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pigs._validation import as_count
from pigs.observables.base import ObservableBase

if TYPE_CHECKING:
    from pigs.path import PathView, TimeGrid
    from pigs.simulation import Simulation
    from pigs.system import System


class MixedEnergy(ObservableBase):
    """Per-particle ``(V_c, T, E_mix)``.

    ``E_mix = (E_L(R_0) + E_L(R_{M-1})) / 2`` with ``E_L = V + kinetic_local`` (mixed
    estimator at the two ends), ``V_c`` is the potential at the centre slice, and
    ``T = E_mix - V_c``. ``V`` at each end and ``V_c`` come from ``view.v_slice``;
    ``kinetic_local`` comes from the simulation's trial kernels, fetched in :meth:`bind`
    together with the trial parameters, ``lam``, ``B`` and the species. All three values
    are divided by ``N``. :meth:`measure` raises ``RuntimeError`` before :meth:`bind`.
    """

    name = "energy"
    shape = (3,)

    _bound: tuple[Any, ...] | None = None

    def bind(self, simulation: Simulation, system: System, grid: TimeGrid) -> None:
        self._bound = (
            simulation.trial_kernels.kinetic_local,
            simulation.trial.params,
            system.lam_array(),
            system.B_array(),
            system.species_array(),
            system.n_particles,
            grid.center_slice,
        )

    def measure(self, view: PathView) -> np.ndarray:
        if self._bound is None:
            raise RuntimeError("MixedEnergy.measure called before bind")
        kinetic_local, params, lam, b, species, n, center = self._bound
        (x0, u0), (x1, u1) = view.ends()
        e_mix = 0.0
        for s, x, u in ((0, x0, u0), (-1, x1, u1)):
            e_mix += 0.5 * (view.v_slice[s] + kinetic_local(x, u, lam, b, species, params))
        v_c = view.v_slice[center]
        return np.array([v_c, e_mix - v_c, e_mix]) / n


class CenterPotential(ObservableBase):
    """Potential energy per particle, ``v_slice / N``, averaged over the ``2 * window + 1``
    central slices (``view.slices(window)``; ``window = 0`` is the centre slice alone).

    ``window`` goes through ``as_count(window, "window", 0)``. :meth:`bind` raises
    ``ValueError`` if ``2 * window + 1`` exceeds the number of slices; :meth:`measure`
    raises ``RuntimeError`` before :meth:`bind`.
    """

    name = "center_potential"
    shape = ()

    def __init__(self, window: int = 0) -> None:
        self.window = as_count(window, "window", 0)
        self._n: int | None = None

    def bind(self, simulation: Simulation, system: System, grid: TimeGrid) -> None:
        if 2 * self.window + 1 > grid.n_slices:
            raise ValueError(
                f"window {self.window} needs {2 * self.window + 1} slices, "
                f"the path has {grid.n_slices}"
            )
        self._n = system.n_particles

    def measure(self, view: PathView) -> np.ndarray:
        if self._n is None:
            raise RuntimeError("CenterPotential.measure called before bind")
        c = view.grid.center_slice
        w = self.window
        return np.asarray(view.v_slice[c - w : c + w + 1].mean() / self._n)
