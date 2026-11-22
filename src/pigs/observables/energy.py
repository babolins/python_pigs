"""Energy estimators."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from pigs.observables.base import ObservableBase

if TYPE_CHECKING:
    from pigs.path import PathView


class MixedEnergy(ObservableBase):
    """Per-particle ``(V_c, T, E_mix)``.

    ``E_mix = (E_L(R_0) + E_L(R_{M-1})) / 2`` with ``E_L = V + kinetic_local`` (mixed
    estimator at the two ends), ``V_c`` is the potential at the centre slice, and
    ``T = E_mix - V_c``. Requires the simulation's trial-function kernels (fetched in
    :meth:`bind`).
    """

    name = "energy"
    shape = (3,)

    def measure(self, view: PathView) -> np.ndarray:
        raise NotImplementedError


class CenterPotential(ObservableBase):
    """Potential energy per particle at the centre slice (or averaged over a window of
    central slices)."""

    name = "center_potential"
    shape = ()

    def __init__(self, window: int = 0) -> None:
        raise NotImplementedError

    def measure(self, view: PathView) -> np.ndarray:
        raise NotImplementedError
