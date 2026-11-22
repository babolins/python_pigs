"""Structural observables, normalised by the observable itself (legacy B13)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from pigs.observables.base import ObservableBase

if TYPE_CHECKING:
    from pigs.path import PathView


class PairCorrelation(ObservableBase):
    """Pair correlation ``g(r)`` at the centre slice (minimum-image distances), normalised
    by shell volume and density."""

    name = "g_r"

    def __init__(self, r_max: float, n_bins: int = 100, window: int = 0) -> None:
        raise NotImplementedError

    @property
    def bin_edges(self) -> np.ndarray:
        raise NotImplementedError

    def measure(self, view: PathView) -> np.ndarray:
        raise NotImplementedError


class RadialDensity(ObservableBase):
    """One-body density as a function of ``|x - center|``, normalised by shell volume."""

    name = "radial_density"

    def __init__(self, r_max: float, n_bins: int = 100, center: np.ndarray | None = None) -> None:
        raise NotImplementedError

    @property
    def bin_edges(self) -> np.ndarray:
        raise NotImplementedError

    def measure(self, view: PathView) -> np.ndarray:
        raise NotImplementedError
