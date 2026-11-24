"""Orientational observables at the centre slice."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from pigs._validation import as_count, need_rotation, unit_vector
from pigs.observables.base import ObservableBase

if TYPE_CHECKING:
    from pigs.path import PathView, TimeGrid
    from pigs.simulation import Simulation
    from pigs.system import System


class Polarization(ObservableBase):
    """Mean orientation vector ``(1/N) sum_i u_i`` at the centre slice, shape ``(3,)``.

    :meth:`bind` raises ``ValueError`` without a rotational DOF.
    """

    name = "polarization"
    shape = (3,)

    def bind(self, simulation: Simulation, system: System, grid: TimeGrid) -> None:
        need_rotation(system, "Polarization")

    def measure(self, view: PathView) -> np.ndarray:
        return view.center()[1].mean(axis=0)


class OrientationHistogram(ObservableBase):
    """Histogram of ``cos(theta) = axis . u_i`` over the particles at the centre slice,
    normalised as a probability density on ``[-1, 1]``: ``sum(h) * (2 / n_bins) == 1``.

    ``n_bins`` equal bins on ``[-1, 1]`` (``as_count(n_bins, "n_bins", 1)``); ``axis``
    defaults to ``+z`` and is normalised (``unit_vector``). Values are clipped to
    ``[-1, 1]`` before binning, so ``cos(theta) = 1`` falls in the last bin and ``-1`` in
    the first. ``shape == (n_bins,)``. :meth:`bind` raises ``ValueError`` without a
    rotational DOF.
    """

    name = "cos_theta"

    def __init__(self, n_bins: int = 100, axis: np.ndarray | None = None) -> None:
        self.n_bins = as_count(n_bins, "n_bins", 1)
        self.axis = unit_vector((0.0, 0.0, 1.0) if axis is None else axis, "axis")
        self.shape = (self.n_bins,)
        self._edges = np.linspace(-1.0, 1.0, self.n_bins + 1)

    @property
    def bin_edges(self) -> np.ndarray:
        """``n_bins + 1`` edges from -1 to 1 (a copy)."""
        return self._edges.copy()

    def bind(self, simulation: Simulation, system: System, grid: TimeGrid) -> None:
        need_rotation(system, "OrientationHistogram")

    def measure(self, view: PathView) -> np.ndarray:
        cos = np.clip(view.center()[1] @ self.axis, -1.0, 1.0)
        counts = np.histogram(cos, bins=self._edges)[0]
        return counts * (self.n_bins / (2.0 * cos.size))
