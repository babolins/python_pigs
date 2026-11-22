"""Orientational observables at the centre slice."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from pigs.observables.base import ObservableBase

if TYPE_CHECKING:
    from pigs.path import PathView


class Polarization(ObservableBase):
    """Mean orientation vector ``(1/N) sum_i u_i``, shape ``(3,)``."""

    name = "polarization"
    shape = (3,)

    def measure(self, view: PathView) -> np.ndarray:
        raise NotImplementedError


class OrientationHistogram(ObservableBase):
    """Normalised histogram of ``axis . u_i`` (that is, ``cos(theta)``)."""

    name = "cos_theta"

    def __init__(self, n_bins: int = 100, axis: np.ndarray | None = None) -> None:
        raise NotImplementedError

    @property
    def bin_edges(self) -> np.ndarray:
        raise NotImplementedError

    def measure(self, view: PathView) -> np.ndarray:
        raise NotImplementedError
