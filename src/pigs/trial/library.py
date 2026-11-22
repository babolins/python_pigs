"""Built-in trial wavefunctions (all products of one-body factors)."""

from __future__ import annotations

import numpy as np

from pigs.trial.base import ProductTrial


class GaussianTrial(ProductTrial):
    """``ln phi(x) = -alpha |x|^2``."""

    def __init__(self, alpha: float) -> None:
        raise NotImplementedError


class ExponentialTrial(ProductTrial):
    """``ln phi(x) = -alpha |x|``."""

    def __init__(self, alpha: float) -> None:
        raise NotImplementedError


class FieldAlignedRotorTrial(ProductTrial):
    """``ln phi(u) = a * (axis . u)``: rotors aligned with a field along ``axis``."""

    def __init__(self, a: float, axis: np.ndarray | None = None) -> None:
        raise NotImplementedError
