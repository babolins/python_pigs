"""Error estimation for correlated Monte Carlo time series."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def binning_analysis(series: np.ndarray, *, min_bins: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Standard error against bin size (successive halving), along axis 0.

    Returns ``(bin_sizes, errors)``; the plateau of ``errors`` is the error estimate.
    """
    raise NotImplementedError


def integrated_autocorrelation_time(series: np.ndarray, *, window_c: float = 5.0) -> np.ndarray:
    """Integrated autocorrelation time along axis 0, using automatic windowing (Sokal)."""
    raise NotImplementedError


def jackknife(
    estimator: Callable[[np.ndarray], np.ndarray],
    samples: np.ndarray,
    *,
    n_blocks: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Jackknife mean and error of a (possibly nonlinear) ``estimator`` of the samples."""
    raise NotImplementedError


def combine_replicas(means: np.ndarray, errors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inverse-variance weighted combination of independent replicas, along axis 0."""
    raise NotImplementedError
