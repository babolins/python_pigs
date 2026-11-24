"""Error estimation for correlated Monte Carlo time series (ARCH §6.7, LR A9).

Every function takes samples along axis 0 and treats any further axes as independent
components (a multi-dimensional observable such as ``MixedEnergy``'s ``(N, 3)`` block
means): the results have shape ``samples.shape[1:]``, with extra leading axes where
stated. Inputs are converted to float64; non-finite values raise ``ValueError``.

Conventions:

- *standard error* of a mean means the estimated standard deviation of the sample mean;
- the integrated autocorrelation time is ``tau_int = 1/2 + sum_{t>=1} rho(t)``, so an
  uncorrelated series has ``tau_int = 1/2`` and the standard error of the mean of ``n``
  samples with variance ``var`` is ``sqrt(2 tau_int var / n)``.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike


def _as_samples(samples: ArrayLike, name: str, min_len: int) -> np.ndarray:
    """``samples`` as a float64 array with at least one axis and ``min_len`` rows, all
    finite; raises ``ValueError`` otherwise."""
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim == 0:
        raise ValueError(f"{name} must have at least one axis (samples along axis 0)")
    if x.shape[0] < min_len:
        raise ValueError(f"{name} needs at least {min_len} samples along axis 0, got {x.shape[0]}")
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{name} contains NaN or infinite values")
    return x


def binning_analysis(series: ArrayLike, *, min_bins: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Standard error of the mean against bin size, along axis 0 (binning analysis).

    At level ``k = 0, 1, 2, ...`` the series is cut into ``m_k = n // 2**k`` consecutive
    bins of ``2**k`` samples (bin ``j`` is the mean of samples ``j 2**k ... (j+1) 2**k - 1``;
    the trailing ``n - m_k 2**k`` samples are not used at that level), and

        errors[k] = sqrt(var(bin means, ddof=1) / m_k).

    Levels continue while ``m_k >= min_bins``. For a correlated series ``errors`` grows
    with the bin size and levels off once bins are much longer than ``tau_int``; that
    plateau is the error estimate. Level 0 is the naive (uncorrelated) error.

    Returns ``(bin_sizes, errors)``: ``bin_sizes = [1, 2, 4, ...]`` (int64, one entry per
    level) and ``errors`` of shape ``(len(bin_sizes),) + series.shape[1:]``. A constant
    component has error 0 at every level.

    Raises ``ValueError`` if ``min_bins < 2``, if the series has fewer than ``min_bins``
    samples, or if it contains non-finite values.
    """
    if min_bins < 2:
        raise ValueError(f"min_bins must be at least 2, got {min_bins}")
    x = _as_samples(series, "series", min_bins)
    n = x.shape[0]
    sizes: list[int] = []
    errors: list[np.ndarray] = []
    size = 1
    while n // size >= min_bins:
        m = n // size
        bin_means = x[: m * size].reshape(m, size, *x.shape[1:]).mean(axis=1)
        errors.append(np.sqrt(bin_means.var(axis=0, ddof=1) / m))
        sizes.append(size)
        size *= 2
    return np.array(sizes, dtype=np.int64), np.stack(errors)


def integrated_autocorrelation_time(series: ArrayLike, *, window_c: float = 5.0) -> np.ndarray:
    """Integrated autocorrelation time along axis 0, with Sokal's automatic window.

    With ``rho(t)`` the normalised autocorrelation estimated from the whole series (mean
    subtracted, divided by ``n`` rather than ``n - t``, computed with an FFT), and
    ``tau(W) = 1/2 + sum_{t=1}^{W} rho(t)``, the result is ``tau(W)`` at the smallest
    ``W >= 1`` with ``W >= window_c * tau(W)``. Such a ``W < n`` always exists. The
    estimate is reliable when the series is much longer than ``tau_int`` (Sokal suggests
    ``n > 1000 tau_int``).

    Returns an array of shape ``series.shape[1:]`` (0-d for a 1-D series); each component
    gets its own window. A constant component gives ``1/2``, so the error formula in the
    module docstring gives 0 for it.

    Raises ``ValueError`` if ``window_c <= 0``, if the series has fewer than 2 samples, or
    if it contains non-finite values.
    """
    if window_c <= 0:
        raise ValueError(f"window_c must be positive, got {window_c}")
    x = _as_samples(series, "series", 2)
    n = x.shape[0]
    d = x - x.mean(axis=0)
    spectrum = np.fft.rfft(d, n=2 * n, axis=0)  # zero padding to 2n avoids wrap-around
    acov = np.fft.irfft(spectrum.real**2 + spectrum.imag**2, n=2 * n, axis=0)[:n] / n
    constant = np.all(x == x[0], axis=0)
    # A constant component has zero variance; its rho is irrelevant (the result is 1/2).
    variance = np.where(constant, 1.0, acov[0])
    tau = 0.5 + np.cumsum(acov[1:] / variance, axis=0)  # tau(W) for W = 1 .. n-1
    lags = np.arange(1, n).reshape((n - 1,) + (1,) * (x.ndim - 1))
    window = np.argmax(lags >= window_c * tau, axis=0)  # first W satisfying the condition
    result = np.take_along_axis(tau, window[np.newaxis], axis=0)[0]
    return np.where(constant, 0.5, result)


def jackknife(
    estimator: Callable[[np.ndarray], ArrayLike],
    samples: ArrayLike,
    *,
    n_blocks: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Jackknife estimate and error of a (possibly nonlinear) ``estimator`` of the samples.

    ``estimator`` maps an array of rows of ``samples`` (shape ``(k,) + samples.shape[1:]``)
    to a scalar or array, for example ``lambda s: s[:, 0].mean() / s[:, 1].mean()``. The
    first ``n_b * b`` samples are cut into ``n_b = n_blocks`` consecutive blocks of
    ``b = n // n_b`` samples (``n_blocks=None`` means ``n_b = n``, leave one out); the
    trailing ``n % n_b`` samples are not used. With ``theta`` the estimator on all used
    samples, ``theta_i`` the estimator with block ``i`` left out, and ``theta_bar`` the
    mean of the ``theta_i``:

        estimate = n_b theta - (n_b - 1) theta_bar          (bias-corrected)
        error    = sqrt((n_b - 1) / n_b sum_i (theta_i - theta_bar)**2)

    For the sample mean this gives the sample mean and its naive standard error exactly.
    The samples should be uncorrelated (for example block means with blocks much longer
    than ``tau_int``), or ``n_blocks`` chosen so that each block is. The estimator is
    called ``n_b + 1`` times.

    Returns ``(estimate, error)``, each of the estimator's output shape.

    Raises ``ValueError`` if ``n_blocks`` is not in ``[2, n]``, if there are fewer than 2
    samples, or if the samples contain non-finite values.
    """
    x = _as_samples(samples, "samples", 2)
    n = x.shape[0]
    n_b = n if n_blocks is None else n_blocks
    if not 2 <= n_b <= n:
        raise ValueError(f"n_blocks must be in [2, {n}], got {n_blocks}")
    b = n // n_b
    used = x[: n_b * b]
    theta = np.asarray(estimator(used), dtype=np.float64)
    theta_i = np.stack(
        [
            np.asarray(
                estimator(np.concatenate((used[: i * b], used[(i + 1) * b :]))), dtype=np.float64
            )
            for i in range(n_b)
        ]
    )
    theta_bar = theta_i.mean(axis=0)
    estimate = n_b * theta - (n_b - 1) * theta_bar
    error = np.sqrt((n_b - 1) / n_b * np.sum((theta_i - theta_bar) ** 2, axis=0))
    return estimate, error


def combine_replicas(means: ArrayLike, errors: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Inverse-variance weighted combination of independent replicas, along axis 0.

    With weights ``w_r = 1 / errors_r**2``, per component:

        mean  = sum_r w_r means_r / sum_r w_r
        error = 1 / sqrt(sum_r w_r)

    A zero error is an infinite weight: where any replica has error 0, the result is the
    plain mean of the zero-error replicas, with error 0 (for example a zero-variance
    estimator with the exact trial function).

    Returns ``(mean, error)``, each of shape ``means.shape[1:]``.

    Raises ``ValueError`` if ``means`` and ``errors`` differ in shape, if there are no
    replicas, if an error is negative, or if any value is non-finite.
    """
    m = _as_samples(means, "means", 1)
    e = _as_samples(errors, "errors", 1)
    if m.shape != e.shape:
        raise ValueError(f"means and errors differ in shape: {m.shape} vs {e.shape}")
    if np.any(e < 0):
        raise ValueError("errors must not be negative")
    zero = e == 0
    n_zero = zero.sum(axis=0)
    w = 1.0 / np.where(zero, 1.0, e) ** 2  # placeholder weight 1 where e == 0, unused below
    w_sum = w.sum(axis=0)
    weighted = (w * m).sum(axis=0) / w_sum
    plain_zero = np.where(zero, m, 0.0).sum(axis=0) / np.maximum(n_zero, 1)
    has_zero = n_zero > 0
    return np.where(has_zero, plain_zero, weighted), np.where(has_zero, 0.0, 1.0 / np.sqrt(w_sum))
