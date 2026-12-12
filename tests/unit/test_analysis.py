"""``binning_analysis`` and ``integrated_autocorrelation_time`` against definitions and exact AR(1)
results (independent replicas are the columns of one array)."""

import numpy as np
import pytest
from scipy import stats

from helpers.reference import (
    ar1_binning_expectation,
    ar1_mean_variance,
    ar1_series,
    ar1_tau_int,
)
from helpers.stats import DEFAULT_ALPHA, holm, z_critical
from pigs.analysis import binning_analysis, integrated_autocorrelation_time

pytestmark = pytest.mark.filterwarnings("error")


# ------------------------------------------------------------- binning_analysis


def _binning_direct(x: np.ndarray, k: int) -> float:
    """Level-k error from the definition in the docstring, one bin at a time."""
    size = 2**k
    m = len(x) // size
    means = np.array([np.mean(x[j * size : (j + 1) * size]) for j in range(m)])
    return float(np.sqrt(np.sum((means - means.mean()) ** 2) / (m - 1) / m))


def test_binning_exact_small_series():
    """n = 11, min_bins = 2: levels 0, 1, 2 with 11, 5, 2 bins; trailing samples dropped."""
    x = np.array([1.0, 4.0, 2.0, 8.0, 5.0, 7.0, 3.0, 9.0, 6.0, 0.5, 10.0])
    sizes, errors = binning_analysis(x, min_bins=2)
    assert sizes.dtype == np.int64
    np.testing.assert_array_equal(sizes, [1, 2, 4])
    assert errors.shape == (3,)
    for k in range(3):
        np.testing.assert_allclose(errors[k], _binning_direct(x, k), rtol=1e-12)
    # Level 1 drops x[10]; level 2 drops x[8:11]: changing them must not change the result.
    y = x.copy()
    y[10] = -100.0
    y[8:] = [50.0, -7.0, 3.0]
    _, errors_y = binning_analysis(y, min_bins=2)
    np.testing.assert_allclose(errors_y[2], errors[2], rtol=1e-12)
    # Level 0 uses all samples, so it must change.
    assert errors_y[0] != errors[0]


def test_binning_levels_stop_at_min_bins():
    x = np.arange(10.0) ** 2
    for min_bins, sizes in [(2, [1, 2, 4]), (3, [1, 2]), (10, [1])]:
        np.testing.assert_array_equal(binning_analysis(x, min_bins=min_bins)[0], sizes)


_AR1_N = 16384
_AR1_R = 200
_AR1_RHO = 0.9


@pytest.fixture(scope="module")
def ar1_binning():
    """One binning call on R independent AR(1) replicas (columns)."""
    rng = np.random.default_rng(20240901)
    x = ar1_series(rng, _AR1_N, _AR1_RHO, size=(_AR1_R,))
    sizes, errors = binning_analysis(x, min_bins=16)
    return sizes, errors


def test_binning_ar1_expectation_matches_exact(ar1_binning):
    """Replica mean of errors**2 equals the exact AR(1) expectation at every level."""
    sizes, errors = ar1_binning
    assert errors.shape == (len(sizes), _AR1_R)
    np.testing.assert_array_equal(sizes, 2 ** np.arange(len(sizes)))
    assert sizes[-1] == 1024  # 16384 // 1024 = 16 bins >= min_bins
    pvalues = []
    for k, size in enumerate(sizes):
        sq = errors[k] ** 2
        expected = ar1_binning_expectation(_AR1_N, _AR1_RHO, int(size))
        z = (sq.mean() - expected) / (sq.std(ddof=1) / np.sqrt(_AR1_R))
        pvalues.append(2 * stats.norm.sf(abs(z)))
    rejected = holm(pvalues, DEFAULT_ALPHA)
    assert not rejected.any(), f"levels {np.flatnonzero(rejected)}: p = {pvalues}"


def test_binning_ar1_plateau_at_exact_error(ar1_binning):
    """Bins >= 20 tau_int reach the exact standard error (within z_critical standard errors
    plus the known bias of the estimator, < 5%); level 0 is far below it."""
    sizes, errors = ar1_binning
    exact = ar1_mean_variance(_AR1_N, _AR1_RHO)
    tau = ar1_tau_int(_AR1_RHO)
    plateau = np.flatnonzero(sizes >= 20 * tau)
    assert len(plateau) >= 2  # bin sizes 256, 512, 1024
    zc = z_critical(DEFAULT_ALPHA / len(plateau))
    for k in plateau:
        bias = ar1_binning_expectation(_AR1_N, _AR1_RHO, int(sizes[k])) / exact - 1.0
        assert abs(bias) < 0.05
        sq = errors[k] ** 2
        se = sq.std(ddof=1) / np.sqrt(_AR1_R)
        assert abs(sq.mean() - exact) < zc * se + abs(bias) * exact
    # Positive control: without binning the variance is low by 2 tau_int = 19, so a
    # no-op "binning" would fail here. Factor 5 is a very conservative margin.
    assert np.mean(errors[0] ** 2) < exact / 5.0
    # The error grows monotonically through the correlated region (on the replica mean).
    mean_sq = np.mean(errors**2, axis=1)
    assert np.all(np.diff(mean_sq[:6]) > 0)


def test_binning_multidimensional_matches_1d():
    """(n, 3, 2) input: each component equals a separate 1-D call."""
    rng = np.random.default_rng(7)
    x = rng.standard_normal((200, 3, 2)).cumsum(axis=0) * 0.1 + rng.standard_normal((200, 3, 2))
    sizes, errors = binning_analysis(x, min_bins=8)
    assert errors.shape == (len(sizes), 3, 2)
    for i in range(3):
        for j in range(2):
            sizes_1d, errors_1d = binning_analysis(x[:, i, j], min_bins=8)
            np.testing.assert_array_equal(sizes_1d, sizes)
            np.testing.assert_allclose(errors[:, i, j], errors_1d, rtol=1e-12)


def test_binning_constant_series_has_zero_error():
    """Constant series: error exactly 0 at every level (no divide-by-zero warnings, which
    the module-level filter turns into failures). 2.5 is exactly summable in floating point."""
    sizes, errors = binning_analysis(np.full(64, 2.5), min_bins=4)
    assert len(sizes) == 5
    np.testing.assert_array_equal(errors, 0.0)
    _, errors = binning_analysis(np.full((64, 2), 2.5), min_bins=4)
    np.testing.assert_array_equal(errors, 0.0)


def test_binning_rejects_invalid_input():
    for kwargs in ({"min_bins": 1}, {"min_bins": 200}, {}):  # too few bins; default is 32
        with pytest.raises(ValueError):
            binning_analysis(np.arange(100.0 if kwargs else 10.0), **kwargs)
    x = np.arange(64.0)
    x[17] = np.nan
    with pytest.raises(ValueError):
        binning_analysis(x, min_bins=4)
    with pytest.raises(ValueError):
        binning_analysis(np.float64(1.0), min_bins=2)


# ------------------------------------------------ integrated_autocorrelation_time


def _tau_brute(x: np.ndarray, window_c: float) -> float:
    """O(n^2) reference straight from the docstring."""
    n = len(x)
    d = x - x.mean()
    c = np.array([sum(d[i] * d[i + t] for i in range(n - t)) / n for t in range(n)])
    rho = c / c[0]
    tau = 0.5
    for w in range(1, n):
        tau += rho[w]
        if w >= window_c * tau:
            return float(tau)
    raise AssertionError("no window found")


def test_tau_matches_brute_force():
    rng = np.random.default_rng(11)
    for n, rho in [(40, 0.0), (60, 0.5), (90, 0.8)]:
        x = ar1_series(rng, n, rho) + 3.0  # non-zero mean checks mean subtraction
        for window_c in (1.0, 5.0):
            result = integrated_autocorrelation_time(x, window_c=window_c)
            np.testing.assert_allclose(result, _tau_brute(x, window_c), rtol=1e-12)


def test_tau_ar1_matches_exact():
    """Replica mean of tau estimates equals tau_int(rho) for rho = 0, 0.5, 0.9 (z-test on
    the replica scatter, Holm over the three)."""
    n, reps = 20000, 100
    rng = np.random.default_rng(31)
    rhos = [0.0, 0.5, 0.9]
    pvalues = []
    means = []
    for rho in rhos:
        x = ar1_series(rng, n, rho, size=(reps,))
        tau = integrated_autocorrelation_time(x)
        assert tau.shape == (reps,)
        se = tau.std(ddof=1) / np.sqrt(reps)
        z = (tau.mean() - ar1_tau_int(rho)) / se
        pvalues.append(2 * stats.norm.sf(abs(z)))
        means.append(tau.mean())
    rejected = holm(pvalues, DEFAULT_ALPHA)
    assert not rejected.any(), f"rho {np.array(rhos)[rejected]}: p = {pvalues}"
    # Positive control: an uncorrelated series gives 1/2, not 1 (the 1 + 2 sum convention);
    # the 0.05 margin is far beyond the ~0.005 statistical error of the replica mean.
    assert abs(means[0] - 0.5) < 0.05


def test_tau_per_component_window_shapes_and_constant_series():
    rng = np.random.default_rng(5)
    white, slow = ar1_series(rng, 4000, 0.0), ar1_series(rng, 4000, 0.95)
    tau = integrated_autocorrelation_time(np.stack([white, slow], axis=1))
    assert tau.shape == (2,)  # series.shape[1:]
    np.testing.assert_allclose(tau[0], integrated_autocorrelation_time(white), rtol=1e-12)
    np.testing.assert_allclose(tau[1], integrated_autocorrelation_time(slow), rtol=1e-12)
    assert tau[1] > 10 * tau[0]  # each component has its own window
    # a constant series gives exactly 1/2 and no warning, alone or next to a varying one
    np.testing.assert_array_equal(integrated_autocorrelation_time(np.full(30, 2.5)), 0.5)
    mixed = integrated_autocorrelation_time(np.stack([np.full(4000, 2.5), white], axis=1))
    assert mixed[0] == 0.5
    np.testing.assert_allclose(mixed[1], tau[0], rtol=1e-12)


def test_tau_rejects_invalid_input():
    bad_nan = np.arange(20.0)
    bad_nan[4] = np.inf
    for series, kwargs in [
        (np.arange(20.0), {"window_c": 0.0}),
        (np.arange(20.0), {"window_c": -1.0}),
        (np.array([1.0]), {}),
        (bad_nan, {}),
        (np.float64(1.0), {}),
    ]:
        with pytest.raises(ValueError):
            integrated_autocorrelation_time(series, **kwargs)
    # Minimum length n = 2 succeeds and matches the brute-force formula.
    tiny = np.array([1.0, 3.0])
    np.testing.assert_allclose(integrated_autocorrelation_time(tiny), _tau_brute(tiny, 5.0))
