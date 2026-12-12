"""Statistical analysis: ``binning_analysis``, ``integrated_autocorrelation_time``,
``jackknife``, and ``combine_replicas`` against definitions and exact AR(1) / Gaussian
references (independent replicas along an extra array axis)."""

from __future__ import annotations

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
from pigs.analysis import (
    binning_analysis,
    combine_replicas,
    integrated_autocorrelation_time,
    jackknife,
)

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


# ------------------------------------------------------------------------ jackknife

TIGHT = 1e-12


def _mean(s: np.ndarray) -> np.ndarray:
    return s.mean(axis=0)


def _ratio(s: np.ndarray) -> np.ndarray:
    return np.asarray(s[:, 0].mean() / s[:, 1].mean())


def _ratio_samples(rng, n, shape=(), mx=1.0, my=3.0, sy=0.5):
    """Independent (x, y) samples, shape (n, *shape, 2); ratio of means mx/my."""
    x = rng.normal(mx, 1.0, size=(n, *shape))
    y = rng.normal(my, sy, size=(n, *shape))
    return np.stack([x, y], axis=-1)


def _ratio_r(s: np.ndarray) -> np.ndarray:
    return s[:, :, 0].mean(axis=0) / s[:, :, 1].mean(axis=0)


def test_jackknife_mean_blocks_and_bias_correction(rng):
    x = rng.normal(2.0, 3.0, size=50)
    mean, sem = x.mean(), x.std(ddof=1) / np.sqrt(x.size)
    for n_blocks in (None, x.size):
        est, err = jackknife(_mean, x, n_blocks=n_blocks)
        assert est == pytest.approx(mean, rel=TIGHT)
        assert err == pytest.approx(sem, rel=TIGHT)
    block_means = x[:48].reshape(6, -1).mean(axis=1)  # trailing remainder dropped
    est, err = jackknife(_mean, x, n_blocks=6)
    assert est == pytest.approx(x[:48].mean(), rel=TIGHT)
    assert err == pytest.approx(np.sqrt(block_means.var(ddof=1) / 6), rel=TIGHT)
    # Bias-corrected leave-one-out estimate of xbar**2 is exact: xbar**2 - s**2 / n.
    est_sq, _ = jackknife(lambda s: s.mean(axis=0) ** 2, x[:40])
    assert est_sq == pytest.approx(x[:40].mean() ** 2 - x[:40].var(ddof=1) / 40, rel=TIGHT)


def test_jackknife_ratio_delta_method_and_calibration(rng):
    s = _ratio_samples(rng, 2000)
    x, y = s[:, 0], s[:, 1]
    r = x.mean() / y.mean()
    delta = np.sqrt(np.var(x - r * y, ddof=1) / 2000) / y.mean()
    _, err = jackknife(_ratio, s)
    assert err == pytest.approx(delta, rel=1e-4)

    reps, n = 2000, 100
    est, err_r = jackknife(_ratio_r, _ratio_samples(rng, n, (reps,)))
    assert est.shape == err_r.shape == (reps,)
    ratio = est.var(ddof=1) / np.mean(err_r**2)
    tol = z_critical(DEFAULT_ALPHA / 2) * np.sqrt(2 / (reps - 1)) + 0.03
    z = (est - 1.0 / 3.0) / err_r
    p_mean = float(2 * stats.norm.sf(abs(z.mean() / (z.std(ddof=1) / np.sqrt(reps)))))
    assert abs(ratio - 1) < tol, f"var(estimates)/mean(err^2) = {ratio:.3f}"
    assert p_mean > DEFAULT_ALPHA / 2, f"mean z = {z.mean():.3f}"


def test_jackknife_multidimensional_and_edge_cases(rng):
    s = rng.normal(size=(30, 3, 2))
    est, err = jackknife(_mean, s)
    assert est.shape == err.shape == (3, 2)
    for i in range(3):
        for j in range(2):
            e1, r1 = jackknife(_mean, s[:, i, j])
            assert est[i, j] == pytest.approx(e1, rel=TIGHT)
            assert err[i, j] == pytest.approx(r1, rel=TIGHT)
    est0, err0 = jackknife(lambda a: np.asarray(a.mean()), s)
    assert np.shape(est0) == () and np.shape(err0) == ()

    v = rng.normal(size=10)
    for bad in (1, 0, 11):
        with pytest.raises(ValueError):
            jackknife(_mean, v, n_blocks=bad)
    with pytest.raises(ValueError):
        jackknife(_mean, v[:1])
    with pytest.raises(ValueError):
        jackknife(_mean, np.float64(1.0))
    for value in (np.nan, np.inf, -np.inf):
        bad_v = v.copy()
        bad_v[3] = value
        with pytest.raises(ValueError):
            jackknife(_mean, bad_v)
    est_c, err_c = jackknife(_mean, np.full(8, 0.5))
    assert est_c == 0.5 and err_c == 0.0
    est2, err2 = jackknife(_mean, v, n_blocks=2)
    halves = np.array([v[:5].mean(), v[5:].mean()])
    assert est2 == pytest.approx(v.mean(), rel=TIGHT)
    assert err2 == pytest.approx(np.sqrt(halves.var(ddof=1) / 2), rel=TIGHT)


# ------------------------------------------------------------------- combine_replicas


def test_combine_replicas_exact_and_calibrated(rng):
    # Errors 1, 2, 4 -> weights 16:4:1 (sum 21/16): mean = 76/7, error = 4/sqrt(21).
    mean, err = combine_replicas([10.0, 12.0, 20.0], [1.0, 2.0, 4.0])
    assert mean == pytest.approx(76 / 7, rel=TIGHT)
    assert err == pytest.approx(4 / np.sqrt(21), rel=TIGHT)

    mu = 0.7
    sigma = np.array([0.1, 0.5, 1.0, 2.0, 0.2, 3.0])
    reps, k_trials = len(sigma), 4000
    err_in = np.broadcast_to(sigma[:, None], (reps, k_trials))
    means = rng.normal(mu, err_in)
    mean, err = combine_replicas(means, err_in)
    assert err == pytest.approx(1 / np.sqrt(np.sum(sigma**-2)), rel=TIGHT)
    z = (mean - mu) / err
    zc = z_critical(DEFAULT_ALPHA / 3)
    tol_var = zc * np.sqrt(2 / (k_trials - 1))
    assert abs(z[0]) < zc and abs(z.mean()) < zc / np.sqrt(k_trials)
    assert abs(z.var(ddof=1) - 1) < tol_var
    z_naive = (means.mean(axis=0) - mu) / err
    assert abs(z_naive.var(ddof=1) - 1) > 10 * tol_var


def test_combine_replicas_zero_errors_and_invalid_inputs():
    mean, err = combine_replicas([2.5, 2.5, 2.5], [0.0, 0.0, 0.0])
    assert mean == 2.5 and err == 0.0
    mean, err = combine_replicas([5.0, 100.0], [0.0, 2.0])
    assert mean == pytest.approx(5.0, rel=TIGHT) and err == 0.0
    mean, err = combine_replicas([1.0, 3.0, 100.0], [0.0, 0.0, 2.0])
    assert mean == pytest.approx(2.0, rel=TIGHT) and err == 0.0
    means = np.array([[1.0, 10.0], [3.0, 14.0], [100.0, 12.0]])
    errors = np.array([[0.0, 1.0], [0.0, 1.0], [2.0, 1.0]])
    mean, err = combine_replicas(means, errors)
    assert mean[0] == pytest.approx(2.0, rel=TIGHT) and err[0] == 0.0
    assert mean[1] == pytest.approx(12.0, rel=TIGHT)
    assert err[1] == pytest.approx(1 / np.sqrt(3), rel=TIGHT)

    for m_in, e_in in [
        (np.ones(3), np.ones(4)),
        (np.ones((3, 2)), np.ones(3)),
        (np.empty(0), np.empty(0)),
        ([1.0, 2.0], [1.0, -0.5]),
        ([1.0, np.nan], [1.0, 1.0]),
        ([1.0, np.inf], [1.0, 1.0]),
        ([1.0, 2.0], [1.0, np.nan]),
        ([1.0, 2.0], [1.0, -np.inf]),
    ]:
        with pytest.raises(ValueError):
            combine_replicas(m_in, e_in)
