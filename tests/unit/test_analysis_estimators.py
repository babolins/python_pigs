"""Tests for ``jackknife`` and ``combine_replicas`` (IMPLEMENTATION_PLAN step 9.1).

Statistical assertions follow §0.2: fixed seeds, alpha = 1e-4 per family (Holm across the
assertions of one test), and independent replicas along an extra array axis so that many
replicas cost one vectorised estimator call.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from helpers.stats import DEFAULT_ALPHA, z_critical
from pigs.analysis import combine_replicas, jackknife

pytestmark = pytest.mark.filterwarnings("error")

TIGHT = 1e-12


# algebraic identities, only rounding error


def _mean(s: np.ndarray) -> np.ndarray:
    return s.mean(axis=0)


def _ratio(s: np.ndarray) -> np.ndarray:
    return np.asarray(s[:, 0].mean() / s[:, 1].mean())


def _two_sided_p(z: float) -> float:
    return float(2 * stats.norm.sf(abs(z)))


# ------------------------------------------------------------------------ jackknife


def test_jackknife_mean_is_sample_mean_and_naive_error(rng):
    x = rng.normal(2.0, 3.0, size=50)
    mean, sem = x.mean(), x.std(ddof=1) / np.sqrt(x.size)
    for n_blocks in (None, x.size):
        est, err = jackknife(_mean, x, n_blocks=n_blocks)
        assert est == pytest.approx(mean, rel=TIGHT)
        assert err == pytest.approx(sem, rel=TIGHT)


def test_jackknife_mean_with_blocks_uses_block_means(rng):
    x = rng.normal(-1.0, 2.0, size=60)
    nb = 6
    block_means = x.reshape(nb, -1).mean(axis=1)
    est, err = jackknife(_mean, x, n_blocks=nb)
    assert est == pytest.approx(x.mean(), rel=TIGHT)
    assert err == pytest.approx(np.sqrt(block_means.var(ddof=1) / nb), rel=TIGHT)


def test_jackknife_bias_correction_of_squared_mean_is_exact(rng):
    # For theta = xbar**2 with leave-one-out, the bias-corrected estimate is
    # xbar**2 - s**2/n exactly (s**2 with ddof=1): the plain estimate is biased by +sigma^2/n.
    x = rng.normal(1.5, 2.0, size=40)
    est, _ = jackknife(lambda s: s.mean(axis=0) ** 2, x)
    assert est == pytest.approx(x.mean() ** 2 - x.var(ddof=1) / x.size, rel=TIGHT)


def _ratio_samples(rng, n, shape=(), mx=1.0, my=3.0, sy=0.5):
    """Independent (x, y) samples, shape (n, *shape, 2); ratio of means mx/my."""
    x = rng.normal(mx, 1.0, size=(n, *shape))
    y = rng.normal(my, sy, size=(n, *shape))
    return np.stack([x, y], axis=-1)


def _ratio_r(s: np.ndarray) -> np.ndarray:
    """Ratio of means, vectorised over independent replicas along axis 1."""
    return s[:, :, 0].mean(axis=0) / s[:, :, 1].mean(axis=0)


def test_jackknife_ratio_error_matches_delta_method(rng):
    n = 2000
    s = _ratio_samples(rng, n)
    x, y = s[:, 0], s[:, 1]
    r = x.mean() / y.mean()
    delta = np.sqrt(np.var(x - r * y, ddof=1) / n) / y.mean()
    _, err = jackknife(_ratio, s)
    # Both are computed from the same sample and differ only at higher order in 1/n
    # (observed ~1e-6 relative at n = 2000 over several seeds). 1e-4 leaves a wide margin
    # yet catches any wrong normalisation (n vs n-1 changes the error by ~5e-4).
    assert err == pytest.approx(delta, rel=1e-4)


def test_jackknife_ratio_error_is_calibrated(rng):
    R, n = 2000, 100
    est, err = jackknife(_ratio_r, _ratio_samples(rng, n, (R,)))
    assert est.shape == err.shape == (R,)
    # Variance of the R estimates over the mean squared error: a sample variance of R
    # roughly-normal values has relative sd sqrt(2/(R-1)). The estimates are slightly
    # non-normal (kurtosis from y in the denominator) and the jackknife variance has an
    # O(1/n) bias; a flat 3% slack absorbs both.
    ratio = est.var(ddof=1) / np.mean(err**2)
    tol = z_critical(DEFAULT_ALPHA / 2) * np.sqrt(2 / (R - 1)) + 0.03
    z = (est - 1.0 / 3.0) / err
    p_mean = _two_sided_p(z.mean() / (z.std(ddof=1) / np.sqrt(R)))
    assert abs(ratio - 1) < tol, f"var(estimates)/mean(err^2) = {ratio:.3f}"
    assert p_mean > DEFAULT_ALPHA / 2, f"mean z = {z.mean():.3f}"  # Bonferroni over 2


def test_jackknife_bias_correction_improves_ratio(rng):
    # Small n and noisy y: the plain ratio of means has bias ~ r var(ybar)/ybar^2 > 0.
    R, n = 20_000, 10
    s = _ratio_samples(rng, n, (R,), mx=1.0, my=2.0, sy=1.0)
    plain = s[:, :, 0].mean(axis=0) / s[:, :, 1].mean(axis=0) - 0.5
    corrected = jackknife(_ratio_r, s)[0] - 0.5
    bias_p = plain.mean()
    # Paired differences share the sampling noise, so this is much sharper than comparing
    # two independent means.
    paired = plain - corrected
    se_p = plain.std(ddof=1) / np.sqrt(R)
    se_d = paired.std(ddof=1) / np.sqrt(R)
    # (1) the plain ratio is detectably biased (positive control); (2) the correction
    # reduces the absolute bias: |bias_p| - |bias_c| > 0, one-sided. Bonferroni over both.
    z1 = bias_p / se_p
    z2 = (abs(bias_p) - abs(corrected.mean())) / se_d
    zc = z_critical(DEFAULT_ALPHA)  # one-sided alpha/2 each, two tests
    assert z1 > zc, f"plain bias not detectable: z = {z1:.2f}"
    assert z2 > zc, f"correction did not reduce bias: z = {z2:.2f}"


def test_jackknife_multidimensional_samples(rng):
    s = rng.normal(size=(30, 3, 2))
    est, err = jackknife(_mean, s)
    assert est.shape == err.shape == (3, 2)
    for i in range(3):
        for j in range(2):
            e1, r1 = jackknife(_mean, s[:, i, j])
            assert est[i, j] == pytest.approx(e1, rel=TIGHT)
            assert err[i, j] == pytest.approx(r1, rel=TIGHT)
    est, err = jackknife(lambda a: np.asarray(a.mean()), s)
    assert np.shape(est) == () and np.shape(err) == ()


def test_jackknife_remainder_is_dropped(rng):
    s = _ratio_samples(rng, 10)
    est, err = jackknife(_ratio, s, n_blocks=3)
    est9, err9 = jackknife(_ratio, s[:9], n_blocks=3)
    assert est == pytest.approx(est9, rel=TIGHT)
    assert err == pytest.approx(err9, rel=TIGHT)


@pytest.mark.parametrize("n_blocks", [None, 5, 3])
def test_jackknife_calls_estimator_n_blocks_plus_one_times(rng, n_blocks):
    n = 15
    s = rng.normal(size=(n, 4))
    shapes = []

    def est(a):
        shapes.append(a.shape)
        return a.mean(axis=0)

    jackknife(est, s, n_blocks=n_blocks)
    nb = n if n_blocks is None else n_blocks
    b = n // nb
    assert len(shapes) == nb + 1
    assert (nb * b, 4) in shapes
    assert shapes.count(((nb - 1) * b, 4)) == nb


def test_jackknife_edge_cases(rng):
    s = rng.normal(size=10)
    for bad in (1, 0, 11):
        with pytest.raises(ValueError):
            jackknife(_mean, s, n_blocks=bad)
    with pytest.raises(ValueError):
        jackknife(_mean, s[:1])
    with pytest.raises(ValueError):
        jackknife(_mean, np.float64(1.0))
    for value in (np.nan, np.inf, -np.inf):
        bad_s = s.copy()
        bad_s[3] = value
        with pytest.raises(ValueError):
            jackknife(_mean, bad_s)
    # Constant samples (dyadic values, so sums are exact): error exactly 0, no warnings.
    for c in (0.5, 2.0):
        est, err = jackknife(_mean, np.full(8, c))
        assert est == c and err == 0.0
    # A Python list is accepted.
    est, err = jackknife(_mean, [1.0, 2.0, 4.0, 5.0])
    assert est == pytest.approx(3.0, rel=TIGHT)
    assert err == pytest.approx(np.std([1.0, 2.0, 4.0, 5.0], ddof=1) / 2, rel=TIGHT)


# ------------------------------------------------------------------- combine_replicas


def test_combine_replicas_hand_computed():
    # Errors 1, 2, 4 -> weights 1, 1/4, 1/16 = 16/16, 4/16, 1/16, i.e. 16:4:1 with sum 21/16.
    # mean = (16*10 + 4*12 + 1*20) / 21 = 228/21 = 76/7; error = 1/sqrt(21/16) = 4/sqrt(21).
    mean, err = combine_replicas([10.0, 12.0, 20.0], [1.0, 2.0, 4.0])
    assert mean == pytest.approx(76 / 7, rel=TIGHT)
    assert err == pytest.approx(4 / np.sqrt(21), rel=TIGHT)


def test_combine_replicas_equal_errors_and_single_replica():
    mean, err = combine_replicas([1.0, 2.0, 6.0, 7.0], [0.5, 0.5, 0.5, 0.5])
    assert mean == pytest.approx(4.0, rel=TIGHT)
    assert err == pytest.approx(0.25, rel=TIGHT)
    mean, err = combine_replicas([3.25], [0.125])
    assert mean == pytest.approx(3.25, rel=TIGHT)
    assert err == pytest.approx(0.125, rel=TIGHT)


def test_combine_replicas_statistics(rng):
    mu = 0.7
    sigma = np.array([0.1, 0.5, 1.0, 2.0, 0.2, 3.0])
    R, K = len(sigma), 4000
    err_in = np.broadcast_to(sigma[:, None], (R, K))
    means = rng.normal(mu, err_in)
    mean, err = combine_replicas(means, err_in)
    assert mean.shape == err.shape == (K,)
    assert err == pytest.approx(1 / np.sqrt(np.sum(sigma**-2)), rel=TIGHT)

    z = (mean - mu) / err
    # A single combination agrees with mu; the z-scores over K independent combinations
    # have mean 0 (se 1/sqrt(K)) and variance 1 (relative sd sqrt(2/(K-1)), exactly normal).
    # Three assertions: Bonferroni.
    zc = z_critical(DEFAULT_ALPHA / 3)
    tol_var = zc * np.sqrt(2 / (K - 1))
    assert abs(z[0]) < zc
    assert abs(z.mean()) < zc / np.sqrt(K)
    assert abs(z.var(ddof=1) - 1) < tol_var

    # Positive control: the unweighted mean with the combined error is badly miscalibrated
    # (its variance is sum(sigma^2)/R^2 ~ 0.4 against 1/sum(w) ~ 0.0077), so the same
    # variance check must reject it.
    z_naive = (means.mean(axis=0) - mu) / err
    assert abs(z_naive.var(ddof=1) - 1) > 10 * tol_var


def test_combine_replicas_zero_errors():
    mean, err = combine_replicas([2.5, 2.5, 2.5], [0.0, 0.0, 0.0])
    assert mean == 2.5 and err == 0.0
    # Zero-error replicas dominate: plain mean of those only, whatever the others say.
    mean, err = combine_replicas([1.0, 3.0, 100.0], [0.0, 0.0, 2.0])
    assert mean == pytest.approx(2.0, rel=TIGHT)
    assert err == 0.0
    # Per component: component 0 has a zero-error replica, component 1 does not.
    means = np.array([[1.0, 10.0], [3.0, 14.0], [100.0, 12.0]])
    errors = np.array([[0.0, 1.0], [0.0, 1.0], [2.0, 1.0]])
    mean, err = combine_replicas(means, errors)
    assert mean[0] == pytest.approx(2.0, rel=TIGHT) and err[0] == 0.0
    assert mean[1] == pytest.approx(12.0, rel=TIGHT)
    assert err[1] == pytest.approx(1 / np.sqrt(3), rel=TIGHT)


def test_combine_replicas_multidimensional(rng):
    means = rng.normal(size=(5, 3, 2))
    errors = rng.uniform(0.1, 2.0, size=(5, 3, 2))
    mean, err = combine_replicas(means, errors)
    assert mean.shape == err.shape == (3, 2)
    for i in range(3):
        for j in range(2):
            m1, e1 = combine_replicas(means[:, i, j], errors[:, i, j])
            assert mean[i, j] == pytest.approx(m1, rel=TIGHT)
            assert err[i, j] == pytest.approx(e1, rel=TIGHT)


def test_combine_replicas_edge_cases():
    with pytest.raises(ValueError):
        combine_replicas(np.ones(3), np.ones(4))
    with pytest.raises(ValueError):
        combine_replicas(np.ones((3, 2)), np.ones(3))
    with pytest.raises(ValueError):
        combine_replicas(np.empty(0), np.empty(0))
    with pytest.raises(ValueError):
        combine_replicas([1.0, 2.0], [1.0, -0.5])
    for bad in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError):
            combine_replicas([1.0, bad], [1.0, 1.0])
        with pytest.raises(ValueError):
            combine_replicas([1.0, 2.0], [1.0, bad])


def test_array_likes_are_accepted():
    mean, err = combine_replicas([1.0, 3.0, 8.0], [1.0, 1.0, 1.0])
    assert mean == pytest.approx(4.0, rel=TIGHT)
    assert err == pytest.approx(1 / np.sqrt(3), rel=TIGHT)
