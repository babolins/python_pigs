"""The statistical test helpers: each passes on samples from a known distribution and rejects
a deliberately wrong input (a positive control)."""

import numpy as np
import pytest
from scipy import stats

from helpers.reference import ar1_series
from helpers.stats import (
    assert_counts_match,
    assert_hist_matches,
    assert_mean_close,
    assert_same_distribution,
    assert_symmetric_counts,
    binning_error,
    holm,
    z_critical,
)

pytestmark = pytest.mark.filterwarnings("error")  # no division-by-zero or similar warnings

N = 20_000
NORMAL = stats.norm(loc=1.0, scale=2.0)


def test_holm_and_z_critical():
    # sorted 0.005 <= 0.05/4, 0.01 <= 0.05/3, 0.03 > 0.05/2: stop
    assert holm(np.array([0.01, 0.04, 0.03, 0.005]), 0.05).tolist() == [True, False, False, True]
    assert holm([0.02, 0.02], 0.05).tolist() == [True, True]
    assert z_critical(1e-4) == pytest.approx(3.8906, abs=1e-4)


def test_binning_error_of_iid_and_ar1_series_and_refusal_of_a_short_one(rng):
    x = rng.standard_normal(2**16)
    assert binning_error(x) == pytest.approx(x.std() / np.sqrt(len(x)), rel=0.15)
    rho = 0.9  # the variance of the mean is (1 + rho) / (1 - rho) times the naive one
    x = ar1_series(rng, 2**17, rho)
    ratio = binning_error(x) / (x.std() / np.sqrt(len(x)))
    assert ratio == pytest.approx(np.sqrt((1 + rho) / (1 - rho)), rel=0.2)
    with pytest.raises(ValueError, match="too short"):  # ~20 independent samples: no plateau
        binning_error(ar1_series(rng, 2**12, 0.99))


def test_mean_close_passes_and_rejects_a_five_sigma_shift_and_uses_binning(rng):
    samples = NORMAL.rvs(size=N, random_state=rng)
    assert abs(assert_mean_close(samples, NORMAL.mean()).z) < z_critical(1e-4)
    shifted = samples - samples.mean() + NORMAL.mean() + 5 * binning_error(samples)
    with pytest.raises(AssertionError, match="mean"):
        assert_mean_close(shifted, NORMAL.mean())
    # AR(1): 10 naive standard errors are only ~2.3 binned ones, so this must pass
    x = ar1_series(rng, 2**17, 0.9)
    naive = x.std() / np.sqrt(len(x))
    assert_mean_close(x - x.mean() + 10 * naive, 0.0)
    # zero-variance samples are compared exactly
    assert_mean_close(np.full(100, 0.75), 0.75)
    with pytest.raises(AssertionError, match="zero variance"):
        assert_mean_close(np.full(100, 0.75), 0.75 + 1e-9)


def test_hist_and_counts_pass_and_reject_a_wrong_distribution(rng):
    samples = NORMAL.rvs(size=N, random_state=rng)
    bins = np.linspace(-5.0, 7.0, 41)
    assert assert_hist_matches(samples, NORMAL, bins=bins).pvalue > 1e-4
    with pytest.raises(AssertionError, match="histogram"):
        assert_hist_matches(rng.standard_t(5, size=N) * 2.0 + 1.0, NORMAL, bins=bins)
    probs = stats.binom(40, 0.3).pmf(np.arange(41))  # sparse tails are merged
    counts = np.bincount(rng.binomial(40, 0.3, size=2000), minlength=41)
    result = assert_counts_match(counts, probs)
    assert result.n_groups < 41 and result.min_expected >= 5.0
    with pytest.raises(AssertionError, match="zero expected"):
        assert_counts_match(np.array([50, 50, 1]), np.array([0.5, 0.5, 0.0]))


def test_same_distribution_ks_sees_a_shape_difference_that_welch_does_not(rng):
    a = rng.exponential(1.0, size=5000)
    assert assert_same_distribution(a, rng.exponential(1.0, size=7000)).pvalue > 1e-4
    a = rng.normal(0.0, 1.0, size=5000)
    b = rng.uniform(-np.sqrt(3), np.sqrt(3), size=5000)  # same mean and variance
    assert_same_distribution(a, b, method="welch")
    with pytest.raises(AssertionError):
        assert_same_distribution(a, b, method="ks")


def symmetric_walk_pairs(rng, n, drift=0.0, n_bins=6):
    """Binned (old, new) pairs of a random walk step N(drift, 0.15^2) on [0, 1): the joint
    table is symmetric iff drift = 0."""
    old = rng.uniform(0, 1, n)
    new = old + drift + 0.15 * rng.standard_normal(n)
    keep = (new >= 0) & (new < 1)
    table = np.zeros((n_bins, n_bins), dtype=np.int64)
    np.add.at(table, ((old[keep] * n_bins).astype(int), (new[keep] * n_bins).astype(int)), 1)
    return table


def test_symmetric_counts_pass_for_a_symmetric_proposal_and_detect_drift(rng):
    assert assert_symmetric_counts(symmetric_walk_pairs(rng, 200_000)).pvalue > 1e-4
    with pytest.raises(AssertionError, match="not symmetric"):
        assert_symmetric_counts(symmetric_walk_pairs(rng, 200_000, drift=0.01))
