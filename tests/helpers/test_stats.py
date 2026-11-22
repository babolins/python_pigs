"""Tests for the statistical test helpers (IMPLEMENTATION_PLAN §0.2, step 0.3).

Each helper passes on samples from known distributions and has a positive control: an
input that is deliberately wrong, which the helper must reject.
"""

import numpy as np
import pytest
from scipy import stats

from helpers.stats import (
    assert_counts_match,
    assert_hist_matches,
    assert_mean_close,
    assert_same_distribution,
    assert_symmetric_counts,
    binning_error,
    holm,
    merge_bins,
    z_critical,
)

pytestmark = pytest.mark.filterwarnings("error")  # no division-by-zero or similar warnings

N = 20_000

DISTRIBUTIONS = {
    "normal": stats.norm(loc=1.0, scale=2.0),
    "exponential": stats.expon(scale=0.5),
    "uniform": stats.uniform(loc=-1.0, scale=3.0),
}


@pytest.fixture(params=list(DISTRIBUTIONS))
def dist(request):
    return DISTRIBUTIONS[request.param]


def ar1(rng, n, rho, mean=0.0):
    """Stationary AR(1) series with unit marginal variance."""
    noise = rng.standard_normal(n) * np.sqrt(1 - rho**2)
    x = np.empty(n)
    x[0] = rng.standard_normal()
    for i in range(1, n):
        x[i] = rho * x[i - 1] + noise[i]
    return x + mean


# --------------------------------------------------------------------------- holm


def test_holm_step_down():
    p = np.array([0.01, 0.04, 0.03, 0.005])
    # Sorted: 0.005 <= 0.05/4, 0.01 <= 0.05/3, 0.03 > 0.05/2 -> stop.
    assert holm(p, 0.05).tolist() == [True, False, False, True]


def test_holm_edge_cases():
    assert holm([], 0.05).tolist() == []
    assert holm([0.04], 0.05).tolist() == [True]
    assert holm([0.2, 0.3], 0.05).tolist() == [False, False]
    # Holm controls the family-wise rate at least as well as plain Bonferroni would.
    assert holm([0.02, 0.02], 0.05).tolist() == [True, True]


def test_z_critical():
    assert z_critical(1e-4) == pytest.approx(3.8906, abs=1e-4)


# --------------------------------------------------------------------- binning_error


def test_binning_error_matches_naive_for_iid(rng):
    x = rng.standard_normal(2**16)
    naive = x.std() / np.sqrt(len(x))
    assert binning_error(x) == pytest.approx(naive, rel=0.15)


def test_binning_error_ar1(rng):
    """For AR(1) with rho = 0.9 the variance of the mean is (1+rho)/(1-rho) = 19 times the
    naive one, so the binning error is ~4.4 times the naive standard error."""
    rho = 0.9
    x = ar1(rng, 2**17, rho)
    naive = x.std() / np.sqrt(len(x))
    assert binning_error(x) / naive == pytest.approx(np.sqrt((1 + rho) / (1 - rho)), rel=0.2)


def test_binning_error_of_constant_is_zero():
    assert binning_error(np.full(1000, 3.25)) == 0.0


def test_binning_error_needs_samples():
    with pytest.raises(ValueError):
        binning_error(np.array([1.0]))


def test_binning_refuses_series_too_short_for_its_correlation_time(rng):
    """rho = 0.99 over 4096 steps is only ~20 independent samples: blocking cannot reach a
    plateau, so it must refuse rather than return an error that is far too small."""
    with pytest.raises(ValueError, match="too short"):
        binning_error(ar1(rng, 2**12, 0.99))


# ---------------------------------------------------------------- assert_mean_close


def test_mean_close_passes_on_known_distributions(dist, rng):
    samples = dist.rvs(size=N, random_state=rng)
    result = assert_mean_close(samples, dist.mean())
    assert abs(result.z) < z_critical(1e-4)


def test_mean_shifted_by_five_sigma_fails(dist, rng):
    """Positive control: the sample mean is placed exactly 5 standard errors away."""
    samples = dist.rvs(size=N, random_state=rng)
    err = binning_error(samples)
    shifted = samples - samples.mean() + dist.mean() + 5 * err
    with pytest.raises(AssertionError, match="mean"):
        assert_mean_close(shifted, dist.mean())


def test_mean_of_shifted_distribution_fails(rng):
    """Positive control on raw samples: a true shift of 8 standard errors."""
    shift = 8 * 2.0 / np.sqrt(N)
    samples = rng.normal(1.0 + shift, 2.0, size=N)
    with pytest.raises(AssertionError):
        assert_mean_close(samples, 1.0)


def test_mean_close_uses_binning_error_on_ar1(rng):
    """With rho = 0.9 a shift of 10 naive standard errors is only ~2.3 binned ones, so the
    test must pass; it would fail if the naive error were used."""
    x = ar1(rng, 2**17, 0.9)
    naive = x.std() / np.sqrt(len(x))
    x = x - x.mean() + 10 * naive
    result = assert_mean_close(x, 0.0)
    assert result.error > 3.5 * naive
    assert abs(result.z) < 3.0


def test_mean_close_replicas(rng):
    replica_means = rng.normal(2.0, 0.1, size=40)
    result = assert_mean_close(replica_means, 2.0, replicas=True)
    assert result.error == pytest.approx(replica_means.std(ddof=1) / np.sqrt(40))
    with pytest.raises(AssertionError):
        assert_mean_close(
            replica_means - replica_means.mean() + 2.0 + 6 * result.error, 2.0, replicas=True
        )


def test_mean_close_vector_valued_uses_holm(rng):
    samples = rng.normal([0.0, 1.0, 2.0], 1.0, size=(N, 3))
    result = assert_mean_close(samples, [0.0, 1.0, 2.0])
    assert result.z.shape == (3,)
    bad = samples.copy()
    bad[:, 2] += 10 / np.sqrt(N)
    with pytest.raises(AssertionError, match=r"component"):
        assert_mean_close(bad, [0.0, 1.0, 2.0])


def test_constant_samples_compared_exactly(rng):
    """Edge case: zero-variance samples (e.g. E_L with the exact trial) must not divide by
    zero; they pass when equal to the expectation up to rounding, and fail otherwise."""
    assert_mean_close(np.full(100, 0.75), 0.75)
    one_ulp_noise = np.where(rng.random(1000) < 0.5, 0.75, np.nextafter(0.75, 1.0))
    assert_mean_close(one_ulp_noise, 0.75)
    with pytest.raises(AssertionError, match="zero variance"):
        assert_mean_close(np.full(100, 0.75), 0.75 + 1e-9)


# ---------------------------------------------------------------- histogram tests


def test_hist_matches_known_distributions(dist, rng):
    samples = dist.rvs(size=N, random_state=rng)
    lo, hi = dist.ppf([0.001, 0.999])
    result = assert_hist_matches(samples, dist, bins=np.linspace(lo, hi, 41))
    assert result.pvalue > 1e-4


def test_hist_matches_with_pdf(rng):
    """A density on a bounded domain, given up to normalisation (as for exp(log density))."""
    samples = rng.beta(2.0, 3.0, size=N)

    def unnormalised(x):
        return 7.0 * x * (1 - x) ** 2

    assert_hist_matches(
        samples, unnormalised, bins=np.linspace(0, 1, 31), kind="pdf", normalize=True
    )


def test_hist_from_different_distribution_fails(rng):
    """Positive control: Student-t samples tested against a normal."""
    samples = rng.standard_t(5, size=N)
    with pytest.raises(AssertionError, match="histogram"):
        assert_hist_matches(samples, stats.norm(), bins=np.linspace(-4, 4, 41))


def test_hist_with_wrong_scale_fails(rng):
    samples = rng.exponential(0.55, size=N)
    with pytest.raises(AssertionError):
        assert_hist_matches(samples, stats.expon(scale=0.5), bins=np.linspace(0, 3, 31))


def test_samples_outside_bins_go_to_tail_bin(rng):
    """Bins covering only the core still test the tail mass."""
    samples = rng.standard_normal(N)
    assert_hist_matches(samples, stats.norm(), bins=np.linspace(-1, 1, 11))
    with pytest.raises(AssertionError):  # too much tail mass
        assert_hist_matches(1.3 * samples, stats.norm(), bins=np.linspace(-1, 1, 11))


def test_sample_outside_normalised_pdf_support_fails(rng):
    samples = np.append(rng.uniform(size=1000), 1.5)
    with pytest.raises(AssertionError, match="outside"):
        assert_hist_matches(
            samples,
            lambda x: np.ones_like(x),
            bins=np.linspace(0, 1, 11),
            kind="pdf",
            normalize=True,
        )


def test_merge_bins_reaches_min_expected():
    """Edge case: bins with too few expected counts are merged with their neighbours."""
    expected = np.array([0.5, 1.0, 2.0, 10.0, 20.0, 10.0, 3.0, 1.0, 0.5])
    observed = np.array([1, 0, 3, 9, 22, 11, 2, 1, 1])
    e, o = merge_bins(expected, observed, min_expected=5.0)
    assert np.all(e >= 5.0)
    assert e.sum() == pytest.approx(expected.sum())
    assert o.sum() == observed.sum()
    assert len(e) < len(expected)


def test_merge_bins_puts_short_remainder_into_last_group():
    e, o = merge_bins(np.array([6.0, 6.0, 1.0]), np.array([5, 7, 1]), min_expected=5.0)
    assert e.tolist() == [6.0, 7.0] and o.tolist() == [5, 8]


def test_counts_match_merges_sparse_tails(rng):
    probs = stats.binom(40, 0.3).pmf(np.arange(41))
    counts = np.bincount(rng.binomial(40, 0.3, size=2000), minlength=41)
    result = assert_counts_match(counts, probs)
    assert result.n_groups < 41
    assert result.min_expected >= 5.0


def test_counts_in_impossible_bin_fail():
    with pytest.raises(AssertionError, match="zero expected"):
        assert_counts_match(np.array([50, 50, 1]), np.array([0.5, 0.5, 0.0]))


# ------------------------------------------------------- assert_same_distribution


@pytest.mark.parametrize("method", ["ks", "welch"])
def test_same_distribution_passes(method, rng):
    a = rng.exponential(1.0, size=5000)
    b = rng.exponential(1.0, size=7000)
    assert assert_same_distribution(a, b, method=method).pvalue > 1e-4


@pytest.mark.parametrize("method", ["ks", "welch"])
def test_different_distribution_fails(method, rng):
    a = rng.normal(0.0, 1.0, size=5000)
    b = rng.normal(0.15, 1.0, size=5000)
    with pytest.raises(AssertionError):
        assert_same_distribution(a, b, method=method)


def test_ks_detects_different_shape_with_equal_mean(rng):
    a = rng.normal(0.0, 1.0, size=5000)
    b = rng.uniform(-np.sqrt(3), np.sqrt(3), size=5000)
    assert_same_distribution(a, b, method="welch")
    with pytest.raises(AssertionError):
        assert_same_distribution(a, b, method="ks")


def test_same_distribution_constant_samples():
    assert_same_distribution(np.full(10, 1.5), np.full(20, 1.5), method="welch")
    with pytest.raises(AssertionError):
        assert_same_distribution(np.full(10, 1.5), np.full(20, 2.5), method="welch")


# ------------------------------------------------------------- symmetry of a table


def symmetric_walk_pairs(rng, n, drift=0.0, n_bins=6):
    """Binned (old, new) pairs: old uniform on [0, 1), new = old + N(drift, 0.15^2),
    keeping pairs with both ends in [0, 1). The joint table is symmetric iff drift = 0."""
    old = rng.uniform(0, 1, n)
    new = old + drift + 0.15 * rng.standard_normal(n)
    keep = (new >= 0) & (new < 1)
    table = np.zeros((n_bins, n_bins), dtype=np.int64)
    np.add.at(table, ((old[keep] * n_bins).astype(int), (new[keep] * n_bins).astype(int)), 1)
    return table


def test_symmetric_counts_pass_for_symmetric_proposal(rng):
    result = assert_symmetric_counts(symmetric_walk_pairs(rng, 200_000))
    assert result.dof >= 9  # pairs of bins up to two apart are well populated
    assert result.pvalue > 1e-4


def test_symmetric_counts_detect_drift(rng):
    """Positive control: a drift of 0.01 (1/15 of the step width) is detected."""
    with pytest.raises(AssertionError, match="not symmetric"):
        assert_symmetric_counts(symmetric_walk_pairs(rng, 200_000, drift=0.01))


def test_symmetric_counts_skip_sparse_pairs():
    """Pairs with fewer than min_pair_count counts in total are left out (their counts
    are binomial given the total, so the selection does not bias the test)."""
    table = np.array([[5, 3, 0], [1, 5, 40], [0, 44, 5]])
    result = assert_symmetric_counts(table, min_pair_count=10)
    assert result.dof == 1
    with pytest.raises(ValueError, match="no pair"):
        assert_symmetric_counts(np.diag([4, 5, 6]))
    with pytest.raises(ValueError, match="square"):
        assert_symmetric_counts(np.zeros((2, 3)))
