"""Detailed-balance tests: each move, alone, samples the known distribution."""

from functools import cache

import numpy as np
import pytest

import pigs
from helpers.harness import move_sampler, move_setup
from helpers.reference import GaussianPath
from helpers.stats import DEFAULT_ALPHA, assert_mean_close
from pigs.moves.base import ACCEPTS, ATTEMPTS

# One particle in a 1D harmonic trap, primitive action, M = 9 slices, tau = beta / 8 = 0.25.
BETA = 2.0
M = 9
LAM = 0.5
K = 1.0
N_BURN = 2_000
N_SAMPLES = 100_000  # one sample per sweep (N * M = 9 attempts)
ROW, COL = np.triu_indices(M)  # all pairs s <= t


@cache
def _setup(alpha: float):
    """Compile once per trial; ``scale`` is a runtime argument, so scales share a setup."""
    system = pigs.System(1, translation=pigs.Translation(1, LAM))
    setup = move_setup(
        system,
        pigs.TimeGrid(BETA, M),
        pigs.HarmonicTrap(K),
        pigs.GaussianTrial(alpha),
        pigs.PrimitiveAction(),
        pigs.SingleBead("translation", scale=1.0),
        initial=(np.zeros((1, 1)), np.zeros((1, 0))),
    )
    return setup, move_sampler(setup)


@cache
def _chain(alpha: float, scale: float, seed: int):
    """``(samples (n, M), acceptance)`` of one fixed-seed chain, shared across tests."""
    setup, run = _setup(alpha)
    setup.counts[:] = 0
    rng = np.random.Generator(np.random.PCG64DXSM(seed))
    run(rng, scale, N_BURN, M)
    setup.counts[:] = 0
    x = run(rng, scale, N_SAMPLES, M)[:, :, 0, 0]
    acceptance = setup.counts[ACCEPTS] / setup.counts[ATTEMPTS]
    return x, acceptance


def _reference(alpha: float, **overrides) -> np.ndarray:
    kwargs = dict(beta=BETA, lam=LAM, k=K, trial_alpha=alpha) | overrides
    beta = kwargs.pop("beta")
    return GaussianPath(beta, M, **kwargs).covariance[:, 0, :, 0]


def _check_covariances(x: np.ndarray, cov: np.ndarray, alpha: float) -> None:
    """Means (0), variances and all pairwise covariances; two calls share the budget."""
    assert_mean_close(x, 0.0, alpha / 2, atol=0.0)
    assert_mean_close(x[:, ROW] * x[:, COL], cov[ROW, COL], alpha / 2)


# Effect sizes below assume an integrated autocorrelation time of 20 sweeps, so that
# se(<x_s x_t>) = sqrt((c_ss c_tt + c_st^2) * 2 * 20 / n) is 0.010 to 0.014 at n = 1e5.
# The implementer must confirm tau_int from the real chains.


def test_single_bead_detailed_balance_optimal_trial():
    """With the exact trial (alpha = 0.5) every bead mean, variance and pair covariance of
    the path matches the exact Gaussian; this covers the end slices and the centre."""
    x, _ = _chain(0.5, 1.0, seed=101)
    _check_covariances(x, _reference(0.5), DEFAULT_ALPHA)


@pytest.mark.parametrize("alpha", [0.3, 1.0])
def test_single_bead_end_beads_include_trial_ratio(alpha):
    """A non-optimal trial changes the end-bead marginals; the move must include the trial
    ratio at s = 0 and s = M - 1.

    Effect size if the ratio were dropped (the end-bead marginal then follows
    GaussianPath with trial_alpha = 0, a proper density here): the end variance moves from
    0.6256 to 1.0297 (alpha = 0.3) or from 0.3311 to 1.0297 (alpha = 1.0), which is 17.6
    and 57.6 standard errors of the variance (se = 0.023 / 0.012). The fourth moment
    <x^4> = 3 var^2 moves by 26 (alpha = 0.3) and 132 (alpha = 1.0) standard errors."""
    x, _ = _chain(alpha, 1.0, seed=202)
    cov = _reference(alpha)
    _check_covariances(x, cov, DEFAULT_ALPHA / 2)
    ends = [0, M - 1]
    assert_mean_close(x[:, ends] ** 4, 3.0 * np.diag(cov)[ends] ** 2, DEFAULT_ALPHA / 2)


@pytest.mark.parametrize("scale", [0.3, 3.0])
def test_scale_does_not_change_distribution(scale):
    """The proposal width only changes the acceptance, not the stationary distribution."""
    x, _ = _chain(0.5, scale, seed=303)
    _check_covariances(x, _reference(0.5), DEFAULT_ALPHA)


def test_small_scale_accepts_more():
    """Acceptance falls as the proposal widens: scale 0.3 vs scale 3.0, both strictly
    between 0 and 1."""
    _, small = _chain(0.5, 0.3, seed=303)
    _, large = _chain(0.5, 3.0, seed=303)
    assert 0.0 < large < 1.0
    assert 0.0 < small < 1.0
    assert small > large


@pytest.mark.parametrize(
    "wrong",
    [dict(k=2.0), dict(trial_alpha=0.3)],
    ids=["k=2.0", "trial_alpha=0.3"],
)
def test_positive_control_wrong_reference_is_rejected(wrong):
    """The machinery of the optimal-trial test can fail: the same samples are rejected
    against the covariance of a wrong problem.

    Largest deviation of a covariance entry from the exact one, in standard errors (tau_int
    = 20, n = 1e5): 10.7 for k = 2.0 and 9.1 for trial_alpha = 0.3. The Holm threshold over
    the 45 products at alpha = 5e-5 is about 4.5 sigma."""
    x, _ = _chain(0.5, 1.0, seed=101)
    with pytest.raises(AssertionError):
        _check_covariances(x, _reference(0.5, **wrong), DEFAULT_ALPHA)


@pytest.mark.skip(reason="Phase 7")
def test_bisection_free_particle_bridge():
    """Bisection (translation) on a free particle reproduces the exact bridge distribution."""


@pytest.mark.skip(reason="Phase 7")
def test_bisection_free_rotor_bridge():
    """Bisection (rotation) on a free rotor reproduces rho-based bead marginals."""


@pytest.mark.skip(reason="Phase 7")
def test_bisection_endpoint_with_trial():
    """Level-0 endpoint moves include the trial ratio: the end-bead marginal is correct for a
    harmonic trap."""


@pytest.mark.skip(reason="Phase 7")
def test_rigid_move_in_external_field():
    """RigidMove alone samples the exact distribution of a classical (M = 1-like) worldline
    shift."""
