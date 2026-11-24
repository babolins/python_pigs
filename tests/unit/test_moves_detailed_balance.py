"""Detailed-balance tests: each move, alone, samples the known distribution."""

from functools import cache

import numpy as np
import pytest

import pigs
from helpers.harness import move_sampler, move_setup, reset_path
from helpers.reference import EXTRAPOLATED, GaussianPath, TransferMatrix, free_rotor_correlation
from helpers.stats import DEFAULT_ALPHA, assert_mean_close
from pigs.moves.base import ACCEPTS, ATTEMPTS, NEGATIVE_WEIGHTS

# One particle in a 1D harmonic trap, primitive action, M = 9 slices, tau = beta / 8 = 0.25.
BETA = 2.0
M = 9
LAM = 0.5
K = 1.0
N_BURN = 2_000
N_SAMPLES = 100_000  # one sample per sweep (N * M = 9 attempts)
ROW, COL = np.triu_indices(M)  # all pairs s <= t
ZERO_PATH = (np.zeros((1, 1)), np.zeros((1, 0)))


@cache
def _setup():
    """The one SingleBead build; ``alpha`` (trial) and ``scale`` are runtime values."""
    system = pigs.System(1, translation=pigs.Translation(1, LAM))
    setup = move_setup(
        system,
        pigs.TimeGrid(BETA, M),
        pigs.HarmonicTrap(K),
        pigs.GaussianTrial(0.5),
        pigs.PrimitiveAction(),
        pigs.SingleBead("translation", scale=1.0),
        initial=ZERO_PATH,
    )
    return setup, move_sampler(setup)


@cache
def _chain(alpha: float, scale: float, seed: int):
    """``(samples (n, M), acceptance)`` of one fixed-seed chain, shared across tests."""
    setup, run = _setup()
    setup = reset_path(setup, ZERO_PATH, trial_params=pigs.GaussianTrial(alpha).params)
    rng = np.random.Generator(np.random.PCG64DXSM(seed))
    run(rng, scale, N_BURN, M, state=setup.state)
    setup.counts[:] = 0
    x = run(rng, scale, N_SAMPLES, M, state=setup.state)[:, :, 0, 0]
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


# ------------------------------------------------------------------------- Bisection
#
# Builds: 3 oscillator setups (L = 1, 2, 3), 1 rotor, 1 extrapolated quartic. Everything
# else (trial alpha, scale, seed) is a runtime value.
#
# Sample series: one sample per ceil(M / (2**L - 1)) attempts (about one proposed bead per
# bead of the path). Effect sizes below assume an integrated autocorrelation time of 10
# samples for the oscillator and the quartic chain and 5 for the rotor; they are guesses
# (the kernel did not exist when the tests were written) and must be confirmed from the
# real chains.
# Assumed tau_int = 10 samples (oscillator, quartic), 5 (rotor). Measured: oscillator
# L = 2, 3: 1-13; L = 1: up to 42 (mid bead); rotor 1-9; quartic 16-34, so the quartic
# and L = 1 effect sizes quoted below are overstated by up to a factor ~2.

M_B = 17  # 16 links, tau = beta / 16 = 0.125
N_BURN_B = 2_000
N_SAMPLES_B = 100_000
ROW_B, COL_B = np.triu_indices(M_B)


def _attempts_per_sample(levels: int, n_slices: int = M_B) -> int:
    return -(-n_slices // (2**levels - 1))


@cache
def _bisection_setup(levels: int):
    system = pigs.System(1, translation=pigs.Translation(1, LAM))
    setup = move_setup(
        system,
        pigs.TimeGrid(BETA, M_B),
        pigs.HarmonicTrap(K),
        pigs.GaussianTrial(0.5),
        pigs.PrimitiveAction(),
        pigs.Bisection("translation", levels=levels),
        initial=ZERO_PATH,
    )
    return setup, move_sampler(setup)


@cache
def _bisection_chain(levels: int, alpha: float, scale: float, seed: int):
    """``(samples (n, M), acceptance)`` of one fixed-seed bisection chain."""
    setup, run = _bisection_setup(levels)
    setup = reset_path(setup, ZERO_PATH, trial_params=pigs.GaussianTrial(alpha).params)
    rng = np.random.Generator(np.random.PCG64DXSM(seed))
    every = _attempts_per_sample(levels)
    run(rng, scale, N_BURN_B, every, state=setup.state)
    setup.counts[:] = 0
    x = run(rng, scale, N_SAMPLES_B, every, state=setup.state)[:, :, 0, 0]
    return x, setup.counts[ACCEPTS] / setup.counts[ATTEMPTS]


def _reference_b(alpha: float, **overrides) -> np.ndarray:
    kwargs = dict(beta=BETA, lam=LAM, k=K, trial_alpha=alpha) | overrides
    beta = kwargs.pop("beta")
    return GaussianPath(beta, M_B, **kwargs).covariance[:, 0, :, 0]


def _check_covariances_b(x: np.ndarray, cov: np.ndarray, alpha: float) -> None:
    assert_mean_close(x, 0.0, alpha / 2, atol=0.0)
    assert_mean_close(x[:, ROW_B] * x[:, COL_B], cov[ROW_B, COL_B], alpha / 2)


@pytest.mark.parametrize("levels", [1, 2, 3])
def test_bisection_free_particle_bridge(levels):
    """Bisection alone (L = 1, 2, 3; M = 17) on a 1D oscillator with the exact trial
    reproduces every bead mean, variance and pair covariance of the exact Gaussian path.
    Level 0 (path ends), the bridges and the coarse/full potential telescoping all enter.

    Effect sizes (n = 1e5, tau_int = 10), largest |bug - exact| / SE over the 153
    covariance entries (the Holm threshold at alpha = 1e-4 is about 4.5): a potential that
    is wrong by a factor 2 (k = 2) or 1/2 (k = 0.5), 15 and 17 sigma; a trial ratio
    missing at the ends (reference with alpha = 0), 54 sigma; a trial ratio with the wrong
    strength (alpha = 1.0), 17 sigma. A wrong bridge width or link term is not covered by
    a reference here but shifts the interior variances by tens of per cent (> 100 sigma)."""
    x, _ = _bisection_chain(levels, 0.5, 1.0, seed=400 + levels)
    _check_covariances_b(x, _reference_b(0.5), DEFAULT_ALPHA)


@pytest.mark.parametrize("alpha", [0.3, 1.0])
def test_bisection_endpoint_with_trial(alpha):
    """With a non-optimal trial (L = 3, so level 0 runs when the segment touches an end)
    the end marginals, variance and fourth moment, follow the exact path: level 0 must
    include the trial ratio at the moved end.

    Effect size if the ratio were dropped (reference with alpha = 0; n = 1e5, tau_int = 10):
    the end variance moves from 0.628 to 1.035 (alpha = 0.3) or from 0.332 to 1.035
    (alpha = 1.0), 32 and 106 standard errors; the fourth moment 3 var^2 by 37 and 189."""
    x, _ = _bisection_chain(3, alpha, 1.0, seed=410)
    cov = _reference_b(alpha)
    _check_covariances_b(x, cov, DEFAULT_ALPHA / 2)
    ends = [0, M_B - 1]
    assert_mean_close(x[:, ends] ** 4, 3.0 * np.diag(cov)[ends] ** 2, DEFAULT_ALPHA / 4)
    assert_mean_close(x[:, ends] ** 2, np.diag(cov)[ends], DEFAULT_ALPHA / 4)


@pytest.mark.parametrize("scale", [1.5, 2.0])
def test_bisection_scale_does_not_change_distribution(scale):
    """The widths of the proposals change only the acceptance (L = 3, exact trial). Scale 1
    is the bridge test above. Scales below 1 are not tested: each bridge level is then an
    independence proposal narrower than its target, which is exact but gets stuck in the
    tails, so a chain of this length does not converge (and binning cannot see it).

    Effect size: a move that ignored the transition correction would sample the proposal
    widths themselves, so the bridge part of the interior variances would scale by
    scale**2 (2.25 or 4), a change of tens of per cent against a relative error of 2%
    (n = 1e5, tau_int = 10): more than 100 sigma."""
    x, _ = _bisection_chain(3, 0.5, scale, seed=420)
    _check_covariances_b(x, _reference_b(0.5), DEFAULT_ALPHA)


def test_bisection_acceptance_falls_with_scale():
    """At scale 1 the translation proposals are the exact free bridges, so only the
    potential rejects; wider proposals (1.5, 2) are accepted strictly less often, and all
    acceptances are strictly between 0 and 1."""
    acc = [_bisection_chain(3, 0.5, s, seed=403 if s == 1.0 else 420)[1] for s in (1.0, 1.5, 2.0)]
    assert all(0.0 < a < 1.0 for a in acc)
    assert acc[0] > acc[1] > acc[2]


# ----------------------------------------------------------------------- free rotor

B_ROT = 1.0
TAU_ROT = 0.25
BETA_ROT = TAU_ROT * (M_B - 1) / B_ROT  # B tau = 0.25; L = 3 bridges span B t = 2


@cache
def _rotor_chain():
    system = pigs.System(1, rotation=pigs.LinearRotor(B_ROT))
    setup = move_setup(
        system,
        pigs.TimeGrid(BETA_ROT, M_B),
        pigs.ExternalField(0.0),
        pigs.ConstantTrial(),
        pigs.PrimitiveAction(),
        pigs.Bisection("rotation", levels=3),
        initial=(np.zeros((1, 0)), np.array([[0.0, 0.0, 1.0]])),
    )
    run = move_sampler(setup)
    rng = np.random.Generator(np.random.PCG64DXSM(430))
    every = _attempts_per_sample(3)
    run(rng, 1.0, N_BURN_B, every)
    return run(rng, 1.0, N_SAMPLES_B, every)[:, :, 0, :]  # (n, M, 3)


def test_bisection_free_rotor_bridge():
    """A free rotor (B tau = 0.25, M = 17, L = 3): <P_l(u_s . u_(s+d))> = exp(-B l (l + 1)
    tau d) for l = 1, 2 and d = 1, 2, 4, 8, over every start s. The coarsest bridges join
    beads 8 links (B t = 2) apart, which are then nearly independent, so near-antipodal
    neighbours occur: the samples must contain pairs with dot < -0.99, no NaN, and unit
    orientations.

    Effect sizes (n = 1e5, tau_int = 5, sd(P_1) = 0.58): a bridge that ignored its
    neighbours (uncorrelated beads, <P_1> = 0) is off by 105 sigma at d = 1 (<P_1> =
    0.61), 23 at d = 4 (0.135) and 3 at d = 8 (0.018); the d = 8 terms are checked mostly
    for the antipodal regime and for NaNs. The size of a subtler error in the rotor
    Jacobian terms is not known before the kernel exists."""
    u = _rotor_chain()
    assert np.all(np.isfinite(u))
    assert np.max(np.abs(np.linalg.norm(u, axis=-1) - 1.0)) < 1e-9

    series, expected = [], []
    for ds in (1, 2, 4, 8):
        c = np.sum(u[:, :-ds] * u[:, ds:], axis=-1)
        series += [c, 0.5 * (3.0 * c**2 - 1.0)]
        expected += [
            np.full(M_B - ds, free_rotor_correlation(1, B_ROT, TAU_ROT, ds)),
            np.full(M_B - ds, free_rotor_correlation(2, B_ROT, TAU_ROT, ds)),
        ]
    assert_mean_close(np.concatenate(series, axis=1), np.concatenate(expected))

    far = np.sum(u[:, :-8] * u[:, 8:], axis=-1)
    # P(dot < -0.99) is about 0.005 for nearly independent beads, so ~4500 pairs here.
    assert np.mean(far < -0.99) > 1e-3


# ------------------------------------------------- extrapolated action, cross-move check

K_QUARTIC = 0.5
ALPHA_Q = 0.7
BETA_Q = 2.0
M_Q = 9  # tau = 0.25; M - 1 = 2**3, so every attempt moves the whole path with level 0


def _quartic_reference(trial: bool = True) -> TransferMatrix:
    lam = 0.5
    return TransferMatrix.translation_1d(
        lam=lam,
        potential=lambda x: K_QUARTIC * x**4,
        log_psi=(lambda x: -ALPHA_Q * x**2) if trial else (lambda x: 0.0 * x),
        local_energy=lambda x: lam * (2 * ALPHA_Q * (1 - 2 * ALPHA_Q * x**2)) + K_QUARTIC * x**4,
        beta=BETA_Q,
        n_slices=M_Q,
        action=EXTRAPOLATED,
    )


def test_bisection_extrapolated_quartic_matches_transfer_matrix():
    """Bisection alone (L = 3, extrapolated action) on k x^4 reproduces <x_s^2> and
    <x_s^4> of the transfer matrix at every slice, the reference that already arbitrates
    the SingleBead chain (same parameters as test_single_bead_systems). Exercises level 0
    with both ends, the coarse levels and ``log_ratio_full`` with negative-weight rejection.

    Effect sizes (n = 1e5, tau_int = 10): the SingleBead test's bugs scale as sqrt(50 / 10)
    from its numbers: a missing trial ratio 45 sigma at the strongest component, a
    potential left out of the action 180 sigma. A primitive action instead of the
    extrapolated one is invisible at this tau (1.7 sigma at tau_int = 50), as there."""
    ref = _quartic_reference()
    system = pigs.System(1, translation=pigs.Translation(1, 0.5))
    setup = move_setup(
        system,
        pigs.TimeGrid(BETA_Q, M_Q),
        pigs.QuarticTrap(K_QUARTIC),
        pigs.GaussianTrial(ALPHA_Q),
        pigs.ExtrapolatedAction(),
        pigs.Bisection("translation", levels=3),
        initial=ZERO_PATH,  # zero slice energies: positive starting weight
    )
    run = move_sampler(setup)
    rng = np.random.Generator(np.random.PCG64DXSM(440))
    run(rng, 1.0, N_BURN_B, 1)
    setup.counts[:] = 0
    x = run(rng, 1.0, N_SAMPLES_B, 1)[:, :, 0, 0]

    features = np.stack([x**2, x**4], axis=-1)
    expected = np.array(
        [[ref.expectation(ref.nodes**2, s), ref.expectation(ref.nodes**4, s)] for s in range(M_Q)]
    )
    assert_mean_close(features, expected)
    # Whole-path proposals hit negative weights more often than single beads (0.25%).
    assert setup.counts[NEGATIVE_WEIGHTS] < 0.05 * setup.counts[ATTEMPTS]  # measured 0.11%
    assert 0 < setup.counts[ACCEPTS] < setup.counts[ATTEMPTS]
