"""Detailed-balance tests: each move, alone, samples the known distribution."""

from functools import cache

import numpy as np
import pytest

import pigs
from helpers.harness import MoveSetup, move_sampler, move_setup, reset_path
from helpers.reference import EXTRAPOLATED, GaussianPath, TransferMatrix, free_rotor_correlation
from helpers.stats import DEFAULT_ALPHA, assert_mean_close
from pigs.moves.base import ACCEPTS, ATTEMPTS, NEGATIVE_WEIGHTS

# One particle in a 1D harmonic trap, primitive action, M = 9 slices, tau = beta / 8 = 0.25.
BETA = 2.0
LAM = 0.5
K = 1.0
M = 9
M_B = 17
ZERO_PATH = (np.zeros((1, 1)), np.zeros((1, 0)))


@cache
def bisection_setup(levels: int):
    """``(MoveSetup, sampler)`` of ``Bisection("translation", levels)`` on the 1D oscillator."""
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
    assert isinstance(setup, MoveSetup)
    return setup, move_sampler(setup)


N_BURN = 2_000
N_SAMPLES = 100_000  # one sample per sweep (N * M = 9 attempts)
ROW, COL = np.triu_indices(M)  # all pairs s <= t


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


def test_single_bead_detailed_balance_optimal_trial():
    """With the exact trial (alpha = 0.5) every bead mean, variance and pair covariance of
    the path matches the exact Gaussian; this covers the end slices and the centre."""
    x, _ = _chain(0.5, 1.0, seed=101)
    _check_covariances(x, _reference(0.5), DEFAULT_ALPHA)


def test_single_bead_end_beads_include_trial_ratio():
    """A non-optimal trial changes the end-bead marginals; the move must include the trial
    ratio at s = 0 and s = M - 1 (dropping it moves the end variance by 17 sigma)."""
    alpha = 0.3
    x, _ = _chain(alpha, 1.0, seed=202)
    cov = _reference(alpha)
    _check_covariances(x, cov, DEFAULT_ALPHA / 2)
    ends = [0, M - 1]
    assert_mean_close(x[:, ends] ** 4, 3.0 * np.diag(cov)[ends] ** 2, DEFAULT_ALPHA / 2)


def test_scale_does_not_change_distribution():
    """The proposal width only changes the acceptance, not the stationary distribution."""
    x, _ = _chain(0.5, 3.0, seed=303)
    _check_covariances(x, _reference(0.5), DEFAULT_ALPHA)


def test_positive_control_wrong_reference_is_rejected():
    """The same samples are rejected against the covariance of a wrong problem (k = 2)."""
    x, _ = _chain(0.5, 1.0, seed=101)
    with pytest.raises(AssertionError):
        _check_covariances(x, _reference(0.5, k=2.0), DEFAULT_ALPHA)


# ------------------------------------------------------------------------- Bisection

N_BURN_B = 2_000
N_SAMPLES_B = 100_000
ROW_B, COL_B = np.triu_indices(M_B)


def _attempts_per_sample(levels: int, n_slices: int = M_B) -> int:
    return -(-n_slices // (2**levels - 1))


@cache
def _bisection_chain(levels: int, alpha: float, scale: float, seed: int):
    """``(samples (n, M), acceptance)`` of one fixed-seed bisection chain."""
    setup, run = bisection_setup(levels)
    setup = reset_path(
        setup,
        ZERO_PATH,
        trial_params=pigs.GaussianTrial(alpha).params,
        potential_params=pigs.HarmonicTrap(K).params,
    )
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


@pytest.mark.parametrize("levels", [1, 3])
def test_bisection_free_particle_bridge(levels):
    """Bisection alone (L = 1, 3; M = 17) with the exact trial reproduces every bead mean,
    variance and pair covariance of the exact Gaussian path (levels 0, bridges, coarse/full
    potential telescoping)."""
    x, _ = _bisection_chain(levels, 0.5, 1.0, seed=400 + levels)
    _check_covariances_b(x, _reference_b(0.5), DEFAULT_ALPHA)


def test_bisection_endpoint_with_trial():
    """With a non-optimal trial (L = 3) the end marginals follow the exact path: level 0 must
    include the trial ratio at the moved end (dropping it: 32 standard errors)."""
    alpha = 0.3
    x, _ = _bisection_chain(3, alpha, 1.0, seed=410)
    cov = _reference_b(alpha)
    _check_covariances_b(x, cov, DEFAULT_ALPHA / 2)
    ends = [0, M_B - 1]
    assert_mean_close(x[:, ends] ** 4, 3.0 * np.diag(cov)[ends] ** 2, DEFAULT_ALPHA / 4)
    assert_mean_close(x[:, ends] ** 2, np.diag(cov)[ends], DEFAULT_ALPHA / 4)


def test_bisection_scale_does_not_change_distribution():
    """The proposal widths change only the acceptance (L = 3, exact trial, scale 2); scales
    below 1 are not tested: the chain does not converge in this length (exact but sticky)."""
    x, _ = _bisection_chain(3, 0.5, 2.0, seed=420)
    _check_covariances_b(x, _reference_b(0.5), DEFAULT_ALPHA)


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
    """A free rotor (B tau = 0.25, M = 17, L = 3): <P_l(u_s . u_(s+d))> = exp(-B l (l + 1) tau d)
    for l = 1, 2 and d = 1, 2, 4, 8. The coarsest bridges join nearly independent beads, so
    near-antipodal neighbours must occur, with no NaN and unit orientations."""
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
    """Bisection alone (L = 3, extrapolated action) on k x^4 reproduces <x_s^2> and <x_s^4> of
    the transfer matrix (level 0 with both ends, coarse levels, negative-weight rejection)."""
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


# ------------------------------------------------------------------------- RigidMove


@pytest.mark.parametrize(
    ("action", "seed"),
    [(pigs.PrimitiveAction(), 501), (pigs.ExtrapolatedAction(), 502)],
    ids=["primitive", "extrapolated"],
)
def test_rigid_move_constant_worldline_is_gaussian(action, seed: int):
    """On a constant worldline (all slices identical), RigidMove preserves constancy bit for bit
    and samples exp(-beta V(x)) Psi_T(x)^2: for V = k x^2 / 2 and Psi_T = exp(-alpha x^2),
    a Gaussian with variance 1 / (beta k + 4 alpha) under both PrimitiveAction and
    ExtrapolatedAction (whose shape factor is identically 1 on a constant slice energy)."""
    k, alpha, scale = 2.0, 0.6, 0.8
    system = pigs.System(1, translation=pigs.Translation(1, LAM))
    setup = move_setup(
        system,
        pigs.TimeGrid(BETA, M),
        pigs.HarmonicTrap(k),
        pigs.GaussianTrial(alpha),
        action,
        pigs.RigidMove("translation"),
        initial=ZERO_PATH,
    )
    run = move_sampler(setup)
    rng = np.random.Generator(np.random.PCG64DXSM(seed))
    run(rng, scale, N_BURN, 1, setup.state)
    setup.counts[:] = 0
    x = run(rng, scale, 150_000, 1, setup.state)[:, :, 0, 0]
    assert np.array_equal(x, np.repeat(x[:, :1], M, axis=1)), "worldline is not constant"
    s = x[:, 0]
    var = 1.0 / (BETA * k + 4.0 * alpha)
    assert_mean_close(np.stack([s, s**2, s**4], axis=1), [0.0, var, 3.0 * var**2], DEFAULT_ALPHA)
    assert 0.2 < setup.counts[ACCEPTS] / setup.counts[ATTEMPTS] < 0.9
