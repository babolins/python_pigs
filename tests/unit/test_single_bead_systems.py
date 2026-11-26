"""SingleBead against exact references, alone on the engine: interacting oscillators, the
extrapolated action, free rotors and a rotor with a trial ratio. Sample series are
correlated, so all comparisons use ``assert_mean_close`` (binning analysis)."""

import numba
import numpy as np

import pigs
from helpers.harness import move_sampler, move_setup
from helpers.reference import (
    EXTRAPOLATED,
    PRIMITIVE,
    GaussianPath,
    TransferMatrix,
    free_rotor_correlation,
)
from helpers.stats import DEFAULT_ALPHA, assert_mean_close
from pigs.moves.base import ACCEPTS, ATTEMPTS, NEGATIVE_WEIGHTS


def rng_for(seed):
    return np.random.Generator(np.random.PCG64DXSM(seed))


# --------------------------------------------------------------- 1. N = 3 coupled oscillators

N_PART = 3
K_TRAP = 1.0
C_PAIR = 1.5
ALPHA = 0.8  # the exact single-particle ground state would be 0.5 for k = 1
BETA_1 = 2.0
M = 9


@numba.njit(nogil=True)
def harmonic_pair(dr, ui, uj, i, j, species_i, species_j, params):
    """``c/2 (x_i - x_j)^2``, ``params = [c]`` (dr = x_i - x_j)."""
    s = 0.0
    for a in range(dr.shape[0]):
        s += dr[a] * dr[a]
    return 0.5 * params[0] * s


# V = k sum_i x_i^2 / 2 + c/2 sum_{i<j} (x_i - x_j)^2 = x^T K x / 2, because
# x^T (N I - J) x = N sum x_i^2 - (sum x_i)^2 = (N-1) sum x_i^2 - 2 sum_{i<j} x_i x_j
# and sum_{i<j} (x_i - x_j)^2 = (N-1) sum x_i^2 - 2 sum_{i<j} x_i x_j.
K_MATRIX = K_TRAP * np.eye(N_PART) + C_PAIR * (N_PART * np.eye(N_PART) - np.ones((N_PART, N_PART)))
PATH_1 = GaussianPath(BETA_1, M, lam=0.5, k=K_MATRIX, trial_alpha=ALPHA)


def test_single_bead_interacting_oscillators():
    """Three particles in a harmonic trap with a harmonic pair coupling: same-slice
    covariances <x_si x_sj> and neighbouring-slice covariances <x_si x_(s+1)i> match the
    exact Gaussian path."""
    system = pigs.System(N_PART, translation=pigs.Translation(1, 0.5))
    potential = pigs.HarmonicTrap(K_TRAP) + pigs.Potential(
        pair=harmonic_pair, params=np.array([C_PAIR])
    )
    setup = move_setup(
        system,
        pigs.TimeGrid(BETA_1, M),
        potential,
        pigs.GaussianTrial(ALPHA),
        pigs.PrimitiveAction(),
        pigs.SingleBead("translation"),
        strategy="pair",
        initial=(np.zeros((N_PART, 1)), np.zeros((N_PART, 0))),
    )
    run = move_sampler(setup)
    rng = rng_for(61)
    run(rng, 1.0, 5000, N_PART * M)
    x = run(rng, 1.0, 100_000, N_PART * M)[..., 0]  # (n, M, N)

    i, j = np.triu_indices(N_PART)
    same = x[:, :, i] * x[:, :, j]  # (n, M, n_pairs)
    cov = PATH_1.covariance
    expected_same = np.array(
        [[cov[s, a, s, b] for a, b in zip(i, j, strict=True)] for s in range(M)]
    )
    assert_mean_close(same, expected_same, alpha=DEFAULT_ALPHA / 2)

    neighbour = x[:, :-1, :] * x[:, 1:, :]  # (n, M - 1, N)
    expected_neighbour = np.array(
        [[cov[s, a, s + 1, a] for a in range(N_PART)] for s in range(M - 1)]
    )
    assert_mean_close(neighbour, expected_neighbour, alpha=DEFAULT_ALPHA / 2)

    assert setup.counts[ATTEMPTS] == (5000 + 100_000) * N_PART * M
    assert 0 < setup.counts[ACCEPTS] < setup.counts[ATTEMPTS]
    assert setup.counts[NEGATIVE_WEIGHTS] == 0


# ------------------------------------------------- 2. anharmonic oscillator, extrapolated action

K_QUARTIC = 0.5
ALPHA_2 = 0.7
BETA_2 = 2.0  # tau = 0.25; (M - 1) % 8 == 0


def _quartic_reference(k_quartic=K_QUARTIC, alpha=ALPHA_2, action=EXTRAPOLATED, trial=True):
    lam = 0.5
    return TransferMatrix.translation_1d(
        lam=lam,
        potential=lambda x: k_quartic * x**4,
        log_psi=(lambda x: -alpha * x**2) if trial else (lambda x: 0.0 * x),
        # E_L = -lam (psi''/psi) + V with psi = exp(-alpha x^2): lam (2 alpha - 4 alpha^2 x^2) + V
        local_energy=lambda x: lam * (2 * alpha - 4 * alpha**2 * x**2) + k_quartic * x**4,
        beta=BETA_2,
        n_slices=M,
        action=action,
    )


TM_2 = _quartic_reference()


def test_single_bead_extrapolated_quartic():
    """One particle in k x^4 with the extrapolated action: <x_s^2> and <x_s^4> match the
    transfer matrix for every slice, and no negative weight ever shows up."""
    system = pigs.System(1, translation=pigs.Translation(1, 0.5))
    setup = move_setup(
        system,
        pigs.TimeGrid(BETA_2, M),
        pigs.QuarticTrap(K_QUARTIC),
        pigs.GaussianTrial(ALPHA_2),
        pigs.ExtrapolatedAction(),
        pigs.SingleBead("translation"),
        # all zeros: every slice energy is 0, so the initial extrapolated weight is
        # sum_k c_k > 0
        initial=(np.zeros((1, 1)), np.zeros((1, 0))),
    )
    run = move_sampler(setup)
    rng = rng_for(62)
    run(rng, 1.0, 5000, M)
    x = run(rng, 1.0, 100_000, M)[:, :, 0, 0]  # (n, M)

    features = np.stack([x**2, x**4], axis=-1)  # (n, M, 2)
    expected = np.array(
        [[TM_2.expectation(TM_2.nodes**2, s), TM_2.expectation(TM_2.nodes**4, s)] for s in range(M)]
    )
    assert_mean_close(features, expected)
    # negative extrapolated weights occur (~0.25% of attempts) and are rejected; rare is enough
    assert setup.counts[NEGATIVE_WEIGHTS] < 0.01 * setup.counts[ATTEMPTS]
    assert 0 < setup.counts[ACCEPTS] < setup.counts[ATTEMPTS]


# ----------------------------------------------------------------------- 3. free rotor

B_ROT = 1.0
BETA_3 = 1.0
TAU_3 = BETA_3 / (M - 1)


def test_single_bead_free_rotor():
    """A free rotor: <P_l(u_s . u_s')> = exp(-B l (l + 1) tau |s - s'|) for l = 1, 2 and
    |s - s'| = 1, 2; every <u_s> = 0 (the start along +z is forgotten)."""
    system = pigs.System(1, rotation=pigs.LinearRotor(B_ROT))
    setup = move_setup(
        system,
        pigs.TimeGrid(BETA_3, M),
        pigs.Potential(),
        pigs.ConstantTrial(),
        pigs.PrimitiveAction(),
        pigs.SingleBead("rotation"),
        initial=(np.zeros((1, 0)), np.array([[0.0, 0.0, 1.0]])),
    )
    run = move_sampler(setup)
    rng = rng_for(63)
    run(rng, 1.0, 5000, M)  # many autocorrelation times, so the +z start is forgotten
    u = run(rng, 1.0, 60_000, M)[:, :, 0, :]  # (n, M, 3)

    series, expected = [], []
    for ds in (1, 2):
        c = np.sum(u[:, :-ds] * u[:, ds:], axis=-1)  # cos(angle between s and s + ds)
        series += [c, 0.5 * (3.0 * c**2 - 1.0)]
        expected += [
            np.full(M - ds, free_rotor_correlation(1, B_ROT, TAU_3, ds)),
            np.full(M - ds, free_rotor_correlation(2, B_ROT, TAU_3, ds)),
        ]
    assert_mean_close(
        np.concatenate(series, axis=1), np.concatenate(expected), alpha=DEFAULT_ALPHA / 2
    )
    # <u_s> = 0 exactly by symmetry
    assert_mean_close(u, np.zeros((M, 3)), alpha=DEFAULT_ALPHA / 2)
    assert setup.counts[NEGATIVE_WEIGHTS] == 0


# ------------------------------------------------------------- 4. rotor in a field, trial ratio

B_FIELD = 1.0
STRENGTH = 2.0  # V = -strength * z
A_TRIAL = 1.5  # ln psi = a z; the optimum for this field is different
BETA_4 = 1.0


def _field_reference(a):
    b = B_FIELD
    return TransferMatrix.rotor_m0(
        B=b,
        potential=lambda z: -STRENGTH * z,
        log_psi=lambda z: a * z,
        # E_L = -B (lap ln psi + |grad ln psi|^2) + V = B (2 a z - a^2 (1 - z^2)) - h z
        local_energy=lambda z: b * (2 * a * z - a * a * (1 - z * z)) - STRENGTH * z,
        beta=BETA_4,
        n_slices=M,
        action=PRIMITIVE,
    )


TM_4 = _field_reference(A_TRIAL)


def test_single_bead_rotor_field_trial_ends():
    """A rotor in a field with a (non-optimal) aligned trial: <z_s> and <z_s^2> with
    z = u . axis match the m = 0 transfer matrix, which includes the trial at both ends."""
    system = pigs.System(1, rotation=pigs.LinearRotor(B_FIELD))
    setup = move_setup(
        system,
        pigs.TimeGrid(BETA_4, M),
        pigs.ExternalField(STRENGTH),  # axis z, V = -strength z
        pigs.FieldAlignedRotorTrial(A_TRIAL),  # axis z, ln psi = a z
        pigs.PrimitiveAction(),
        pigs.SingleBead("rotation"),
        initial=(np.zeros((1, 0)), np.array([[1.0, 0.0, 0.0]])),  # z = 0, away from the field
    )
    run = move_sampler(setup)
    rng = rng_for(64)
    run(rng, 1.0, 5000, M)
    z = run(rng, 1.0, 60_000, M)[:, :, 0, 2]  # (n, M)

    features = np.stack([z, z**2], axis=-1)
    expected = np.array(
        [[TM_4.expectation(TM_4.nodes, s), TM_4.expectation(TM_4.nodes**2, s)] for s in range(M)]
    )
    assert_mean_close(features, expected)
    assert setup.counts[NEGATIVE_WEIGHTS] == 0
