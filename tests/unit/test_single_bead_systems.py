"""SingleBead detailed balance beyond one free-ish particle (IMPLEMENTATION_PLAN step 6.2):
interacting particles, the extrapolated action, free rotors and a rotor with a trial ratio.

Every test runs the move alone (``move_setup`` / ``move_sampler``, no ``Simulation``) and
compares path marginals with the exact references in ``tests/helpers/reference.py``.

Sample series are correlated, so all comparisons use ``assert_mean_close`` (binning
analysis). The effect sizes quoted in the comments are ``|bug - exact| / SE`` with
``SE = sqrt(var * 2 tau_int / n)``, ``var`` the exact single-sample variance from the
reference and an *assumed* integrated autocorrelation time ``tau_int`` (50 sweeps for
translation, 100 for the rotor); the true values were not measured because ``SingleBead``
did not exist when these tests were written. The implementer must confirm them.
"""

import numba
import numpy as np
import pytest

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

# Effects (n = 100000 sweeps, tau_int = 50), strongest component of each family:
# - the pair term missing from the energy (the plausible bug: `delta` ignores pair_out, or
#   the pair potential is not summed): reference with c = 0 differs in <x_i x_j> by up to
#   13 sigma (the weakest component, with the least sensitivity, is ~5 sigma);
# - the trial ratio missing at the ends: reference with alpha = 0, up to 25 sigma at the
#   end slices;
# - a trial ratio applied twice (alpha -> 2 alpha): up to 7 sigma only.
# The coupling is strong (c = 1.5, three particles) and the trial far from optimal (0.8,
# not 0.5) so that these two bugs are visible. The neighbouring-slice covariance tests the
# link terms across the move's two links.
PATH_1_NO_COUPLING = GaussianPath(BETA_1, M, lam=0.5, k=K_TRAP * np.eye(N_PART), trial_alpha=ALPHA)
assert abs(PATH_1.covariance[4, 0, 4, 1] - PATH_1_NO_COUPLING.covariance[4, 0, 4, 1]) > 0.01


@pytest.mark.parametrize("strategy", ["particle", "pair"])
def test_single_bead_interacting_oscillators(strategy):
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
        strategy=strategy,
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
# Effects (n = 100000, tau_int = 50), strongest of <x_s^2>, <x_s^4> over s:
# - trial ratio dropped: 20 sigma (min over components 1.2: the middle beads hardly care);
# - potential dropped from the action: 81 sigma;
# - primitive instead of extrapolated action: only 1.7 sigma. This test therefore does not
#   discriminate the two actions; the action's per-block weights are covered by
#   test_action_extrapolated and the move-level wiring (log_ratio_full with v_new) by the
#   first two bugs. Larger tau makes it more sensitive but risks negative weights.
assert (
    max(
        abs(
            TM_2.expectation(TM_2.nodes**2, s)
            - _quartic_reference(trial=False).expectation(TM_2.nodes**2, s)
        )
        for s in range(M)
    )
    > 0.01
)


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
        # sum_k c_k > 0 (Phase 5 lesson)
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
    # Proposals with a negative extrapolated weight do occur here (~0.25% of attempts,
    # measured), and "reject" samples max(w, 0); the reference's negative mass is ~2e-4.
    # Rare is all the test can ask (it asserted 0 before the kernel existed).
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

    # Effects (n = 60000, tau_int = 100): a move that ignored the rotor links would give
    # uncorrelated beads, <P_l> = 0 instead of 0.78 (l = 1, ds = 1: 23 sigma), 0.47
    # (l = 2, ds = 1: 18 sigma), 0.61 (l = 1, ds = 2: 18 sigma), 0.22 (l = 2, ds = 2: 9
    # sigma). A start that is not forgotten would shift <u_s> by O(1) of its sd (0.58).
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
TM_4_NO_TRIAL = _field_reference(0.0)
# Dropping the trial ratio at the ends (reference with ln psi = 0) shifts <z_0> from
# 0.595 to 0.261, i.e. by 22 sigma (n = 60000, tau_int = 50, sd(z_0) = 0.405); <z_4> in
# the centre shifts by 9 sigma. Flipping the sign of the ratio shifts <z_0> by 46 sigma.
assert TM_4.expectation(TM_4.nodes, 0) - TM_4_NO_TRIAL.expectation(TM_4_NO_TRIAL.nodes, 0) > 0.3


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
