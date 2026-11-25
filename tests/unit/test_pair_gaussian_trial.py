"""Tests for ``pigs.PairGaussianTrial`` (``ln Psi = -c sum_{i<j} |x_i - x_j|^2``).

Compiled setups: two ``check_trial`` runs (module-scoped, one per trial/system) and one
set of trial kernels for the exactness test; the direct pair-function calls compile two
small functions. The local energy is evaluated through ``make_trial_kernels`` (no sweep).
"""

import math

import numpy as np
import pytest

import pigs
from pigs import OpenBoundary, PeriodicBox, System, Translation
from pigs.testing import check_trial
from pigs.trial.kernels import make_trial_kernels

NO_U = np.zeros(0)


def open_system(n, ndim, lam=1.0):
    return System(n, translation=Translation(ndim, lam, OpenBoundary()))


# --- check_trial -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("n", "ndim", "c"),
    [(2, 1, 0.35), (3, 3, -0.15)],
    ids=["1d-N2-attractive", "3d-N3-repulsive"],
)
def test_check_trial_passes(n, ndim, c):
    """The contract checker accepts the trial for both signs of c (one setup each)."""
    check_trial(
        pigs.PairGaussianTrial(c), open_system(n, ndim), np.random.default_rng(12), n_trials=20
    )


# --- construction and hand computation ---------------------------------------------------


def test_construction_and_hand_values():
    """params = [c]; for dr = (0.5, -1, 2) and c = 0.3: value -c|dr|^2 = -1.575, gradient
    -2 c dr, Laplacian -2 c d = -1.8, and no orientation dependence."""
    trial = pigs.PairGaussianTrial(0.3)
    assert trial.has_pair
    assert not trial.has_one_body
    assert trial.params.dtype == np.float64
    np.testing.assert_array_equal(trial.params, [0.3])
    assert trial.name == "PairGaussianTrial"
    dr = np.array([0.5, -1.0, 2.0])
    value = trial.pair(dr, NO_U, NO_U, 0, 1, 0, 0, trial.params)
    assert value == pytest.approx(-1.575, rel=1e-14)
    # symmetric under dr -> -dr
    assert trial.pair(-dr, NO_U, NO_U, 1, 0, 0, 0, trial.params) == pytest.approx(value)
    grad_dr, grad_ui, grad_uj = np.zeros(3), np.zeros(0), np.zeros(0)
    laps = trial.pair_derivs(dr, NO_U, NO_U, 0, 1, 0, 0, trial.params, grad_dr, grad_ui, grad_uj)
    np.testing.assert_allclose(grad_dr, [-0.3, 0.6, -1.2], rtol=1e-14)
    assert laps == pytest.approx((-1.8, 0.0, 0.0), rel=1e-14)
    # the derivative function adds into the gradient
    trial.pair_derivs(dr, NO_U, NO_U, 0, 1, 0, 0, trial.params, grad_dr, grad_ui, grad_uj)
    np.testing.assert_allclose(grad_dr, [-0.6, 1.2, -2.4], rtol=1e-14)


# --- validation --------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_c_raises(bad):
    with pytest.raises(ValueError, match="c"):
        pigs.PairGaussianTrial(bad)


def test_any_finite_c_is_accepted():
    for c in (-2.0, 0.0, 1e-3, 5.0):
        np.testing.assert_array_equal(pigs.PairGaussianTrial(c).params, [c])


def test_validate_periodic_and_missing_translation():
    """Like GaussianTrial: any periodic dimension is rejected (the minimum-image Gaussian is
    not smooth at L/2), and a system without translation is rejected."""
    trial = pigs.PairGaussianTrial(0.2)
    trial.validate(open_system(2, 2))
    for boundary in (PeriodicBox(10.0), PeriodicBox([10.0, np.inf])):
        system = System(2, translation=Translation(2, 1.0, boundary))
        with pytest.raises(ValueError, match="discontinuous at the box edge"):
            trial.validate(system)
    rotor_only = System(2, rotation=pigs.LinearRotor(1.0))
    with pytest.raises(ValueError, match="translational"):
        trial.validate(rotor_only)


# --- exactness ---------------------------------------------------------------------------


def test_exact_ground_state_of_two_coupled_oscillators():
    """V = x1^2/2 + x2^2/2 + gamma^2 (x1 - x2)^2 / 2, lam = 1/2, m = 1. In R, r = (x1 +- x2) /
    sqrt 2 the relative mode has omega = eta = sqrt(1 + 2 gamma^2) and the ground state is
    exp(-R^2/2 - eta r^2/2) = exp(-(x1^2 + x2^2)/2 - (eta - 1)/4 (x1 - x2)^2), i.e.
    GaussianTrial(1/2) * PairGaussianTrial((eta - 1)/4), with E0 = (1 + eta)/2. So
    V + kinetic_local is constant (zero variance); with c = 0 it is not."""
    gamma = 0.7
    eta = math.sqrt(1.0 + 2.0 * gamma**2)
    e0 = (1.0 + eta) / 2.0
    lam = 0.5
    trial = pigs.GaussianTrial(0.5) * pigs.PairGaussianTrial((eta - 1.0) / 4.0)
    system = open_system(2, 1, lam)
    kernels = make_trial_kernels(trial, OpenBoundary().build_kernels(1))
    species = np.zeros(2, dtype=np.int64)
    lam_arr, b_arr = np.full(2, lam), np.zeros(2)
    u = np.zeros((2, 0))
    rng = np.random.default_rng(2024)

    def local_energy(x, params):
        v = 0.5 * np.sum(x**2) + 0.5 * gamma**2 * (x[0, 0] - x[1, 0]) ** 2
        return v + kernels.kinetic_local(x, u, lam_arr, b_arr, species, params)

    trial.validate(system)
    spread_c0 = []
    for _ in range(8):
        x = 1.5 * rng.standard_normal((2, 1))
        assert local_energy(x, trial.params) == pytest.approx(e0, abs=1e-12, rel=0)
        # A product's params are a tuple with one entry per term: (alpha array, c array).
        c0 = (trial.params[0], np.zeros(1))
        spread_c0.append(local_energy(x, c0))
    assert np.ptp(spread_c0) > 1e-3


# --- export ------------------------------------------------------------------------------


def test_exported():
    assert "PairGaussianTrial" in pigs.__all__
    assert isinstance(pigs.PairGaussianTrial(0.1), pigs.TrialWavefunction)
