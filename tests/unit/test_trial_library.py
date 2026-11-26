"""The built-in trial wavefunctions.

Constructors and validators, then the assembled C++ ``Trial`` (through the plugin) against
closed-form formulas and exact ground states (which exercise the value and derivative
functions). The references are re-implemented here, not taken from the code under test.
"""

import importlib
import math

import numpy as np
import pytest

from helpers.sphere import random_unit
from pigs import LinearRotor, OpenBoundary, PairGaussianTrial, PeriodicBox, System, Translation
from pigs.trial.library import (
    ExponentialTrial,
    FieldAlignedRotorTrial,
    GaussianTrial,
)

NO_U = np.zeros(0)


def sys_of(n=2, ndim=2, rotation=False, boundary=None):
    return System(
        n,
        translation=None if ndim == 0 else Translation(ndim, 1.0, boundary),
        rotation=LinearRotor(1.0) if rotation else None,
    )


def test_constructors_and_validators():
    """Bad parameters are rejected; Gaussian/Exponential/PairGaussian need translation and no
    periodic dimension; the rotor trial needs rotation and ignores the boundary; the kink of
    exp(-alpha |x|) rejects d = 1."""
    for cls in (GaussianTrial, ExponentialTrial):
        for bad in (-0.1, math.nan):
            with pytest.raises(ValueError, match="alpha"):
                cls(bad)
    np.testing.assert_allclose(
        FieldAlignedRotorTrial(-2.0, axis=[3.0, 0.0, 4.0]).params, [-2.0, 0.6, 0.0, 0.8]
    )
    with pytest.raises(ValueError, match="axis"):
        FieldAlignedRotorTrial(1.0, axis=[0.0, 0.0, 0.0])
    rotor_only = sys_of(2, ndim=0, rotation=True)
    for trial in (GaussianTrial(1.0), ExponentialTrial(1.0), PairGaussianTrial(0.2)):
        with pytest.raises(ValueError, match="translational"):
            trial.validate(rotor_only)
        trial.validate(sys_of(2, ndim=2))
        for boundary in (PeriodicBox(10.0), PeriodicBox([10.0, np.inf])):
            with pytest.raises(ValueError, match="discontinuous at the box edge"):
                trial.validate(sys_of(2, ndim=2, boundary=boundary))
    FieldAlignedRotorTrial(1.0).validate(sys_of(2, rotation=True, boundary=PeriodicBox(5.0)))
    with pytest.raises(ValueError, match="rotational"):
        FieldAlignedRotorTrial(1.0).validate(sys_of(2, ndim=2))
    GaussianTrial(1.0).validate(sys_of(2, ndim=1))
    with pytest.raises(ValueError, match="kink"):
        ExponentialTrial(1.0).validate(sys_of(2, ndim=1))


# ------------------------------------------------------ the C++ Trial, closed-form formulas


class _Evaluator:
    """The C++ ``Trial`` of ``trial`` over its plugin, with the boundary of ``system``."""

    def __init__(self, trial, system):
        boundary = system.translation.boundary if system.translation else OpenBoundary()
        self.plugin = importlib.import_module("pigs._plugins").trial_plugin(
            trial, boundary.build_kernels(max(system.ndim, 1))
        )
        self.trial = importlib.import_module("pigs._core").testing.Trial(self.plugin)


def build(trial, system):
    return _Evaluator(trial, system)


def kinetic(kernels, trial, x, u, lam, B):
    return kernels.trial.kinetic_local(x, u, lam, B, np.zeros(len(x), dtype=np.int64))


def log_ratio(kernels, trial, x, u, p, xp, up):
    return kernels.trial.log_ratio(x, u, p, xp, up, np.zeros(len(x), dtype=np.int64))


def test_single_dipole_formula():
    """kin = B a sum_i (2 u_z - a (1 - u_z^2)), and ln_trial = a (u_new,z - u_old,z)."""
    rng = np.random.default_rng(7)
    a, B, n = 1.2, 0.5, 3
    trial = FieldAlignedRotorTrial(a)
    k = build(trial, sys_of(n, ndim=0, rotation=True))
    x = np.zeros((n, 0))
    u = random_unit(rng, n)
    expected = B * a * sum(2 * ui[2] - a * (1 - ui[2] ** 2) for ui in u)
    got = kinetic(k, trial, x, u, np.zeros(n), np.full(n, B))
    assert got == pytest.approx(expected, rel=1e-12)
    up = random_unit(rng)
    assert log_ratio(k, trial, x, u, 0, np.zeros(0), up) == pytest.approx(a * (up[2] - u[0, 2]))


def test_gaussian_is_the_harmonic_oscillator_ground_state(d=3):
    """With alpha = sqrt(k / (8 lam)) and V = k r^2 / 2 the local energy V + kinetic_local
    is the constant N d sqrt(lam k / 2) at any configuration."""
    rng = np.random.default_rng(40 + d)
    n, k_trap, lam = 3, 1.7, 0.45
    trial = GaussianTrial(math.sqrt(k_trap / (8 * lam)))
    kern = build(trial, sys_of(n, ndim=d))
    x = np.zeros((n, d))
    for _ in range(2):
        x = 2.0 * rng.standard_normal((n, d))
        v = 0.5 * k_trap * np.sum(x**2)
        kin = kinetic(kern, trial, x, np.zeros((n, 0)), np.full(n, lam), np.zeros(n))
        assert v + kin == pytest.approx(n * d * math.sqrt(lam * k_trap / 2), rel=1e-10)
    xp = rng.standard_normal(d)
    expected_lr = -trial.params[0] * (xp @ xp - x[2] @ x[2])
    assert log_ratio(kern, trial, x, np.zeros((n, 0)), 2, xp, NO_U) == pytest.approx(expected_lr)


def test_exponential_is_the_hydrogen_like_ground_state():
    """With alpha = Z / (2 lam) and V = -Z / r in 3D the local energy is -N lam alpha^2."""
    rng = np.random.default_rng(8)
    n, z, lam = 3, 2.0, 0.6
    alpha = z / (2 * lam)
    trial = ExponentialTrial(alpha)
    kern = build(trial, sys_of(n, ndim=3))
    for _ in range(2):
        x = rng.standard_normal((n, 3))
        v = -z * np.sum(1 / np.linalg.norm(x, axis=1))
        kin = kinetic(kern, trial, x, np.zeros((n, 0)), np.full(n, lam), np.zeros(n))
        assert v + kin == pytest.approx(-n * lam * alpha**2, rel=1e-10)


def test_exponential_at_the_origin_gives_infinite_kinetic_unless_lam_is_zero():
    """A particle at r = 0 makes kinetic_local +inf if its lam > 0; with lam == 0 it is
    skipped and the total is the finite sum over the other particles."""
    alpha, n = 0.8, 3
    trial = ExponentialTrial(alpha)
    kern = build(trial, sys_of(n, ndim=3))
    x = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    u = np.zeros((n, 0))
    B = np.zeros(n)
    assert kinetic(kern, trial, x, u, np.full(n, 0.5), B) == math.inf
    lam = np.array([0.5, 0.0, 0.25])
    expected = sum(lam[i] * (2 * alpha / r - alpha**2) for i, r in ((0, 1.0), (2, 2.0)))
    assert kinetic(kern, trial, x, u, lam, B) == pytest.approx(expected, rel=1e-12)


def test_pair_gaussian_trial_is_the_exact_ground_state_of_two_coupled_oscillators():
    """V = x1^2/2 + x2^2/2 + gamma^2 (x1 - x2)^2 / 2, lam = 1/2, m = 1. The relative mode has
    omega = eta = sqrt(1 + 2 gamma^2) and the ground state is exp(-(x1^2 + x2^2)/2
    - (eta - 1)/4 (x1 - x2)^2), i.e. GaussianTrial(1/2) * PairGaussianTrial((eta - 1)/4),
    with E0 = (1 + eta)/2. So V + kinetic_local is constant; without the pair factor it is
    not."""
    gamma, lam = 0.7, 0.5
    eta = math.sqrt(1.0 + 2.0 * gamma**2)
    system = System(2, translation=Translation(1, lam, OpenBoundary()))
    exact = build(GaussianTrial(0.5) * PairGaussianTrial((eta - 1.0) / 4.0), system)
    no_pair = build(GaussianTrial(0.5), system)
    lam_arr, b_arr, u = np.full(2, lam), np.zeros(2), np.zeros((2, 0))
    rng = np.random.default_rng(2024)

    def local_energy(kernels, x):
        v = 0.5 * np.sum(x**2) + 0.5 * gamma**2 * (x[0, 0] - x[1, 0]) ** 2
        return v + kinetic(kernels, None, x, u, lam_arr, b_arr)

    spread = []
    for _ in range(4):
        x = 1.5 * rng.standard_normal((2, 1))
        assert local_energy(exact, x) == pytest.approx((1.0 + eta) / 2.0, abs=1e-12, rel=0)
        spread.append(local_energy(no_pair, x))
    assert np.ptp(spread) > 1e-3
