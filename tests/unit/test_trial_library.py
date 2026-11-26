"""The built-in trial wavefunctions.

The formula functions are tested directly (values, derivatives against central differences
computed here), then the classes, then the assembled C++ ``Trial`` (through the plugin)
against closed-form formulas and exact ground states. The references are re-implemented
here from the formulas, not taken from the code under test.
"""

import importlib
import math

import numpy as np
import pytest

from helpers.sphere import frame, random_unit
from pigs import LinearRotor, OpenBoundary, PairGaussianTrial, PeriodicBox, System, Translation
from pigs.trial.library import (
    ExponentialTrial,
    FieldAlignedRotorTrial,
    GaussianTrial,
    aligned_log,
    aligned_log_derivs,
    exponential_log,
    exponential_log_derivs,
    gaussian_log,
    gaussian_log_derivs,
)

NO_U = np.zeros(0)
NO_X = np.zeros(0)
H = 1e-4


def sys_of(n=2, ndim=2, rotation=False, boundary=None):
    return System(
        n,
        translation=None if ndim == 0 else Translation(ndim, 1.0, boundary),
        rotation=LinearRotor(1.0) if rotation else None,
    )


# ------------------------------------------------------------- reference derivatives


def fd_x(value, x):
    """Gradient and Laplacian of ``value(x)`` by central differences."""
    x = np.asarray(x, dtype=float)
    f0 = value(x)
    grad = np.zeros_like(x)
    lap = 0.0
    for a in range(x.size):
        step = np.zeros_like(x)
        step[a] = H
        fp, fm = value(x + step), value(x - step)
        grad[a] = (fp - fm) / (2 * H)
        lap += (fp + fm - 2 * f0) / H**2
    return grad, lap


def fd_u(value, u):
    """Tangential gradient (as a 3-vector) and Laplace-Beltrami of ``value(u)``, by
    central differences along geodesics ``u cos t + e sin t`` in two tangent directions."""
    f0 = value(u)
    grad = np.zeros(3)
    lap = 0.0
    for e in frame(u):
        fp = value(u * math.cos(H) + e * math.sin(H))
        fm = value(u * math.cos(H) - e * math.sin(H))
        grad += (fp - fm) / (2 * H) * e
        lap += (fp + fm - 2 * f0) / H**2
    return grad, lap


def test_formula_values():
    """The three value functions give -alpha r^2, -alpha r and a n.u."""
    x = np.array([1.0, -2.0, 2.0])
    assert gaussian_log(x, NO_U, 0, 0, np.array([0.5])) == pytest.approx(-0.5 * 9.0)
    assert exponential_log(x, NO_U, 0, 0, np.array([0.5])) == pytest.approx(-0.5 * 3.0)
    u = np.array([0.6, 0.0, 0.8])
    n = np.array([0.0, 0.6, 0.8])
    assert aligned_log(NO_X, u, 0, 0, np.array([2.0, *n])) == pytest.approx(2.0 * 0.64)


# ------------------------------------------------- derivatives against central differences


@pytest.mark.parametrize(("log", "derivs", "d"), [
    (gaussian_log, gaussian_log_derivs, 1),
    (gaussian_log, gaussian_log_derivs, 3),
    (exponential_log, exponential_log_derivs, 2),
    (exponential_log, exponential_log_derivs, 3),
])  # fmt: skip
def test_position_derivs_match_central_differences_and_add_to_the_buffer(log, derivs, d):
    rng = np.random.default_rng(20 + d)
    x = rng.standard_normal(d) + 1.0
    params = np.array([0.9])
    grad_fd, lap_fd = fd_x(lambda y: log(y, NO_U, 0, 0, params), x)
    start = rng.standard_normal(d)
    gx = start.copy()
    lap_x, lap_u = derivs(x, NO_U, 0, 0, params, gx, np.zeros(0))
    np.testing.assert_allclose(gx - start, grad_fd, rtol=1e-6, atol=1e-6)
    assert lap_x == pytest.approx(lap_fd, rel=1e-6, abs=1e-5)
    assert lap_u == 0.0


def test_aligned_derivs_match_geodesic_differences_and_are_tangent():
    """The tangential gradient and Laplace-Beltrami agree with geodesic differences of
    aligned_log (the flat-space values, grad = a n and lap = 0, would not)."""
    rng = np.random.default_rng(4)
    for _ in range(5):
        u = random_unit(rng)
        n = random_unit(rng)
        params = np.array([1.4, *n])
        grad_fd, lap_fd = fd_u(lambda v, q=params: aligned_log(NO_X, v, 0, 0, q), u)
        gu = np.zeros(3)
        _, lap_u = aligned_log_derivs(NO_X, u, 0, 0, params, np.zeros(0), gu)
        np.testing.assert_allclose(gu, grad_fd, rtol=1e-6, atol=1e-6)
        assert lap_u == pytest.approx(lap_fd, rel=1e-6, abs=1e-6)
        assert abs(gu @ u) < 1e-14


def test_exponential_origin_branch():
    """At r == 0: nothing is added and the Laplacian is -inf (alpha > 0) or 0 (alpha == 0)."""
    gx = np.array([1.0, 2.0, 3.0])
    lap_x, lap_u = exponential_log_derivs(np.zeros(3), NO_U, 0, 0, np.array([0.7]), gx, NO_U)
    np.testing.assert_array_equal(gx, [1.0, 2.0, 3.0])
    assert lap_x == -math.inf
    assert lap_u == 0.0
    assert exponential_log_derivs(np.zeros(3), NO_U, 0, 0, np.array([0.0]), gx, NO_U) == (0.0, 0.0)


# ------------------------------------------------------------------------------ classes


def test_constructors_reject_bad_parameters():
    for cls in (GaussianTrial, ExponentialTrial):
        np.testing.assert_array_equal(cls(0.5).params, [0.5])
        for bad in (-0.1, math.nan, math.inf):
            with pytest.raises(ValueError, match="alpha"):
                cls(bad)
        with pytest.raises(TypeError, match="alpha"):
            cls("x")  # type: ignore[arg-type]  # the wrong type is the test
    np.testing.assert_allclose(
        FieldAlignedRotorTrial(-2.0, axis=[3.0, 0.0, 4.0]).params, [-2.0, 0.6, 0.0, 0.8]
    )
    with pytest.raises(ValueError, match="a must be finite"):
        FieldAlignedRotorTrial(math.nan)
    for bad_axis in ([0.0, 0.0, 0.0], [np.nan, 0.0, 1.0], [1.0, 0.0]):
        with pytest.raises(ValueError, match="axis"):
            FieldAlignedRotorTrial(1.0, axis=bad_axis)


def test_validators_translation_rotation_and_periodicity():
    """Gaussian/Exponential need translation and reject any periodic dimension; the rotor
    trial needs rotation but does not care about the boundary; the kink of exp(-alpha |x|)
    in d = 1 makes ExponentialTrial reject d = 1."""
    rotor_only = sys_of(2, ndim=0, rotation=True)
    translation_only = sys_of(2, ndim=2)
    for cls in (GaussianTrial, ExponentialTrial):
        with pytest.raises(ValueError, match="translational"):
            cls(1.0).validate(rotor_only)
        cls(1.0).validate(translation_only)
        for boundary in (PeriodicBox(10.0), PeriodicBox([10.0, np.inf])):
            with pytest.raises(ValueError, match="discontinuous at the box edge"):
                cls(1.0).validate(sys_of(2, ndim=2, boundary=boundary))
    FieldAlignedRotorTrial(1.0).validate(rotor_only)
    FieldAlignedRotorTrial(1.0).validate(
        sys_of(2, ndim=2, rotation=True, boundary=PeriodicBox(5.0))
    )
    with pytest.raises(ValueError, match="rotational"):
        FieldAlignedRotorTrial(1.0).validate(translation_only)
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


def test_quartic_oscillator_formula():
    """Quartic trap with a Gaussian trial: kin = -2 a lam sum_i (2 a |x_i|^2 - 3), and
    ln_trial = -a (|x_new|^2 - |x_old|^2)."""
    rng = np.random.default_rng(5)
    a, lam, n = 0.8, 0.6, 4
    trial = GaussianTrial(a)
    k = build(trial, sys_of(n, ndim=3))
    x = rng.standard_normal((n, 3))
    u = np.zeros((n, 0))
    expected = -2 * a * lam * sum(2 * a * (xi @ xi) - 3.0 for xi in x)
    got = kinetic(k, trial, x, u, np.full(n, lam), np.zeros(n))
    assert got == pytest.approx(expected, rel=1e-12)
    xp = rng.standard_normal(3)
    expected_lr = -a * (xp @ xp - x[2] @ x[2])
    assert log_ratio(k, trial, x, u, 2, xp, NO_U) == pytest.approx(expected_lr, rel=1e-12)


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


@pytest.mark.parametrize("d", [1, 3])
def test_gaussian_is_the_harmonic_oscillator_ground_state(d):
    """With alpha = sqrt(k / (8 lam)) and V = k r^2 / 2 the local energy V + kinetic_local
    is the constant N d sqrt(lam k / 2) at any configuration."""
    rng = np.random.default_rng(40 + d)
    n, k_trap, lam = 3, 1.7, 0.45
    trial = GaussianTrial(math.sqrt(k_trap / (8 * lam)))
    kern = build(trial, sys_of(n, ndim=d))
    for _ in range(3):
        x = 2.0 * rng.standard_normal((n, d))
        v = 0.5 * k_trap * np.sum(x**2)
        kin = kinetic(kern, trial, x, np.zeros((n, 0)), np.full(n, lam), np.zeros(n))
        assert v + kin == pytest.approx(n * d * math.sqrt(lam * k_trap / 2), rel=1e-10)


def test_exponential_is_the_hydrogen_like_ground_state():
    """With alpha = Z / (2 lam) and V = -Z / r in 3D the local energy is -N lam alpha^2."""
    rng = np.random.default_rng(8)
    n, z, lam = 3, 2.0, 0.6
    alpha = z / (2 * lam)
    trial = ExponentialTrial(alpha)
    kern = build(trial, sys_of(n, ndim=3))
    for _ in range(3):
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


# ------------------------------------------------------------------- PairGaussianTrial


def test_pair_gaussian_trial_validation():
    """Non-finite c is rejected; like GaussianTrial a periodic dimension or a missing
    translation is rejected (the minimum-image Gaussian is not smooth at L/2)."""
    for bad in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="c"):
            PairGaussianTrial(bad)
    trial = PairGaussianTrial(0.2)
    trial.validate(sys_of(2, ndim=2))
    for boundary in (PeriodicBox(10.0), PeriodicBox([10.0, np.inf])):
        with pytest.raises(ValueError, match="discontinuous at the box edge"):
            trial.validate(sys_of(2, ndim=2, boundary=boundary))
    with pytest.raises(ValueError, match="translational"):
        trial.validate(sys_of(2, ndim=0, rotation=True))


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
    for _ in range(8):
        x = 1.5 * rng.standard_normal((2, 1))
        assert local_energy(exact, x) == pytest.approx((1.0 + eta) / 2.0, abs=1e-12, rel=0)
        spread.append(local_energy(no_pair, x))
    assert np.ptp(spread) > 1e-3
