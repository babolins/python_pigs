"""Tests for the built-in trial wavefunctions (Phase 4, team C).

The formula functions are tested directly (values, analytic derivatives, central
differences computed here), then the classes, then the assembled kernels through
``make_trial_kernels`` against the legacy Fortran formulas and exact ground states. The
references are re-implemented here from the formulas, not taken from the code under test.
"""

import math

import numpy as np
import pytest

from helpers.sphere import frame, random_unit
from pigs import LinearRotor, OpenBoundary, PeriodicBox, System, Translation
from pigs.trial.kernels import make_trial_kernels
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


# ------------------------------------------------------------------------------ values


def test_formula_values():
    """The three value functions give -alpha r^2, -alpha r and a n.u."""
    x = np.array([1.0, -2.0, 2.0])
    assert gaussian_log(x, NO_U, 0, 0, np.array([0.5])) == pytest.approx(-0.5 * 9.0)
    assert exponential_log(x, NO_U, 0, 0, np.array([0.5])) == pytest.approx(-0.5 * 3.0)
    u = np.array([0.6, 0.0, 0.8])
    n = np.array([0.0, 0.6, 0.8])
    params = np.array([2.0, *n])
    assert aligned_log(NO_X, u, 0, 0, params) == pytest.approx(2.0 * 0.64)


# ---------------------------------------------------------------- analytic derivatives


@pytest.mark.parametrize("d", [1, 2, 3])
def test_gaussian_derivs_analytic_and_additive(d):
    """grad_x += -2 alpha x, returns (-2 alpha d, 0); the buffer is added to; u untouched."""
    rng = np.random.default_rng(d)
    x = rng.standard_normal(d)
    u = random_unit(rng)
    alpha = 0.7
    gx = rng.standard_normal(d)
    gx0 = gx.copy()
    gu = np.array([1.0, 2.0, 3.0])
    lap_x, lap_u = gaussian_log_derivs(x, u, 0, 0, np.array([alpha]), gx, gu)
    np.testing.assert_allclose(gx, gx0 - 2 * alpha * x, rtol=1e-12)
    np.testing.assert_array_equal(gu, [1.0, 2.0, 3.0])
    assert lap_x == pytest.approx(-2 * alpha * d)
    assert lap_u == 0.0


@pytest.mark.parametrize("d", [2, 3])
def test_exponential_derivs_analytic_and_additive(d):
    """grad_x += -alpha x / r, returns (-alpha (d-1) / r, 0); the buffer is added to."""
    rng = np.random.default_rng(10 + d)
    x = rng.standard_normal(d)
    r = np.linalg.norm(x)
    alpha = 1.3
    gx = rng.standard_normal(d)
    gx0 = gx.copy()
    gu = np.zeros(0)
    lap_x, lap_u = exponential_log_derivs(x, NO_U, 0, 0, np.array([alpha]), gx, gu)
    np.testing.assert_allclose(gx, gx0 - alpha * x / r, rtol=1e-12)
    assert lap_x == pytest.approx(-alpha * (d - 1) / r)
    assert lap_u == 0.0


def test_aligned_derivs_analytic_tangent_and_additive():
    """grad_u += a (n - c u), which is tangent; returns (0, -2 a c); the buffer is added to."""
    rng = np.random.default_rng(3)
    u = random_unit(rng)
    n = random_unit(rng)
    a = -1.7
    c = n @ u
    gu = rng.standard_normal(3)
    gu0 = gu.copy()
    gx = np.zeros(0)
    lap_x, lap_u = aligned_log_derivs(NO_X, u, 0, 0, np.array([a, *n]), gx, gu)
    np.testing.assert_allclose(gu, gu0 + a * (n - c * u), rtol=1e-12)
    assert lap_x == 0.0
    assert lap_u == pytest.approx(-2 * a * c)
    # starting from zero, the added gradient is tangent
    g = np.zeros(3)
    aligned_log_derivs(NO_X, u, 0, 0, np.array([a, *n]), gx, g)
    assert abs(g @ u) < 1e-14


# ------------------------------------------------------------------ central differences


@pytest.mark.parametrize("d", [1, 2, 3])
def test_gaussian_derivs_match_central_differences(d):
    """The Gaussian gradient and Laplacian agree with differences of gaussian_log."""
    rng = np.random.default_rng(20 + d)
    x = rng.standard_normal(d)
    params = np.array([0.9])
    grad_fd, lap_fd = fd_x(lambda y: gaussian_log(y, NO_U, 0, 0, params), x)
    gx = np.zeros(d)
    lap_x, _ = gaussian_log_derivs(x, NO_U, 0, 0, params, gx, np.zeros(0))
    np.testing.assert_allclose(gx, grad_fd, rtol=1e-6, atol=1e-6)
    assert lap_x == pytest.approx(lap_fd, rel=1e-6, abs=1e-6)


@pytest.mark.parametrize("d", [2, 3])
def test_exponential_derivs_match_central_differences(d):
    """The Exponential gradient and Laplacian agree with differences of exponential_log."""
    rng = np.random.default_rng(30 + d)
    x = rng.standard_normal(d) + 1.0
    params = np.array([1.1])
    grad_fd, lap_fd = fd_x(lambda y: exponential_log(y, NO_U, 0, 0, params), x)
    gx = np.zeros(d)
    lap_x, _ = exponential_log_derivs(x, NO_U, 0, 0, params, gx, np.zeros(0))
    np.testing.assert_allclose(gx, grad_fd, rtol=1e-6, atol=1e-6)
    assert lap_x == pytest.approx(lap_fd, rel=1e-6, abs=1e-5)


def test_aligned_derivs_match_geodesic_differences():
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


# ------------------------------------------------------------------------ r = 0 and small r


def test_exponential_origin_branch():
    """At r == 0: nothing is added and the Laplacian is -inf (alpha > 0) or 0 (alpha == 0)."""
    gx = np.array([1.0, 2.0, 3.0])
    lap_x, lap_u = exponential_log_derivs(np.zeros(3), NO_U, 0, 0, np.array([0.7]), gx, NO_U)
    np.testing.assert_array_equal(gx, [1.0, 2.0, 3.0])
    assert lap_x == -math.inf
    assert lap_u == 0.0
    assert exponential_log_derivs(np.zeros(3), NO_U, 0, 0, np.array([0.0]), gx, NO_U) == (0.0, 0.0)
    np.testing.assert_array_equal(gx, [1.0, 2.0, 3.0])


def test_exponential_is_finite_for_small_r():
    """At r = 1e-8 the value and derivatives are finite and follow the formulas."""
    r = 1e-8
    x = np.array([r, 0.0, 0.0])
    gx = np.zeros(3)
    alpha = 0.7
    params = np.array([alpha])
    assert exponential_log(x, NO_U, 0, 0, params) == pytest.approx(-alpha * r)
    lap_x, _ = exponential_log_derivs(x, NO_U, 0, 0, params, gx, NO_U)
    np.testing.assert_allclose(gx, [-alpha, 0.0, 0.0])
    assert math.isfinite(lap_x)
    assert lap_x == pytest.approx(-2 * alpha / r)


# ------------------------------------------------------------------------------ classes


def test_gaussian_and_exponential_params_names_and_errors():
    """params is a float64 [alpha] array, name is the class name, bad alpha is rejected."""
    for cls in (GaussianTrial, ExponentialTrial):
        t = cls(0.5)
        assert t.params.dtype == np.float64
        np.testing.assert_array_equal(t.params, [0.5])
        assert t.name == cls.__name__
        assert t.has_one_body
        assert not t.has_pair
        assert cls(0.0).params[0] == 0.0
        for bad in (-0.1, math.nan, math.inf):
            with pytest.raises(ValueError, match="alpha"):
                cls(bad)
        with pytest.raises(TypeError, match="alpha"):
            cls("x")  # type: ignore[arg-type]  # the wrong type is the test


def test_field_aligned_params_axis_names_and_errors():
    """params is [a, n] with n normalised (default z); a may be negative; bad input fails."""
    t = FieldAlignedRotorTrial(1.5)
    assert t.params.dtype == np.float64
    np.testing.assert_allclose(t.params, [1.5, 0.0, 0.0, 1.0])
    assert t.name == "FieldAlignedRotorTrial"
    assert t.has_one_body
    assert not t.has_pair
    np.testing.assert_allclose(
        FieldAlignedRotorTrial(-2.0, axis=[3.0, 0.0, 4.0]).params, [-2.0, 0.6, 0.0, 0.8]
    )
    for bad in (math.nan, math.inf):
        with pytest.raises(ValueError, match="a must be finite"):
            FieldAlignedRotorTrial(bad)
    for bad_axis in ([0.0, 0.0, 0.0], [np.nan, 0.0, 1.0], [1.0, 0.0]):
        with pytest.raises(ValueError, match="axis"):
            FieldAlignedRotorTrial(1.0, axis=bad_axis)


def test_validators_translation_rotation_and_periodicity():
    """Gaussian/Exponential need translation and reject any periodic dimension; the rotor
    trial needs rotation but does not care about the boundary."""
    rotor_only = sys_of(2, ndim=0, rotation=True)
    translation_only = sys_of(2, ndim=2)
    for cls in (GaussianTrial, ExponentialTrial):
        with pytest.raises(ValueError, match="translational"):
            cls(1.0).validate(rotor_only)
        cls(1.0).validate(translation_only)
        cls(1.0).validate(sys_of(2, ndim=3, rotation=True))
        for boundary in (PeriodicBox(10.0), PeriodicBox([10.0, np.inf])):
            with pytest.raises(ValueError, match="discontinuous at the box edge"):
                cls(1.0).validate(sys_of(2, ndim=2, boundary=boundary))
    FieldAlignedRotorTrial(1.0).validate(rotor_only)
    FieldAlignedRotorTrial(1.0).validate(
        sys_of(2, ndim=2, rotation=True, boundary=PeriodicBox(5.0))
    )
    with pytest.raises(ValueError, match="rotational"):
        FieldAlignedRotorTrial(1.0).validate(translation_only)


def test_gaussian_accepts_one_dimension_exponential_does_not():
    """The kink of exp(-alpha |x|) at 0 in d = 1 is a delta in the Laplacian, so
    ExponentialTrial rejects d = 1 (message mentions kink and delta); Gaussian accepts it."""
    one_d = sys_of(2, ndim=1)
    GaussianTrial(1.0).validate(one_d)
    with pytest.raises(ValueError, match="kink"):
        ExponentialTrial(1.0).validate(one_d)
    with pytest.raises(ValueError, match="delta"):
        ExponentialTrial(1.0).validate(one_d)
    ExponentialTrial(1.0).validate(sys_of(2, ndim=2))


# ------------------------------------------------------------- kernels, legacy formulas


def build(trial, system):
    """Kernels of ``trial`` with the boundary of ``system`` (as ``energy_setup`` does)."""
    boundary = system.translation.boundary if system.translation else OpenBoundary()
    return make_trial_kernels(trial, boundary.build_kernels(max(system.ndim, 1)))


def kinetic(kernels, trial, x, u, lam, B):
    species = np.zeros(len(x), dtype=np.int64)
    return kernels.kinetic_local(x, u, lam, B, species, trial.params)


def log_ratio(kernels, trial, x, u, p, xp, up):
    species = np.zeros(len(x), dtype=np.int64)
    work = np.empty(x.shape[1])
    return kernels.log_ratio(x, u, p, xp, up, species, trial.params, work)


def test_legacy_quartic_oscillator():
    """quartic_oscillator.f90: kin = -2 a lam sum_i (2 a |x_i|^2 - 3), and
    ln_trial = -a (|x_new|^2 - |x_old|^2)."""
    rng = np.random.default_rng(5)
    a, lam, n = 0.8, 0.6, 4
    trial = GaussianTrial(a)
    system = sys_of(n, ndim=3)
    k = build(trial, system)
    x = rng.standard_normal((n, 3))
    u = np.zeros((n, 0))
    expected = -2 * a * lam * sum(2 * a * (xi @ xi) - 3.0 for xi in x)
    got = kinetic(k, trial, x, u, np.full(n, lam), np.zeros(n))
    assert got == pytest.approx(expected, rel=1e-12)
    xp = rng.standard_normal(3)
    expected_lr = -a * (xp @ xp - x[2] @ x[2])
    assert log_ratio(k, trial, x, u, 2, xp, NO_U) == pytest.approx(expected_lr, rel=1e-12)


def test_legacy_iso_harmonic_oscillator():
    """iso_harmonic_oscillator.f90: kin() sums both ends, a lam/2 sum_i (2/r_i1 + 2/r_iN
    - 2a), which is the mean of the two ends' kinetic_local; ln_trial = -a (|x_new| - |x_old|)."""
    rng = np.random.default_rng(6)
    a, lam, n = 0.9, 0.7, 3
    trial = ExponentialTrial(a)
    system = sys_of(n, ndim=3)
    k = build(trial, system)
    x1 = rng.standard_normal((n, 3))
    xn = rng.standard_normal((n, 3))
    u = np.zeros((n, 0))
    r1 = np.linalg.norm(x1, axis=1)
    rn = np.linalg.norm(xn, axis=1)
    legacy = a * lam / 2 * sum(2 / r1[i] + 2 / rn[i] - 2 * a for i in range(n))
    lam_arr, B = np.full(n, lam), np.zeros(n)
    mean = 0.5 * (kinetic(k, trial, x1, u, lam_arr, B) + kinetic(k, trial, xn, u, lam_arr, B))
    assert mean == pytest.approx(legacy, rel=1e-12)
    xp = rng.standard_normal(3)
    expected_lr = -a * (np.linalg.norm(xp) - r1[1])
    assert log_ratio(k, trial, x1, u, 1, xp, NO_U) == pytest.approx(expected_lr, rel=1e-12)


def test_legacy_single_dipole():
    """single_dipole.f90: kin = B a sum_i (2 u_z - a (1 - u_z^2)), and
    ln_trial = a (u_new,z - u_old,z). It differs from the legacy B15 bug -B a^2."""
    rng = np.random.default_rng(7)
    a, B, n = 1.2, 0.5, 3
    trial = FieldAlignedRotorTrial(a)
    system = sys_of(n, ndim=0, rotation=True)
    k = build(trial, system)
    x = np.zeros((n, 0))
    u = random_unit(rng, n)
    expected = B * a * sum(2 * ui[2] - a * (1 - ui[2] ** 2) for ui in u)
    got = kinetic(k, trial, x, u, np.zeros(n), np.full(n, B))
    assert got == pytest.approx(expected, rel=1e-12)
    up = random_unit(rng)
    assert log_ratio(k, trial, x, u, 0, np.zeros(0), up) == pytest.approx(a * (up[2] - u[0, 2]))


# ----------------------------------------------------------------------- exact solutions


@pytest.mark.parametrize("d", [1, 2, 3])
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


def test_zero_strength_rotor_trial_is_trivial():
    """FieldAlignedRotorTrial(0) has log ratio 0 and kinetic energy 0."""
    rng = np.random.default_rng(9)
    n = 3
    trial = FieldAlignedRotorTrial(0.0)
    kern = build(trial, sys_of(n, ndim=0, rotation=True))
    x, u = np.zeros((n, 0)), random_unit(rng, n)
    assert kinetic(kern, trial, x, u, np.zeros(n), np.full(n, 0.5)) == 0.0
    assert log_ratio(kern, trial, x, u, 1, np.zeros(0), random_unit(rng)) == 0.0


def test_product_of_gaussian_and_rotor_trial_adds_the_kinetic_terms():
    """On a translation + rotation system the product's kinetic energy is the sum of the
    two factors' (no cross term between DOFs), and its log ratio is the sum too."""
    rng = np.random.default_rng(11)
    n, d = 3, 2
    ga, fa = GaussianTrial(0.6), FieldAlignedRotorTrial(-0.9, axis=[1.0, 2.0, 2.0])
    product = ga * fa
    system = sys_of(n, ndim=d, rotation=True)
    x = rng.standard_normal((n, d))
    u = random_unit(rng, n)
    lam, B = np.array([0.5, 1.0, 0.0]), np.array([0.3, 0.0, 0.8])
    k_prod = kinetic(build(product, system), product, x, u, lam, B)
    k_ga = kinetic(build(ga, system), ga, x, u, lam, B)
    k_fa = kinetic(build(fa, system), fa, x, u, lam, B)
    assert k_prod == pytest.approx(k_ga + k_fa, rel=1e-12)
    xp, up = rng.standard_normal(d), random_unit(rng)
    lr = log_ratio(build(product, system), product, x, u, 1, xp, up)
    lr_ga = log_ratio(build(ga, system), ga, x, u, 1, xp, up)
    lr_fa = log_ratio(build(fa, system), fa, x, u, 1, xp, up)
    assert lr == pytest.approx(lr_ga + lr_fa, rel=1e-12)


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
