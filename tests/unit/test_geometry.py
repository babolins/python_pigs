"""Tests for pigs._kernels.geometry (IMPLEMENTATION_PLAN step 1.2)."""

import math

import numpy as np
import pytest
from numba import njit
from scipy import stats

from helpers.sphere import azimuth, random_unit
from helpers.stats import DEFAULT_ALPHA, assert_hist_matches
from pigs._kernels.geometry import (
    angle_between,
    normalized_midpoint,
    perpendicular_basis,
    random_perpendicular_axis,
    rotate_about_axis,
    rotation_matrix,
    safe_acos,
    sample_truncated_angle,
    sample_truncated_rayleigh,
)

#: Unit vectors along each coordinate axis, both signs (the classic failure points of
#: perpendicular-vector constructions).
AXES = [s * np.eye(3)[i] for i in range(3) for s in (1.0, -1.0)]
AXIS_IDS = [f"{'+-'[j % 2]}{'xyz'[j // 2]}" for j in range(6)]


# ----------------------------------------------------------------------------- safe_acos


def test_safe_acos_clamps():
    """safe_acos(1 + 1e-15) == 0 and safe_acos(-1 - 1e-15) == pi, with no NaN (legacy B5)."""
    assert safe_acos(1.0 + 1e-15) == 0.0
    assert safe_acos(-1.0 - 1e-15) == math.pi
    assert safe_acos(1.0) == 0.0
    assert safe_acos(-1.0) == math.pi
    assert safe_acos(5.0) == 0.0
    for c in np.linspace(-1, 1, 11):
        assert safe_acos(c) == math.acos(c)


# ------------------------------------------------------------------------------ rotations


def matrix(axis, angle):
    out = np.empty((3, 3))
    rotation_matrix(np.asarray(axis, dtype=float), angle, out)
    return out


def rotated(v, axis, angle):
    out = np.empty(3)
    rotate_about_axis(np.asarray(v, dtype=float), np.asarray(axis, dtype=float), angle, out)
    return out


def test_rotation_matrix_is_proper_rotation(rng):
    """R is orthogonal with det +1 and rotates by +angle (not the transpose, legacy B10)."""
    x, y, z = np.eye(3)
    r = matrix(z, math.pi / 2)
    np.testing.assert_allclose(r @ x, y, atol=1e-15)
    np.testing.assert_allclose(r @ y, -x, atol=1e-15)
    np.testing.assert_allclose(matrix(x, math.pi / 2) @ y, z, atol=1e-15)
    np.testing.assert_allclose(matrix(y, math.pi / 2) @ z, x, atol=1e-15)

    for _ in range(50):
        axis = random_unit(rng)
        angle = rng.uniform(-2 * math.pi, 2 * math.pi)
        r = matrix(axis, angle)
        np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-14)
        assert np.linalg.det(r) == pytest.approx(1.0, abs=1e-14)
        np.testing.assert_allclose(r @ axis, axis, atol=1e-15)  # the axis is fixed
        # Rotation by +angle: the rotation vector recovered from R is angle * axis.
        w = 0.5 * np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
        np.testing.assert_allclose(w, math.sin(angle) * axis, atol=1e-14)
        assert np.trace(r) == pytest.approx(1 + 2 * math.cos(angle), abs=1e-14)


def test_rotation_by_zero_and_pi():
    """Edge cases: angle 0 is the identity; angle pi is 2 n n^T - 1."""
    for axis in [*AXES, np.ones(3) / math.sqrt(3)]:
        np.testing.assert_array_equal(matrix(axis, 0.0), np.eye(3))
        np.testing.assert_allclose(
            matrix(axis, math.pi), 2 * np.outer(axis, axis) - np.eye(3), atol=1e-15
        )
        v = np.array([0.3, -0.5, 0.8])
        np.testing.assert_array_equal(rotated(v, axis, 0.0), v)
        np.testing.assert_allclose(rotated(v, axis, math.pi), 2 * (v @ axis) * axis - v, atol=1e-15)


def test_rotate_about_axis_matches_matrix(rng):
    """Rodrigues rotation agrees with rotation_matrix."""
    for _ in range(100):
        axis, v = random_unit(rng), rng.standard_normal(3)
        angle = rng.uniform(-4, 4)
        np.testing.assert_allclose(rotated(v, axis, angle), matrix(axis, angle) @ v, atol=1e-14)


def test_rotate_about_axis_in_place(rng):
    """``out`` may alias ``v``, so moves can rotate a bead in place."""
    axis, v = random_unit(rng), rng.standard_normal(3)
    expected = rotated(v, axis, 0.7)
    rotate_about_axis(v, axis, 0.7, v)
    np.testing.assert_array_equal(v, expected)


# ------------------------------------------------------------------- perpendicular axes


@pytest.mark.parametrize("u", AXES, ids=AXIS_IDS)
def test_perpendicular_basis_along_axes(u):
    """Edge case: ``u`` along each coordinate axis, including +-z."""
    e1, e2 = perpendicular_basis(u)
    basis = np.array([u, e1, e2])
    np.testing.assert_allclose(basis @ basis.T, np.eye(3), atol=1e-15)
    assert np.linalg.det(basis) == pytest.approx(1.0)  # right-handed: e1 x e2 = u


def test_perpendicular_basis_is_orthonormal(rng):
    for u in random_unit(rng, 200):
        e1, e2 = perpendicular_basis(u)
        basis = np.array([u, e1, e2])
        np.testing.assert_allclose(basis @ basis.T, np.eye(3), atol=2e-15)


@njit
def _perpendicular_axes(u, rng, n):
    out = np.empty((n, 3))
    for i in range(n):
        out[i] = random_perpendicular_axis(u, rng)
    return out


@pytest.mark.parametrize("u", [*AXES, np.array([0.48, -0.6, 0.64])], ids=[*AXIS_IDS, "generic"])
def test_random_perpendicular_axis(u, rng):
    """The axis is unit length, perpendicular to u, and uniform in azimuth (χ² test)."""
    axes = _perpendicular_axes(u, rng, 20_000)
    np.testing.assert_allclose(np.linalg.norm(axes, axis=1), 1.0, atol=1e-15)
    assert np.max(np.abs(axes @ u)) < 1e-15
    assert_hist_matches(
        azimuth(axes, u), stats.uniform(0, 2 * np.pi), np.linspace(0, 2 * np.pi, 41)
    )


# --------------------------------------------------------------------- truncated angle


@njit
def _truncated_angles(sigma, rng, n):
    out = np.empty(n)
    for i in range(n):
        out[i] = sample_truncated_angle(sigma, rng)
    return out


@pytest.mark.parametrize("sigma", [1e-3, 0.3, 1.0, 2.5, 2.6, 4.0, 30.0])
def test_truncated_angle_distribution(sigma, rng):
    """sample_truncated_angle follows the half-normal truncated at pi (χ² test), on both
    sides of the switch between its two samplers (near sigma = sqrt(2 pi))."""
    theta = _truncated_angles(sigma, rng, 20_000)
    assert np.all((theta >= 0) & (theta <= math.pi))
    reference = stats.truncnorm(0.0, math.pi / sigma, scale=sigma)
    top = min(math.pi, 6 * sigma)
    assert_hist_matches(theta, reference, np.linspace(0, top, 31))


def test_truncated_angle_tends_to_uniform(rng):
    """For sigma >> pi the distribution tends to uniform on [0, pi] (Bonferroni over 2)."""
    edges, alpha = np.linspace(0, math.pi, 31), DEFAULT_ALPHA / 2
    for sigma in (1e4, math.inf):
        theta = _truncated_angles(sigma, rng, 20_000)
        assert_hist_matches(theta, stats.uniform(0, math.pi), edges, alpha)


def test_truncated_angle_degenerate_widths(rng):
    """sigma = 0 always gives 0; NaN and negative sigma raise instead of looping forever."""
    assert sample_truncated_angle(0.0, rng) == 0.0
    for bad in (math.nan, -1.0):
        with pytest.raises(ValueError, match="sigma"):
            sample_truncated_angle(bad, rng)


@njit
def _rayleigh_angles(sigma, rng, n):
    out = np.empty(n)
    for i in range(n):
        out[i] = sample_truncated_rayleigh(sigma, rng)
    return out


def truncated_rayleigh_cdf(sigma):
    """CDF on [0, pi] of the density proportional to theta exp(-theta^2 / 2 sigma^2)."""
    top = -np.expm1(-(math.pi**2) / (2 * sigma**2))
    return lambda t: -np.expm1(-(np.clip(t, 0, math.pi) ** 2) / (2 * sigma**2)) / top


@pytest.mark.parametrize("sigma", [1e-3, 0.3, 1.0, 3.0, 30.0])
def test_truncated_rayleigh_distribution(sigma, rng):
    """sample_truncated_rayleigh is the angle of a 2D Gaussian (per-component sigma),
    conditioned on being at most pi (χ² test)."""
    theta = _rayleigh_angles(sigma, rng, 20_000)
    assert np.all((theta >= 0) & (theta <= math.pi))
    top = min(math.pi, 6 * sigma)
    assert_hist_matches(theta, truncated_rayleigh_cdf(sigma), np.linspace(0, top, 31))


def test_truncated_rayleigh_wide_and_degenerate_widths(rng):
    """Edge cases: sigma >> pi and sigma = inf give the density 2 theta / pi^2 (one
    uniform draw, no rejection loop); sigma = 0 gives 0; NaN or negative sigma raise."""
    edges, alpha = np.linspace(0, math.pi, 31), DEFAULT_ALPHA / 2
    for sigma in (1e6, math.inf):
        theta = _rayleigh_angles(sigma, rng, 20_000)
        assert_hist_matches(theta, lambda t: (np.clip(t, 0, math.pi) / math.pi) ** 2, edges, alpha)
    assert sample_truncated_rayleigh(0.0, rng) == 0.0
    state = rng.bit_generator.state
    sample_truncated_rayleigh(0.5, rng)
    after = np.random.Generator(np.random.PCG64DXSM())
    after.bit_generator.state = state
    after.random()  # exactly one uniform was drawn
    assert after.bit_generator.state == rng.bit_generator.state
    for bad in (math.nan, -1.0):
        with pytest.raises(ValueError, match="sigma"):
            sample_truncated_rayleigh(bad, rng)


# ------------------------------------------------------------------- normalized_midpoint


def midpoint(a, b):
    return np.array(normalized_midpoint(np.asarray(a, dtype=float), np.asarray(b, dtype=float)))


def test_normalized_midpoint_generic(rng):
    for _ in range(100):
        a, b = random_unit(rng), random_unit(rng)
        np.testing.assert_allclose(midpoint(a, b), (a + b) / np.linalg.norm(a + b), atol=1e-15)
    a = random_unit(rng)
    np.testing.assert_allclose(midpoint(a, a), a, atol=1e-16)


@pytest.mark.parametrize("a", [*AXES, np.array([0.48, -0.6, 0.64])], ids=[*AXIS_IDS, "generic"])
def test_normalized_midpoint_antipodal_is_deterministic(a):
    """Antipodal inputs give a fixed unit vector perpendicular to a (legacy B12).

    The kernel takes no generator, so by construction it draws no random numbers; the
    result is a pure function of ``a``, and the reverse transition density of a bridge move
    can be evaluated exactly.
    """
    m = midpoint(a, -a)
    assert np.all(np.isfinite(m))
    assert np.linalg.norm(m) == pytest.approx(1.0, abs=1e-15)
    assert abs(m @ a) < 1e-15
    np.testing.assert_array_equal(midpoint(a, -a), m)


def test_normalized_midpoint_nearly_antipodal_is_stable(rng):
    """Edge case: |a + b| ~ 1e-12 gives a finite unit vector, close to perpendicular."""
    for _ in range(50):
        a = random_unit(rng)
        axis = np.array(random_perpendicular_axis(a, rng))
        b = -rotated(a, axis, 1e-12)
        assert 0 < np.linalg.norm(a + b) < 1e-11
        m = midpoint(a, b)
        assert np.all(np.isfinite(m))
        assert np.linalg.norm(m) == pytest.approx(1.0, abs=1e-15)
        assert abs(m @ a) < 1e-3


@njit
def _chained(a, b, rng, out):
    """Vector helpers chained by value, as the DOF kernels use them."""
    m = normalized_midpoint(a, b)
    rotate_about_axis(m, random_perpendicular_axis(m, rng), 0.3, out)
    return angle_between(out, m)


def test_vector_helpers_take_tuples_or_arrays(rng):
    """The helpers return 3-tuples, which every helper accepts in place of an array, so
    they chain without scratch arrays."""
    a, b = random_unit(rng), random_unit(rng)
    m = normalized_midpoint(a, b)
    assert isinstance(m, tuple) and len(m) == 3
    assert normalized_midpoint(tuple(a), tuple(b)) == m
    assert angle_between(m, a) == angle_between(np.array(m), a)
    out = np.empty(3)
    assert _chained(a, b, rng, out) == pytest.approx(0.3, abs=1e-14)
    assert np.linalg.norm(out) == pytest.approx(1.0, abs=1e-15)


# ------------------------------------------------------------------------ angle_between


def test_angle_between_matches_arccos(rng):
    for _ in range(100):
        a, b = random_unit(rng), random_unit(rng)
        assert angle_between(a, b) == pytest.approx(math.acos(a @ b), abs=1e-12)


def test_angle_between_is_accurate_near_zero_and_pi(rng):
    """Edge cases: tiny angles, where acos(a . b) has an error of order 1e-8, and angles
    near pi; and exactly equal or opposite vectors."""
    for angle in (1e-12, 1e-8, 1e-4, math.pi - 1e-8, math.pi - 1e-12):
        a = random_unit(rng)
        axis = np.array(random_perpendicular_axis(a, rng))
        b = rotated(a, axis, angle)
        assert angle_between(a, b) == pytest.approx(angle, rel=1e-6, abs=1e-15)
    a = random_unit(rng)
    assert angle_between(a, a) == 0.0
    assert angle_between(a, -a) == math.pi


def test_angle_between_ignores_norms(rng):
    """The angle does not depend on the lengths of the inputs (drifted unit vectors)."""
    a, b = random_unit(rng), random_unit(rng)
    assert angle_between(3.0 * a, (1 + 1e-9) * b) == pytest.approx(angle_between(a, b), abs=1e-15)
