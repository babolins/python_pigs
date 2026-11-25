"""Tests for pigs._kernels.geometry, run against the Numba kernels and the C++ port.

Binding shape of the C++ geometry (``cpp/geometry.h``) in ``pigs._core.testing``: the same
names and argument order as the functions of ``pigs._kernels.geometry``. Vectors are 1-D
float64 arrays of length 3 (read-only allowed; the Numba tuples are not accepted), results
that are ``Vec3`` in Python are returned as a length-3 sequence (tuple or array) and
``perpendicular_basis`` returns a pair of them; ``rotation_matrix`` and ``rotate_about_axis``
fill the writable ``out`` (3x3 and length 3; ``out`` may alias ``v``); ``rng`` is a
``numpy.random.Generator``. ``sample_truncated_angle`` and ``sample_truncated_rayleigh``
raise ``ValueError`` (message containing "sigma") for NaN or negative sigma.
"""

import importlib
import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from numba import njit
from scipy import stats

from helpers.sphere import azimuth, random_unit
from helpers.stats import DEFAULT_ALPHA, assert_hist_matches
from pigs._kernels import geometry as nb
from pigs._kernels.geometry import (
    angle_between,
    normalized_midpoint,
    random_perpendicular_axis,
    rotate_about_axis,
)

FUNCTIONS = [
    "safe_acos",
    "angle_between",
    "perpendicular_basis",
    "random_perpendicular_axis",
    "rotate_about_axis",
    "rotation_matrix",
    "sample_truncated_angle",
    "sample_truncated_rayleigh",
    "normalized_midpoint",
]


@njit
def _perpendicular_axes(u, rng, n):
    out = np.empty((n, 3))
    for i in range(n):
        out[i] = nb.random_perpendicular_axis(u, rng)
    return out


@njit
def _truncated_angles(sigma, rng, n):
    out = np.empty(n)
    for i in range(n):
        out[i] = nb.sample_truncated_angle(sigma, rng)
    return out


@njit
def _rayleigh_angles(sigma, rng, n):
    out = np.empty(n)
    for i in range(n):
        out[i] = nb.sample_truncated_rayleigh(sigma, rng)
    return out


def make_backend(functions, perpendicular_axes, truncated_angles, rayleigh_angles):
    """The geometry functions of one backend plus the vectorised helpers the tests use."""
    g = SimpleNamespace(**functions)
    g.perpendicular_axes = perpendicular_axes
    g.truncated_angles = truncated_angles
    g.rayleigh_angles = rayleigh_angles

    def matrix(axis, angle):
        out = np.empty((3, 3))
        g.rotation_matrix(np.asarray(axis, dtype=float), angle, out)
        return out

    def rotated(v, axis, angle):
        out = np.empty(3)
        g.rotate_about_axis(np.asarray(v, dtype=float), np.asarray(axis, dtype=float), angle, out)
        return out

    def midpoint(a, b):
        return np.array(
            g.normalized_midpoint(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
        )

    g.matrix, g.rotated, g.midpoint = matrix, rotated, midpoint
    return g


def numba_backend():
    return make_backend(
        {name: getattr(nb, name) for name in FUNCTIONS},
        _perpendicular_axes,
        _truncated_angles,
        _rayleigh_angles,
    )


def cpp_backend():
    """The C++ functions, looked up when called (a missing binding fails the test with
    AttributeError). The C++ samplers are called one draw at a time from Python."""

    def lookup(name):
        def call(*args):
            return getattr(importlib.import_module("pigs._core").testing, name)(*args)

        return call

    def repeated(fn):
        def draw(*args):
            *fixed, rng, n = args
            return np.array([fn(*fixed, rng) for _ in range(n)])

        return draw

    functions = {name: lookup(name) for name in FUNCTIONS}
    return make_backend(
        functions,
        repeated(functions["random_perpendicular_axis"]),
        repeated(functions["sample_truncated_angle"]),
        repeated(functions["sample_truncated_rayleigh"]),
    )


@pytest.fixture(params=["numba", "cpp"])
def g(request):
    """The geometry backend under test."""
    return numba_backend() if request.param == "numba" else cpp_backend()


#: Unit vectors along each coordinate axis, both signs (the classic failure points of
#: perpendicular-vector constructions).
AXES = [s * np.eye(3)[i] for i in range(3) for s in (1.0, -1.0)]
AXIS_IDS = [f"{'+-'[j % 2]}{'xyz'[j // 2]}" for j in range(6)]


# ----------------------------------------------------------------------------- safe_acos


def test_safe_acos_clamps(g):
    """g.safe_acos(1 + 1e-15) == 0 and g.safe_acos(-1 - 1e-15) == pi, with no NaN."""
    assert g.safe_acos(1.0 + 1e-15) == 0.0
    assert g.safe_acos(-1.0 - 1e-15) == math.pi
    assert g.safe_acos(1.0) == 0.0
    assert g.safe_acos(-1.0) == math.pi
    assert g.safe_acos(5.0) == 0.0
    for c in np.linspace(-1, 1, 11):
        assert g.safe_acos(c) == math.acos(c)


# ------------------------------------------------------------------------------ rotations


def test_rotation_matrix_is_proper_rotation(g, rng):
    """R is orthogonal with det +1 and rotates by +angle (not the transpose)."""
    x, y, z = np.eye(3)
    r = g.matrix(z, math.pi / 2)
    np.testing.assert_allclose(r @ x, y, atol=1e-15)
    np.testing.assert_allclose(r @ y, -x, atol=1e-15)
    np.testing.assert_allclose(g.matrix(x, math.pi / 2) @ y, z, atol=1e-15)
    np.testing.assert_allclose(g.matrix(y, math.pi / 2) @ z, x, atol=1e-15)

    for _ in range(50):
        axis = random_unit(rng)
        angle = rng.uniform(-2 * math.pi, 2 * math.pi)
        r = g.matrix(axis, angle)
        np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-14)
        assert np.linalg.det(r) == pytest.approx(1.0, abs=1e-14)
        np.testing.assert_allclose(r @ axis, axis, atol=1e-15)  # the axis is fixed
        # Rotation by +angle: the rotation vector recovered from R is angle * axis.
        w = 0.5 * np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
        np.testing.assert_allclose(w, math.sin(angle) * axis, atol=1e-14)
        assert np.trace(r) == pytest.approx(1 + 2 * math.cos(angle), abs=1e-14)


def test_rotation_by_zero_and_pi(g):
    """Edge cases: angle 0 is the identity; angle pi is 2 n n^T - 1."""
    for axis in [*AXES, np.ones(3) / math.sqrt(3)]:
        np.testing.assert_array_equal(g.matrix(axis, 0.0), np.eye(3))
        np.testing.assert_allclose(
            g.matrix(axis, math.pi), 2 * np.outer(axis, axis) - np.eye(3), atol=1e-15
        )
        v = np.array([0.3, -0.5, 0.8])
        np.testing.assert_array_equal(g.rotated(v, axis, 0.0), v)
        np.testing.assert_allclose(
            g.rotated(v, axis, math.pi), 2 * (v @ axis) * axis - v, atol=1e-15
        )


def test_rotate_about_axis_matches_matrix(g, rng):
    """Rodrigues rotation agrees with rotation_matrix."""
    for _ in range(100):
        axis, v = random_unit(rng), rng.standard_normal(3)
        angle = rng.uniform(-4, 4)
        np.testing.assert_allclose(g.rotated(v, axis, angle), g.matrix(axis, angle) @ v, atol=1e-14)


def test_rotate_about_axis_in_place(g, rng):
    """``out`` may alias ``v``, so moves can rotate a bead in place."""
    axis, v = random_unit(rng), rng.standard_normal(3)
    expected = g.rotated(v, axis, 0.7)
    g.rotate_about_axis(v, axis, 0.7, v)
    np.testing.assert_array_equal(v, expected)


# ------------------------------------------------------------------- perpendicular axes


@pytest.mark.parametrize("u", AXES, ids=AXIS_IDS)
def test_perpendicular_basis_along_axes(g, u):
    """Edge case: ``u`` along each coordinate axis, including +-z."""
    e1, e2 = g.perpendicular_basis(u)
    basis = np.array([u, e1, e2])
    np.testing.assert_allclose(basis @ basis.T, np.eye(3), atol=1e-15)
    assert np.linalg.det(basis) == pytest.approx(1.0)  # right-handed: e1 x e2 = u


def test_perpendicular_basis_is_orthonormal(g, rng):
    for u in random_unit(rng, 200):
        e1, e2 = g.perpendicular_basis(u)
        basis = np.array([u, e1, e2])
        np.testing.assert_allclose(basis @ basis.T, np.eye(3), atol=2e-15)


@pytest.mark.parametrize("u", [*AXES, np.array([0.48, -0.6, 0.64])], ids=[*AXIS_IDS, "generic"])
def test_random_perpendicular_axis(g, u, rng):
    """The axis is unit length, perpendicular to u, and uniform in azimuth (χ² test)."""
    axes = g.perpendicular_axes(u, rng, 20_000)
    np.testing.assert_allclose(np.linalg.norm(axes, axis=1), 1.0, atol=1e-15)
    assert np.max(np.abs(axes @ u)) < 1e-15
    assert_hist_matches(
        azimuth(axes, u), stats.uniform(0, 2 * np.pi), np.linspace(0, 2 * np.pi, 41)
    )


# --------------------------------------------------------------------- truncated angle


@pytest.mark.parametrize("sigma", [1e-3, 0.3, 1.0, 2.5, 2.6, 4.0, 30.0])
def test_truncated_angle_distribution(g, sigma, rng):
    """sample_truncated_angle follows the half-normal truncated at pi (χ² test), on both
    sides of the switch between its two samplers (near sigma = sqrt(2 pi))."""
    theta = g.truncated_angles(sigma, rng, 20_000)
    assert np.all((theta >= 0) & (theta <= math.pi))
    reference = stats.truncnorm(0.0, math.pi / sigma, scale=sigma)
    top = min(math.pi, 6 * sigma)
    assert_hist_matches(theta, reference, np.linspace(0, top, 31))


def test_truncated_angle_tends_to_uniform(g, rng):
    """For sigma >> pi the distribution tends to uniform on [0, pi] (Bonferroni over 2)."""
    edges, alpha = np.linspace(0, math.pi, 31), DEFAULT_ALPHA / 2
    for sigma in (1e4, math.inf):
        theta = g.truncated_angles(sigma, rng, 20_000)
        assert_hist_matches(theta, stats.uniform(0, math.pi), edges, alpha)


def test_truncated_angle_degenerate_widths(g, rng):
    """sigma = 0 always gives 0; NaN and negative sigma raise instead of looping forever."""
    assert g.sample_truncated_angle(0.0, rng) == 0.0
    for bad in (math.nan, -1.0):
        with pytest.raises(ValueError, match="sigma"):
            g.sample_truncated_angle(bad, rng)


def truncated_rayleigh_cdf(sigma):
    """CDF on [0, pi] of the density proportional to theta exp(-theta^2 / 2 sigma^2)."""
    top = -np.expm1(-(math.pi**2) / (2 * sigma**2))
    return lambda t: -np.expm1(-(np.clip(t, 0, math.pi) ** 2) / (2 * sigma**2)) / top


@pytest.mark.parametrize("sigma", [1e-3, 0.3, 1.0, 3.0, 30.0])
def test_truncated_rayleigh_distribution(g, sigma, rng):
    """sample_truncated_rayleigh is the angle of a 2D Gaussian (per-component sigma),
    conditioned on being at most pi (χ² test)."""
    theta = g.rayleigh_angles(sigma, rng, 20_000)
    assert np.all((theta >= 0) & (theta <= math.pi))
    top = min(math.pi, 6 * sigma)
    assert_hist_matches(theta, truncated_rayleigh_cdf(sigma), np.linspace(0, top, 31))


def test_truncated_rayleigh_wide_and_degenerate_widths(g, rng):
    """Edge cases: sigma >> pi and sigma = inf give the density 2 theta / pi^2 (one
    uniform draw, no rejection loop); sigma = 0 gives 0; NaN or negative sigma raise."""
    edges, alpha = np.linspace(0, math.pi, 31), DEFAULT_ALPHA / 2
    for sigma in (1e6, math.inf):
        theta = g.rayleigh_angles(sigma, rng, 20_000)
        assert_hist_matches(theta, lambda t: (np.clip(t, 0, math.pi) / math.pi) ** 2, edges, alpha)
    assert g.sample_truncated_rayleigh(0.0, rng) == 0.0
    state = rng.bit_generator.state
    g.sample_truncated_rayleigh(0.5, rng)
    after = np.random.Generator(np.random.PCG64DXSM())
    after.bit_generator.state = state
    after.random()  # exactly one uniform was drawn
    assert after.bit_generator.state == rng.bit_generator.state
    for bad in (math.nan, -1.0):
        with pytest.raises(ValueError, match="sigma"):
            g.sample_truncated_rayleigh(bad, rng)


# ------------------------------------------------------------------- normalized_midpoint


def test_normalized_midpoint_generic(g, rng):
    for _ in range(100):
        a, b = random_unit(rng), random_unit(rng)
        np.testing.assert_allclose(g.midpoint(a, b), (a + b) / np.linalg.norm(a + b), atol=1e-15)
    a = random_unit(rng)
    np.testing.assert_allclose(g.midpoint(a, a), a, atol=1e-16)


@pytest.mark.parametrize("a", [*AXES, np.array([0.48, -0.6, 0.64])], ids=[*AXIS_IDS, "generic"])
def test_normalized_midpoint_antipodal_is_deterministic(g, a):
    """Antipodal inputs give a fixed unit vector perpendicular to a.

    The kernel takes no generator, so by construction it draws no random numbers; the
    result is a pure function of ``a``, and the reverse transition density of a bridge move
    can be evaluated exactly.
    """
    m = g.midpoint(a, -a)
    assert np.all(np.isfinite(m))
    assert np.linalg.norm(m) == pytest.approx(1.0, abs=1e-15)
    assert abs(m @ a) < 1e-15
    np.testing.assert_array_equal(g.midpoint(a, -a), m)


def test_normalized_midpoint_nearly_antipodal_is_stable(g, rng):
    """Edge case: |a + b| ~ 1e-12 gives a finite unit vector, close to perpendicular."""
    for _ in range(50):
        a = random_unit(rng)
        axis = np.array(g.random_perpendicular_axis(a, rng))
        b = -g.rotated(a, axis, 1e-12)
        assert 0 < np.linalg.norm(a + b) < 1e-11
        m = g.midpoint(a, b)
        assert np.all(np.isfinite(m))
        assert np.linalg.norm(m) == pytest.approx(1.0, abs=1e-15)
        assert abs(m @ a) < 1e-3


@njit
def _chained(a, b, rng, out):
    """Vector helpers chained by value, as the DOF kernels use them."""
    m = normalized_midpoint(a, b)
    rotate_about_axis(m, random_perpendicular_axis(m, rng), 0.3, out)
    return angle_between(out, m)


def test_numba_vector_helpers_take_tuples_or_arrays(rng):
    """Numba only. The helpers return 3-tuples, which every helper accepts in place of an array, so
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


def test_angle_between_matches_arccos(g, rng):
    for _ in range(100):
        a, b = random_unit(rng), random_unit(rng)
        assert g.angle_between(a, b) == pytest.approx(math.acos(a @ b), abs=1e-12)


def test_angle_between_is_accurate_near_zero_and_pi(g, rng):
    """Edge cases: tiny angles, where acos(a . b) has an error of order 1e-8, and angles
    near pi; and exactly equal or opposite vectors."""
    for angle in (1e-12, 1e-8, 1e-4, math.pi - 1e-8, math.pi - 1e-12):
        a = random_unit(rng)
        axis = np.array(g.random_perpendicular_axis(a, rng))
        b = g.rotated(a, axis, angle)
        assert g.angle_between(a, b) == pytest.approx(angle, rel=1e-6, abs=1e-15)
    a = random_unit(rng)
    assert g.angle_between(a, a) == 0.0
    assert g.angle_between(a, -a) == math.pi


def test_angle_between_ignores_norms(g, rng):
    """The angle does not depend on the lengths of the inputs (drifted unit vectors)."""
    a, b = random_unit(rng), random_unit(rng)
    assert g.angle_between(3.0 * a, (1 + 1e-9) * b) == pytest.approx(
        g.angle_between(a, b), abs=1e-15
    )


# ------------------------------------------------------- C++ against Numba, deterministic


def test_cpp_matches_numba_on_deterministic_functions(rng):
    """Every deterministic function agrees between the backends to 1e-12 relative (absolute
    1e-14 for components that are zero in exact arithmetic)."""
    a, b = numba_backend(), cpp_backend()
    close: dict[str, Any] = {"rtol": 1e-12, "atol": 1e-14}
    for c in np.concatenate([np.linspace(-1.2, 1.2, 25), [1 + 1e-15, -1 - 1e-15]]):
        np.testing.assert_allclose(b.safe_acos(c), a.safe_acos(c), **close)
    for _ in range(100):
        u, v, w = random_unit(rng), random_unit(rng), rng.standard_normal(3)
        angle = rng.uniform(-6, 6)
        np.testing.assert_allclose(b.angle_between(u, v), a.angle_between(u, v), **close)
        np.testing.assert_allclose(b.midpoint(u, v), a.midpoint(u, v), **close)
        np.testing.assert_allclose(b.matrix(u, angle), a.matrix(u, angle), **close)
        np.testing.assert_allclose(b.rotated(w, u, angle), a.rotated(w, u, angle), **close)
        for e_cpp, e_nb in zip(b.perpendicular_basis(u), a.perpendicular_basis(u), strict=True):
            np.testing.assert_allclose(np.array(e_cpp), np.array(e_nb), **close)
    for u in AXES:  # the special cases: coordinate axes and antipodal inputs
        np.testing.assert_allclose(b.midpoint(u, -u), a.midpoint(u, -u), **close)
        for e_cpp, e_nb in zip(b.perpendicular_basis(u), a.perpendicular_basis(u), strict=True):
            np.testing.assert_allclose(np.array(e_cpp), np.array(e_nb), **close)
