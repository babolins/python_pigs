"""Tests for the C++ geometry helpers (``cpp/geometry.h`` in ``pigs._core.testing``).

Vectors are 1-D float64 arrays of length 3; ``rotation_matrix`` and ``rotate_about_axis``
fill the writable ``out`` (``out`` may alias ``v``); ``rng`` is a ``numpy.random.Generator``.
The truncated samplers raise ``ValueError`` (mentioning "sigma") for NaN or negative sigma.
Of the Numba helpers in ``pigs._kernels.geometry`` only ``perpendicular_basis`` is still
used (by ``pigs.testing``); it shares the frame test with the C++ one.
"""

import importlib
import math
from types import SimpleNamespace

import numpy as np
import pytest

from helpers.sphere import random_unit
from pigs._kernels.geometry import perpendicular_basis

core = importlib.import_module("pigs._core").testing


def _repeated(fn):
    def draw(*args):
        *fixed, rng, n = args
        return np.array([fn(*fixed, rng) for _ in range(n)])

    return draw


def _matrix(axis, angle):
    out = np.empty((3, 3))
    core.rotation_matrix(np.asarray(axis, dtype=float), angle, out)
    return out


def _rotated(v, axis, angle):
    out = np.empty(3)
    core.rotate_about_axis(np.asarray(v, dtype=float), np.asarray(axis, dtype=float), angle, out)
    return out


def _midpoint(a, b):
    return np.array(
        core.normalized_midpoint(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
    )


#: The C++ functions plus helpers: ``matrix``, ``rotated``, ``midpoint`` and vectorised
#: draws (``perpendicular_axes``, ``truncated_angles``, ``rayleigh_angles``).
g = SimpleNamespace(
    safe_acos=core.safe_acos,
    angle_between=core.angle_between,
    perpendicular_basis=core.perpendicular_basis,
    random_perpendicular_axis=core.random_perpendicular_axis,
    rotate_about_axis=core.rotate_about_axis,
    sample_truncated_angle=core.sample_truncated_angle,
    sample_truncated_rayleigh=core.sample_truncated_rayleigh,
    matrix=_matrix,
    rotated=_rotated,
    midpoint=_midpoint,
    perpendicular_axes=_repeated(core.random_perpendicular_axis),
    truncated_angles=_repeated(core.sample_truncated_angle),
    rayleigh_angles=_repeated(core.sample_truncated_rayleigh),
)


@pytest.fixture(name="g")
def _g():
    return g


#: Unit vectors along +z, -z (the classic failure points of perpendicular-vector
#: constructions) and x.
AXES = [np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0])]
AXIS_IDS = ["+z", "-z", "+x"]


def test_safe_acos_clamps(g):
    """safe_acos clamps |c| > 1 (no NaN) and equals acos inside."""
    assert g.safe_acos(1.0 + 1e-15) == 0.0 and g.safe_acos(5.0) == 0.0
    assert g.safe_acos(-1.0 - 1e-15) == math.pi
    for c in np.linspace(-1, 1, 11):
        assert g.safe_acos(c) == math.acos(c)


def test_rotations(g, rng):
    """rotation_matrix is a proper rotation by +angle about the axis; angle 0 is the
    identity and angle pi is 2 n n^T - 1; rotate_about_axis agrees with it, also in place
    (``out`` may alias ``v``)."""
    x, y, z = np.eye(3)
    np.testing.assert_allclose(g.matrix(z, math.pi / 2) @ x, y, atol=1e-15)
    np.testing.assert_allclose(g.matrix(x, math.pi / 2) @ y, z, atol=1e-15)
    for axis in [*AXES, np.ones(3) / math.sqrt(3)]:
        np.testing.assert_array_equal(g.matrix(axis, 0.0), np.eye(3))
        np.testing.assert_allclose(
            g.matrix(axis, math.pi), 2 * np.outer(axis, axis) - np.eye(3), atol=1e-15
        )
    for _ in range(50):
        axis, v, angle = random_unit(rng), rng.standard_normal(3), rng.uniform(-6, 6)
        r = g.matrix(axis, angle)
        np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-14)
        assert np.linalg.det(r) == pytest.approx(1.0, abs=1e-14)
        np.testing.assert_allclose(r @ axis, axis, atol=1e-15)
        w = 0.5 * np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
        np.testing.assert_allclose(w, math.sin(angle) * axis, atol=1e-14)
        np.testing.assert_allclose(g.rotated(v, axis, angle), r @ v, atol=1e-14)
    axis, v = random_unit(rng), rng.standard_normal(3)
    expected = g.rotated(v, axis, 0.7)
    g.rotate_about_axis(v, axis, 0.7, v)
    np.testing.assert_array_equal(v, expected)


@pytest.mark.parametrize(
    "basis", [core.perpendicular_basis, perpendicular_basis], ids=["cpp", "numba"]
)
def test_perpendicular_basis_is_right_handed_orthonormal(basis, rng):
    """(u, e1, e2) is a right-handed orthonormal frame, also for u along +-z and x."""
    for u in [*AXES, *random_unit(rng, 100)]:
        e1, e2 = basis(u)
        frame = np.array([u, e1, e2])
        np.testing.assert_allclose(frame @ frame.T, np.eye(3), atol=2e-15)
        assert np.linalg.det(frame) == pytest.approx(1.0)


def test_random_perpendicular_axis_and_truncated_samplers(g, rng):
    """Unit axes perpendicular to u, also for u along z. The samplers' distributions are
    tested through the rotor DOF (test_dof_rotor.py); here only the edge cases."""
    for u in AXES:
        axes = g.perpendicular_axes(u, rng, 100)
        np.testing.assert_allclose(np.linalg.norm(axes, axis=1), 1.0, atol=1e-15)
        assert np.max(np.abs(axes @ u)) < 1e-15
    theta = g.truncated_angles(math.inf, rng, 1000)
    assert 0 <= theta.min() and theta.max() <= math.pi


def test_degenerate_widths(g, rng):
    """sigma = 0 gives 0 (the Rayleigh sampler draws exactly one uniform otherwise, with no
    rejection loop); NaN and negative sigma raise instead of looping forever."""
    assert g.sample_truncated_angle(0.0, rng) == 0.0
    assert g.sample_truncated_rayleigh(0.0, rng) == 0.0
    state = rng.bit_generator.state
    g.sample_truncated_rayleigh(0.5, rng)
    after = np.random.Generator(np.random.PCG64DXSM())
    after.bit_generator.state = state
    after.random()
    assert after.bit_generator.state == rng.bit_generator.state
    for bad in (math.nan, -1.0):
        for f in (g.sample_truncated_angle, g.sample_truncated_rayleigh):
            with pytest.raises(ValueError, match="sigma"):
                f(bad, rng)


def test_normalized_midpoint(g, rng):
    """The normalised midpoint is (a + b)/|a + b|; antipodal inputs give a fixed unit vector
    perpendicular to a (a pure function of a, so the reverse bridge density is exact), and
    nearly antipodal ones (|a + b| ~ 1e-12) stay finite and unit."""
    for _ in range(50):
        a, b = random_unit(rng), random_unit(rng)
        np.testing.assert_allclose(g.midpoint(a, b), (a + b) / np.linalg.norm(a + b), atol=1e-15)
    for a in [*AXES, random_unit(rng)]:
        np.testing.assert_allclose(g.midpoint(a, a), a, atol=1e-15)
        m = g.midpoint(a, -a)
        assert np.linalg.norm(m) == pytest.approx(1.0, abs=1e-15) and abs(m @ a) < 1e-15
        np.testing.assert_array_equal(g.midpoint(a, -a), m)
        axis = np.array(g.random_perpendicular_axis(a, rng))
        near = g.midpoint(a, -g.rotated(a, axis, 1e-12))
        assert np.linalg.norm(near) == pytest.approx(1.0, abs=1e-15) and abs(near @ a) < 1e-3


def test_angle_between(g, rng):
    """angle_between equals acos(a . b) but stays accurate near 0 and pi, is exact for equal
    or opposite vectors, and ignores the vectors' lengths."""
    for _ in range(50):
        a, b = random_unit(rng), random_unit(rng)
        assert g.angle_between(a, b) == pytest.approx(math.acos(a @ b), abs=1e-12)
    a = random_unit(rng)
    for angle in (1e-12, 1e-8, 1e-4, math.pi - 1e-8, math.pi - 1e-12):
        axis = np.array(g.random_perpendicular_axis(a, rng))
        assert g.angle_between(a, g.rotated(a, axis, angle)) == pytest.approx(
            angle, rel=1e-6, abs=1e-15
        )
    assert g.angle_between(a, a) == 0.0 and g.angle_between(a, -a) == math.pi
    b = random_unit(rng)
    assert g.angle_between(3 * a, (1 + 1e-9) * b) == pytest.approx(g.angle_between(a, b), abs=1e-15)
