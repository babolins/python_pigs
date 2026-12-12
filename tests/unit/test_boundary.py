"""Tests for the public ``pigs.boundary`` API (``OpenBoundary``, ``PeriodicBox``, and their
Numba kernels; the C++ boundary kernels are unit-tested in ``cpp/tests/test_boundary.cpp``)."""

import math

import numpy as np
import pytest

from pigs.boundary import OpenBoundary, PeriodicBox


def _kernel_displacement(boundary, xi, xj):
    xi, xj = np.atleast_2d(xi), np.atleast_2d(xj)
    kernels = boundary.build_kernels(xi.shape[-1])
    out = np.empty_like(xi)
    for n in range(xi.shape[0]):
        kernels.displacement(xi[n], xj[n], out[n])
    return out


def _kernel_wrap(boundary, x):
    x = np.array(np.atleast_2d(x), dtype=float)
    kernels = boundary.build_kernels(x.shape[-1])
    for n in range(x.shape[0]):
        kernels.wrap(x[n])
    return x


def _is_multiple_of(diff, lengths, rtol=1e-12):
    n = diff / lengths
    return np.all(np.abs(n - np.rint(n)) <= rtol * np.maximum(1.0, np.abs(n)))


LENGTHS = np.array([3.0, 10.0, 0.7])


def test_open_boundary_is_plain_difference(rng):
    boundary = OpenBoundary()
    for ndim in (1, 2, 3):
        xi, xj = 1e3 * rng.standard_normal((2, 50, ndim))
        np.testing.assert_array_equal(_kernel_displacement(boundary, xi, xj), xi - xj)
        np.testing.assert_array_equal(boundary.displacement(xi, xj), xi - xj)
        np.testing.assert_array_equal(_kernel_wrap(boundary, xi), xi)
        np.testing.assert_array_equal(boundary.wrapped(xi), xi)


def test_periodic_minimum_image_and_wrap(rng):
    box = PeriodicBox(LENGTHS)
    xi = rng.uniform(-5, 5, (500, 3)) * LENGTHS
    xj = rng.uniform(-5, 5, (500, 3)) * LENGTHS
    d = _kernel_displacement(box, xi, xj)
    assert np.all(np.abs(d) <= LENGTHS / 2)
    assert _is_multiple_of(d - (xi - xj), LENGTHS)
    np.testing.assert_array_equal(box.displacement(xi, xj), d)
    np.testing.assert_array_equal(d, -_kernel_displacement(box, xj, xi))

    w = _kernel_wrap(box, xi)
    assert np.all((w >= 0) & (w < LENGTHS))
    assert _is_multiple_of(w - xi, LENGTHS)
    np.testing.assert_array_equal(box.wrapped(xi), w)

    # Edge cases: exactly L, just below 0/L, large coordinates, exact +-L/2 antisymmetry
    np.testing.assert_array_equal(_kernel_wrap(box, LENGTHS), 0.0)
    for v in (np.array([-1e-300, -1e-17, -5e-324]), np.nextafter(LENGTHS, 0)):
        wv = _kernel_wrap(box, v)
        assert np.all((wv >= 0) & (wv < LENGTHS))
    dyadic = PeriodicBox(4.0)
    y = np.array([[0.375, 1.5, 3.875]])
    for n in range(-3, 4):
        np.testing.assert_array_equal(_kernel_wrap(dyadic, y + 4.0 * n), y)
    for x0, x1 in [(2.0, 0.0), (0.0, 2.0), (3.0, 1.0), (0.5, 2.5)]:
        a = _kernel_displacement(dyadic, np.array([[x0]]), np.array([[x1]]))[0, 0]
        b = _kernel_displacement(dyadic, np.array([[x1]]), np.array([[x0]]))[0, 0]
        assert abs(a) == 2.0 and b == -a


def test_slab_mixed_periodic_and_open(rng):
    box = PeriodicBox([5.0, 5.0, math.inf])
    np.testing.assert_array_equal(box.periodic_dims(3), [True, True, False])
    x = rng.uniform(-50, 50, (200, 3))
    w = _kernel_wrap(box, x)
    np.testing.assert_array_equal(w[:, 2], x[:, 2])
    assert np.all((w[:, :2] >= 0) & (w[:, :2] < 5.0))
    xi, xj = rng.uniform(-50, 50, (2, 200, 3))
    d = _kernel_displacement(box, xi, xj)
    np.testing.assert_array_equal(d[:, 2], xi[:, 2] - xj[:, 2])
    assert np.all(np.abs(d[:, :2]) <= 2.5)
    np.testing.assert_array_equal(box.displacement(xi, xj), d)
    np.testing.assert_array_equal(box.wrapped(x), w)
    inf = PeriodicBox([math.inf, math.inf])
    np.testing.assert_array_equal(
        _kernel_displacement(inf, xi[:, :2], xj[:, :2]), xi[:, :2] - xj[:, :2]
    )


@pytest.mark.parametrize(
    "lengths", [0.0, -1.0, math.nan, -math.inf, [1.0, 0.0], [1.0, math.nan, 2.0]]
)
def test_periodic_rejects_nonpositive_lengths(lengths):
    with pytest.raises(ValueError, match="length"):
        PeriodicBox(lengths)


def test_box_lengths_and_dimension_checks():
    np.testing.assert_array_equal(OpenBoundary().box_lengths(2), [math.inf, math.inf])
    np.testing.assert_array_equal(PeriodicBox(2.0).box_lengths(3), [2.0, 2.0, 2.0])
    box = PeriodicBox([1.0, math.inf, 2.0])
    np.testing.assert_array_equal(box.periodic_dims(3), [True, False, True])
    assert box.min_periodic_length == 1.0
    assert (
        OpenBoundary().min_periodic_length == PeriodicBox(math.inf).min_periodic_length == math.inf
    )
    for ndim in (1, 2):
        with pytest.raises(ValueError, match="ndim"):
            box.periodic_dims(ndim)
        with pytest.raises(ValueError, match="ndim"):
            box.validate(ndim)
    with pytest.raises(ValueError, match="ndim"):
        OpenBoundary().box_lengths(0)
