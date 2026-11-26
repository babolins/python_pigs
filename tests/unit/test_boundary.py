"""Tests for pigs.boundary: the C++ boundary the engine uses (``pigs._core.testing``) and the
Numba kernels that user potentials and trials call (``Boundary.build_kernels``).

Both take the same contract tests (``backend`` fixture). The C++ functions take the boundary
as two arrays of length ndim, ``box`` (``Boundary.box_lengths``) and ``periodic``
(``Boundary.periodic_dims``), and raise ``ValueError`` mentioning "ndim" unless
``len(box)`` is 1, 2 or 3 and the other lengths agree.
"""

import importlib
import math

import numpy as np
import pytest

from pigs.boundary import OpenBoundary, PeriodicBox


def core_function(name):
    """``pigs._core.testing.<name>`` (looked up when called, so a missing binding fails the
    test with AttributeError)."""
    return getattr(importlib.import_module("pigs._core").testing, name)


class CppKernels:
    """The C++ boundary of ``boundary`` in ``ndim`` dimensions, with the interface of the
    compiled Numba kernels."""

    def __init__(self, boundary, ndim):
        self.box = np.ascontiguousarray(boundary.box_lengths(ndim), dtype=np.float64)
        self.periodic = np.ascontiguousarray(boundary.periodic_dims(ndim), dtype=np.bool_)

    def min_image(self, d, a):
        return core_function("min_image")(d, a, self.box, self.periodic)

    def wrap(self, x):
        core_function("wrap")(x, self.box, self.periodic)

    def displacement(self, xi, xj, out):
        core_function("displacement")(xi, xj, out, self.box, self.periodic)


@pytest.fixture(params=["numba", "cpp"])
def backend(request):
    return request.param


@pytest.fixture
def build_kernels(backend):
    """``build_kernels(boundary, ndim)`` of the backend under test."""
    if backend == "numba":
        return lambda boundary, ndim: boundary.build_kernels(ndim)
    return CppKernels


@pytest.fixture
def kernel_displacement(build_kernels):
    """Apply the displacement kernel bead by bead over arrays of shape (n, d)."""

    def apply(boundary, xi, xj):
        xi, xj = np.atleast_2d(xi), np.atleast_2d(xj)
        kernels = build_kernels(boundary, xi.shape[-1])
        out = np.empty_like(xi)
        for n in range(xi.shape[0]):
            kernels.displacement(xi[n], xj[n], out[n])
        return out

    return apply


@pytest.fixture
def kernel_wrap(build_kernels):
    def apply(boundary, x):
        x = np.array(np.atleast_2d(x), dtype=float)
        kernels = build_kernels(boundary, x.shape[-1])
        for n in range(x.shape[0]):
            kernels.wrap(x[n])
        return x

    return apply


# --------------------------------------------------------------------------------- open


def test_open_boundary_is_the_plain_difference(kernel_displacement, kernel_wrap, rng):
    """OpenBoundary displacement is xi - xj in 1-3 dimensions, and wrap leaves x unchanged."""
    boundary = OpenBoundary()
    for ndim in (1, 2, 3):
        xi, xj = 1e3 * rng.standard_normal((2, 50, ndim))
        np.testing.assert_array_equal(kernel_displacement(boundary, xi, xj), xi - xj)
        np.testing.assert_array_equal(boundary.displacement(xi, xj), xi - xj)
        np.testing.assert_array_equal(kernel_wrap(boundary, xi), xi)
        np.testing.assert_array_equal(boundary.wrapped(xi), xi)


# ----------------------------------------------------------------------------- periodic

LENGTHS = np.array([3.0, 10.0, 0.7])


def is_multiple_of(diff, lengths, rtol=1e-12):
    """Whether every component of ``diff`` is an integer multiple of the box length."""
    n = diff / lengths
    return np.all(np.abs(n - np.rint(n)) <= rtol * np.maximum(1.0, np.abs(n)))


def test_periodic_minimum_image(kernel_displacement, rng):
    """Every PeriodicBox displacement component lies in [-L/2, L/2] and differs from
    xi - xj by a whole number of box lengths; the vectorised method is bit-identical and
    antisymmetric; min_image is its componentwise primitive."""
    box = PeriodicBox(LENGTHS)
    xi = rng.uniform(-5, 5, (2000, 3)) * LENGTHS
    xj = rng.uniform(-5, 5, (2000, 3)) * LENGTHS
    d = kernel_displacement(box, xi, xj)
    assert np.all(np.abs(d) <= LENGTHS / 2)
    assert is_multiple_of(d - (xi - xj), LENGTHS)
    np.testing.assert_array_equal(box.displacement(xi, xj), d)
    np.testing.assert_array_equal(d, -kernel_displacement(box, xj, xi))


def test_periodic_wrap_into_box(kernel_wrap, rng):
    """wrap maps coordinates into [0, L) shifting by whole box lengths, and wrap(x + nL) ==
    wrap(x) for n in -3..3 (exactly where x + nL is exactly representable)."""
    box = PeriodicBox(LENGTHS)
    x = rng.uniform(-5, 5, (2000, 3)) * LENGTHS
    w = kernel_wrap(box, x)
    assert np.all((w >= 0) & (w < LENGTHS))
    assert is_multiple_of(w - x, LENGTHS)
    np.testing.assert_array_equal(box.wrapped(x), w)
    dyadic = PeriodicBox(4.0)
    y = np.array([[0.375, 1.5, 3.875]])
    for n in range(-3, 4):
        np.testing.assert_array_equal(kernel_wrap(dyadic, y + 4.0 * n), y)


def test_wrap_edge_cases(kernel_wrap, kernel_displacement, rng):
    """Exactly L wraps to 0; values a rounding error below 0 or below L stay in [0, L);
    coordinates of order 1e8 L wrap correctly; a displacement of exactly +-L/2 has
    magnitude L/2 and flips sign with the arguments."""
    box = PeriodicBox(LENGTHS)
    np.testing.assert_array_equal(kernel_wrap(box, LENGTHS), 0.0)
    for v in (np.array([-1e-300, -1e-17, -5e-324]), np.nextafter(LENGTHS, 0)):
        w = kernel_wrap(box, v)
        assert np.all((w >= 0) & (w < LENGTHS))
    x = (1e8 + rng.uniform(0, 1, (200, 3))) * LENGTHS * rng.choice([-1, 1], (200, 3))
    w = kernel_wrap(box, x)
    assert np.all((w >= 0) & (w < LENGTHS))
    n = (x - w) / LENGTHS
    assert np.all(np.abs(n - np.rint(n)) < 1e-6)
    half = PeriodicBox(4.0)
    for xi, xj in [(2.0, 0.0), (0.0, 2.0), (3.0, 1.0), (0.5, 2.5)]:
        a = kernel_displacement(half, np.array([[xi]]), np.array([[xj]]))[0, 0]
        b = kernel_displacement(half, np.array([[xj]]), np.array([[xi]]))[0, 0]
        assert abs(a) == 2.0 and b == -a


def test_infinite_length_dimension_is_open(kernel_displacement, kernel_wrap, rng):
    """A PeriodicBox with an inf length neither wraps nor images that dimension (slab); a
    box of only inf lengths is open."""
    box = PeriodicBox([5.0, 5.0, math.inf])
    np.testing.assert_array_equal(box.periodic_dims(3), [True, True, False])
    x = rng.uniform(-50, 50, (500, 3))
    w = kernel_wrap(box, x)
    np.testing.assert_array_equal(w[:, 2], x[:, 2])
    assert np.all((w[:, :2] >= 0) & (w[:, :2] < 5.0))
    xi, xj = rng.uniform(-50, 50, (2, 500, 3))
    d = kernel_displacement(box, xi, xj)
    np.testing.assert_array_equal(d[:, 2], xi[:, 2] - xj[:, 2])
    assert np.all(np.abs(d[:, :2]) <= 2.5)
    np.testing.assert_array_equal(box.displacement(xi, xj), d)
    np.testing.assert_array_equal(box.wrapped(x), w)
    inf = PeriodicBox([math.inf, math.inf])
    np.testing.assert_array_equal(
        kernel_displacement(inf, xi[:, :2], xj[:, :2]), xi[:, :2] - xj[:, :2]
    )


# -------------------------------------------------------------------- Python interface


@pytest.mark.parametrize(
    "lengths", [0.0, -1.0, math.nan, -math.inf, [1.0, 0.0], [1.0, math.nan, 2.0]]
)
def test_periodic_rejects_nonpositive_lengths(lengths):
    with pytest.raises(ValueError, match="length"):
        PeriodicBox(lengths)


def test_box_lengths_and_dimension_checks():
    """box_lengths / periodic_dims give one entry per dimension (inf / False for open
    ones, a scalar applies to every dimension) and reject ndim that disagrees with the lengths;
    min_periodic_length is the smallest finite period."""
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


# ------------------------------------------------------------------- C++ only: dispatch


@pytest.mark.parametrize("ndim", [0, 4])
def test_cpp_rejects_unsupported_ndim_and_mismatched_lengths(ndim):
    """The C++ boundary is dispatched on ndim in {1, 2, 3}; a coordinate array whose length
    differs from the box also raises ValueError."""
    box, periodic = np.full(ndim, 2.0), np.ones(ndim, dtype=bool)
    x, out = np.zeros(ndim), np.zeros(ndim)
    with pytest.raises(ValueError, match="ndim"):
        core_function("min_image")(0.5, 0, box, periodic)
    with pytest.raises(ValueError, match="ndim"):
        core_function("wrap")(x, box, periodic)
    with pytest.raises(ValueError, match="ndim"):
        core_function("displacement")(x, x, out, box, periodic)
    box3, per3 = np.full(3, 2.0), np.ones(3, dtype=bool)
    with pytest.raises(ValueError, match="ndim"):
        core_function("wrap")(np.zeros(2), box3, per3)
    with pytest.raises(ValueError, match="ndim"):
        core_function("displacement")(np.zeros(2), np.zeros(2), np.zeros(2), box3, per3)
