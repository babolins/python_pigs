"""Tests for pigs.boundary, run against the Numba kernels and the C++ boundary.

Binding shape of the C++ boundary (``cpp/boundary.h``) in ``pigs._core.testing``.

The Numba kernels are built per boundary instance and ndim; the C++ ones are templates on
``D`` in {1, 2, 3} (dispatched on the runtime length of ``box``) and take the boundary as two
arrays of length ``ndim``: ``box`` (float64, the period per dimension; ``inf`` where not
periodic, as ``Boundary.box_lengths(ndim)``) and ``periodic`` (bool, as
``Boundary.periodic_dims(ndim)``). Every binding raises ``ValueError`` (message containing
"ndim") when ``len(box) not in {1, 2, 3}`` or when ``len(periodic)``, ``len(x)`` etc. differ
from ``len(box)``. Inputs may be read-only (``xi``, ``xj``); ``out`` and ``x`` are writable.

* ``min_image(d: float, a: int, box, periodic) -> float``  (min_image(d, a) of the kernels)
* ``wrap(x, box, periodic) -> None``  (in place, ``x`` 1-D of length ndim)
* ``displacement(xi, xj, out, box, periodic) -> None``  (1-D of length ndim;
  ``out`` is written from the minimum image of ``xi - xj``)
"""

import importlib
import math

import numpy as np
import pytest
from numba import njit

from pigs.boundary import Boundary, OpenBoundary, PeriodicBox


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


def test_open_displacement_is_difference(kernel_displacement, kernel_wrap, rng):
    """OpenBoundary displacement is xi - xj, and wrap leaves x unchanged."""
    boundary = OpenBoundary()
    xi, xj = 1e3 * rng.standard_normal((2, 50, 3))
    np.testing.assert_array_equal(kernel_displacement(boundary, xi, xj), xi - xj)
    np.testing.assert_array_equal(boundary.displacement(xi, xj), xi - xj)
    np.testing.assert_array_equal(kernel_wrap(boundary, xi), xi)
    np.testing.assert_array_equal(boundary.wrapped(xi), xi)
    assert boundary.min_periodic_length == math.inf


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_open_kernels_dimensions(kernel_displacement, ndim, rng):
    boundary = OpenBoundary()
    xi, xj = rng.standard_normal((2, 4, ndim))
    np.testing.assert_array_equal(kernel_displacement(boundary, xi, xj), xi - xj)


def test_numba_open_kernels_any_dimension(rng):
    """Numba only: the compiled open boundary is not limited to D <= 3 (C++ is)."""
    xi, xj = rng.standard_normal((2, 4, 5))
    kernels = OpenBoundary().build_kernels(5)
    out = np.empty(5)
    kernels.displacement(xi[0], xj[0], out)
    np.testing.assert_array_equal(out, xi[0] - xj[0])


@pytest.mark.parametrize("ndim", [0, -1])
def test_numba_open_rejects_bad_ndim(ndim):
    with pytest.raises(ValueError, match="ndim"):
        OpenBoundary().build_kernels(ndim)


# ----------------------------------------------------------------------------- periodic

LENGTHS = np.array([3.0, 10.0, 0.7])


def is_multiple_of(diff, lengths, rtol=1e-12):
    """Whether every component of ``diff`` is an integer multiple of the box length."""
    n = diff / lengths
    return np.all(np.abs(n - np.rint(n)) <= rtol * np.maximum(1.0, np.abs(n)))


def test_periodic_minimum_image(kernel_displacement, rng):
    """Every PeriodicBox displacement component lies in [-L/2, L/2] and differs from
    xi - xj by a whole number of box lengths."""
    box = PeriodicBox(LENGTHS)
    xi = rng.uniform(-5, 5, (2000, 3)) * LENGTHS
    xj = rng.uniform(-5, 5, (2000, 3)) * LENGTHS
    d = kernel_displacement(box, xi, xj)
    assert np.all(np.abs(d) <= LENGTHS / 2)
    assert is_multiple_of(d - (xi - xj), LENGTHS)
    # The vectorised version is bit-identical, and broadcasts.
    np.testing.assert_array_equal(box.displacement(xi, xj), d)
    np.testing.assert_array_equal(
        box.displacement(xi, xj[0]), kernel_displacement(box, xi, np.broadcast_to(xj[0], xi.shape))
    )


def test_periodic_wrap_into_box(kernel_wrap, rng):
    """wrap maps coordinates into [0, L), and wrap(x + nL) == wrap(x) for n in -3..3."""
    box = PeriodicBox(LENGTHS)
    x = rng.uniform(-5, 5, (2000, 3)) * LENGTHS
    w = kernel_wrap(box, x)
    assert np.all((w >= 0) & (w < LENGTHS))
    assert is_multiple_of(w - x, LENGTHS)
    np.testing.assert_array_equal(box.wrapped(x), w)

    inside = rng.uniform(0, 1, (500, 3)) * LENGTHS
    for n in range(-3, 4):
        # x + nL is rounded, so equality holds to the rounding of x + nL (compared through
        # the minimum image: a value near 0 may come back just below L) ...
        diff = box.displacement(kernel_wrap(box, inside + n * LENGTHS), kernel_wrap(box, inside))
        assert np.all(np.abs(diff) <= 8 * np.spacing(4 * LENGTHS))
    # ... and exactly when every value is exactly representable.
    dyadic = PeriodicBox(4.0)
    x = np.array([[0.375, 1.5, 3.875]])
    for n in range(-3, 4):
        np.testing.assert_array_equal(kernel_wrap(dyadic, x + 4.0 * n), x)


def test_wrap_coordinates_at_box_edges(kernel_wrap):
    """Edge cases: exactly L wraps to 0; values a rounding error below 0 or below L stay in
    [0, L)."""
    box = PeriodicBox(LENGTHS)
    w = kernel_wrap(box, LENGTHS)
    np.testing.assert_array_equal(w, 0.0)
    tiny = np.array([-1e-300, -1e-17, -5e-324])
    w = kernel_wrap(box, tiny)
    assert np.all((w >= 0) & (w < LENGTHS))
    below = np.nextafter(LENGTHS, 0)
    w = kernel_wrap(box, below)
    assert np.all((w >= 0) & (w < LENGTHS))
    np.testing.assert_array_equal(
        box.wrapped(np.stack([LENGTHS, tiny, below])),
        kernel_wrap(box, np.stack([LENGTHS, tiny, below])),
    )
    np.testing.assert_array_equal(kernel_wrap(box, -np.zeros(3)), 0.0)


def test_wrap_very_large_coordinates(kernel_displacement, kernel_wrap, rng):
    """Edge case: coordinates of order 1e8 L still wrap into [0, L) correctly."""
    box = PeriodicBox(LENGTHS)
    x = (1e8 + rng.uniform(0, 1, (200, 3))) * LENGTHS * rng.choice([-1, 1], (200, 3))
    w = kernel_wrap(box, x)
    assert np.all((w >= 0) & (w < LENGTHS))
    # The difference is a whole number of lengths, to the precision x is stored with.
    n = (x - w) / LENGTHS
    assert np.all(np.abs(n - np.rint(n)) < 1e-6)
    d = kernel_displacement(box, x, np.zeros_like(x))
    assert np.all(np.abs(d) <= LENGTHS / 2)


def test_half_box_displacement_is_consistent(kernel_displacement):
    """Edge case: a displacement of exactly +-L/2 has magnitude L/2, and swapping the
    arguments flips its sign (so either image may be chosen, but consistently)."""
    box = PeriodicBox(4.0)
    for xi, xj in [(2.0, 0.0), (0.0, 2.0), (3.0, 1.0), (1.0, 3.0), (0.5, 2.5)]:
        a = kernel_displacement(box, np.array([[xi]]), np.array([[xj]]))[0, 0]
        b = kernel_displacement(box, np.array([[xj]]), np.array([[xi]]))[0, 0]
        assert abs(a) == 2.0
        assert b == -a


def test_displacement_is_antisymmetric(kernel_displacement, rng):
    box = PeriodicBox(LENGTHS)
    xi, xj = rng.uniform(0, 1, (2, 1000, 3)) * LENGTHS
    np.testing.assert_array_equal(
        kernel_displacement(box, xi, xj), -kernel_displacement(box, xj, xi)
    )


def test_infinite_length_dimension_is_open(kernel_displacement, kernel_wrap, rng):
    """A PeriodicBox with an inf length neither wraps nor images that dimension (slab)."""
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
    assert np.all(np.isfinite(box.displacement(xi, xj)))
    np.testing.assert_array_equal(box.displacement(xi, xj), d)
    np.testing.assert_array_equal(box.wrapped(x), w)


def test_scalar_length_applies_to_every_dimension(kernel_wrap, rng):
    box = PeriodicBox(2.0)
    assert box.lengths.shape == ()
    for ndim in (1, 2, 3):
        np.testing.assert_array_equal(box.box_lengths(ndim), np.full(ndim, 2.0))
        x = rng.uniform(-10, 10, (100, ndim))
        w = kernel_wrap(box, x)
        assert np.all((w >= 0) & (w < 2.0))


def test_min_periodic_length():
    assert PeriodicBox(3.0).min_periodic_length == 3.0
    assert PeriodicBox([10.0, math.inf, 5.0]).min_periodic_length == 5.0
    assert PeriodicBox([math.inf, math.inf]).min_periodic_length == math.inf
    assert PeriodicBox(math.inf).min_periodic_length == math.inf
    assert OpenBoundary().min_periodic_length == math.inf


def test_all_infinite_box_behaves_as_open(kernel_displacement, kernel_wrap, rng):
    box = PeriodicBox([math.inf, math.inf])
    xi, xj = rng.uniform(-50, 50, (2, 100, 2))
    np.testing.assert_array_equal(kernel_displacement(box, xi, xj), xi - xj)
    np.testing.assert_array_equal(kernel_wrap(box, xi), xi)


@pytest.mark.parametrize(
    "lengths", [0.0, -1.0, math.nan, -math.inf, [1.0, 0.0], [1.0, math.nan, 2.0]]
)
def test_periodic_rejects_nonpositive_lengths(lengths):
    """PeriodicBox raises for zero, negative or NaN lengths."""
    with pytest.raises(ValueError, match="length"):
        PeriodicBox(lengths)


@pytest.mark.parametrize("lengths", [[], [[1.0, 2.0]], "abc"])
def test_periodic_rejects_malformed_lengths(lengths):
    with pytest.raises((ValueError, TypeError)):
        PeriodicBox(lengths)


def test_periodic_ndim_must_match_lengths():
    """Edge case: ndim different from the number of lengths raises."""
    box = PeriodicBox([1.0, 2.0])
    box.build_kernels(2)
    for ndim in (1, 3):
        with pytest.raises(ValueError, match="ndim"):
            box.build_kernels(ndim)
        with pytest.raises(ValueError, match="ndim"):
            box.validate(ndim)


def test_lengths_are_read_only():
    box = PeriodicBox([1.0, 2.0])
    with pytest.raises(ValueError):
        box.lengths[0] = 5.0


def make_link_kernel(displacement, wrap):
    @njit
    def sum_sq_links_then_wrap(path):
        dr = np.empty(path.shape[1])
        total = 0.0
        for s in range(path.shape[0] - 1):
            displacement(path[s + 1], path[s], dr)
            total += np.sum(dr * dr)
        for s in range(path.shape[0]):
            wrap(path[s])
        return total

    return sum_sq_links_then_wrap


def test_kernels_compose_in_factories(rng):
    """The kernels are closure constants of other compiled kernels,
    which is how pair potentials, links and observables use them."""
    for boundary in (OpenBoundary(), PeriodicBox(LENGTHS)):
        kernels = boundary.build_kernels(3)
        kernel = make_link_kernel(kernels.displacement, kernels.wrap)
        path = rng.uniform(-2, 2, (20, 3)) * LENGTHS
        expected = np.sum(boundary.displacement(path[1:], path[:-1]) ** 2)
        work = path.copy()
        assert kernel(work) == pytest.approx(expected, rel=1e-14)
        np.testing.assert_array_equal(work, boundary.wrapped(path))


def test_boundaries_share_the_interface():
    assert isinstance(OpenBoundary(), Boundary)
    assert isinstance(PeriodicBox(1.0), Boundary)


# --------------------------------------------------------------- simulation-level checks


# The Simulation-level boundary checks (cutoff > L_min / 2 raises, long coarse bridges
# warn) are tested in test_simulation.py.


@pytest.mark.parametrize(
    "boundary", [OpenBoundary(), PeriodicBox([1.0, math.inf, 2.5])], ids=["open", "slab"]
)
def test_min_image_is_the_componentwise_displacement(
    kernel_displacement, build_kernels, boundary, rng
):
    """min_image(d, a) is the primitive: displacement applies it to each component, so a
    hot kernel can work one coordinate at a time without a scratch vector."""
    kernels = build_kernels(boundary, 3)
    xi, xj = rng.uniform(-10, 10, (2, 200, 3))
    expected = kernel_displacement(boundary, xi, xj)
    got = np.array([[kernels.min_image(d[a], a) for a in range(3)] for d in xi - xj])
    np.testing.assert_array_equal(got, expected)
    for a in range(3):
        assert kernels.min_image(-0.75, a) == -kernels.min_image(0.75, a)


def test_box_lengths_are_part_of_the_interface():
    """Every boundary reports one period per dimension, inf for open ones; periodic_dims
    is derived from it."""
    np.testing.assert_array_equal(OpenBoundary().box_lengths(2), [math.inf, math.inf])
    box = PeriodicBox([1.0, math.inf])
    np.testing.assert_array_equal(box.box_lengths(2), [1.0, math.inf])
    lengths = box.box_lengths(2)
    lengths[0] = 5.0  # a copy: the box is unchanged
    np.testing.assert_array_equal(box.box_lengths(2), [1.0, math.inf])
    with pytest.raises(ValueError, match="ndim"):
        OpenBoundary().box_lengths(0)


def test_periodic_dims():
    np.testing.assert_array_equal(OpenBoundary().periodic_dims(3), [False, False, False])
    np.testing.assert_array_equal(PeriodicBox(2.0).periodic_dims(2), [True, True])
    np.testing.assert_array_equal(
        PeriodicBox([1.0, math.inf, 2.0]).periodic_dims(3), [True, False, True]
    )
    with pytest.raises(ValueError, match="ndim"):
        PeriodicBox([1.0, 2.0]).periodic_dims(3)


@pytest.mark.parametrize("boundary", [OpenBoundary(), PeriodicBox(2.0)], ids=["open", "periodic"])
def test_kernels_are_built_once_per_ndim(boundary):
    """build_kernels is memoised per boundary and ndim, so simulations sharing a boundary
    share its compiled kernels instead of recompiling them."""
    assert boundary.build_kernels(3) is boundary.build_kernels(3)
    assert boundary.build_kernels(2).wrap is boundary.build_kernels(2).wrap


def test_scalar_box_builds_separate_kernels_per_ndim():
    box = PeriodicBox(2.0)
    assert box.build_kernels(2).wrap is not box.build_kernels(3).wrap


@pytest.mark.parametrize(
    "boundary", [OpenBoundary(), PeriodicBox([2.0, 3.0])], ids=["open", "periodic"]
)
def test_array_methods_broadcast_and_convert(boundary, rng):
    """displacement() and wrapped() accept any leading shape (including none or zero rows),
    broadcast their arguments, accept integers and read-only input, and never modify it."""
    x = rng.uniform(-5, 5, (4, 5, 2))
    np.testing.assert_array_equal(
        boundary.displacement(x, x[0, 0]),
        boundary.displacement(x, np.broadcast_to(x[0, 0], x.shape)),
    )
    assert boundary.displacement(x[0, 0], x[1, 1]).shape == (2,)
    assert boundary.displacement(np.empty((0, 2)), np.empty((0, 2))).shape == (0, 2)
    assert boundary.wrapped(np.empty((0, 2))).shape == (0, 2)
    np.testing.assert_array_equal(
        boundary.wrapped(np.array([[1, -1]])), boundary.wrapped(np.array([[1.0, -1.0]]))
    )
    frozen = x.copy()
    frozen.flags.writeable = False
    np.testing.assert_array_equal(boundary.wrapped(frozen), boundary.wrapped(x))
    np.testing.assert_array_equal(frozen, x)
    with pytest.raises(ValueError, match="ndim"):
        boundary.wrapped(np.float64(1.0))
    with pytest.raises(ValueError, match="ndim"):
        boundary.displacement(np.empty((3, 0)), np.empty((3, 0)))


# ------------------------------------------------------------------- C++ only: dispatch


@pytest.mark.parametrize("ndim", [0, 4, 5])
def test_cpp_rejects_unsupported_ndim(ndim):
    """The C++ boundary is dispatched on ndim in {1, 2, 3}; others raise ValueError."""
    box = np.full(ndim, 2.0)
    periodic = np.ones(ndim, dtype=bool)
    x, out = np.zeros(ndim), np.zeros(ndim)
    with pytest.raises(ValueError, match="ndim"):
        core_function("min_image")(0.5, 0, box, periodic)
    with pytest.raises(ValueError, match="ndim"):
        core_function("wrap")(x, box, periodic)
    with pytest.raises(ValueError, match="ndim"):
        core_function("displacement")(x, x, out, box, periodic)


@pytest.mark.parametrize("name", ["wrap", "displacement"])
def test_cpp_rejects_mismatched_lengths(name):
    """A coordinate array whose length differs from the box raises ValueError."""
    box, periodic = np.full(3, 2.0), np.ones(3, dtype=bool)
    x, out = np.zeros(2), np.zeros(2)
    args = (x, box, periodic) if name == "wrap" else (x, x, out, box, periodic)
    with pytest.raises(ValueError, match="ndim"):
        core_function(name)(*args)
