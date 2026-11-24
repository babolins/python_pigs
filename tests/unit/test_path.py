"""Tests for pigs.path.Path and PathView (IMPLEMENTATION_PLAN step 1.6)."""

import math

import numpy as np
import pytest

from helpers.harness import make_path, random_configuration, translation_of
from pigs import LinearRotor, OpenBoundary, PeriodicBox, System, TimeGrid, Translation
from pigs.path import Path, PathView

GRID = TimeGrid(1.0, 9)
M = GRID.n_slices


def both(n=3, ndim=2, boundary=None):
    return System(
        n,
        translation=Translation(ndim=ndim, lam=0.5, boundary=boundary),
        rotation=LinearRotor(B=1.0),
    )


def translation_only(n=3, ndim=2, boundary=None):
    return System(n, translation=Translation(ndim=ndim, lam=0.5, boundary=boundary))


def rotation_only(n=3):
    return System(n, rotation=LinearRotor(B=1.0))


SYSTEMS = {
    "both": both(),
    "translation-only": translation_only(),
    "rotation-only": rotation_only(),
}


# ------------------------------------------------------------------------------- layout


@pytest.mark.parametrize("system", SYSTEMS.values(), ids=SYSTEMS.keys())
def test_path_layout_is_slice_major_contiguous(system):
    """Path arrays have shapes (M, N, d), (M, N, 3), (M,) and (M, N), and are
    C-contiguous float64. Absent DOFs have a trailing dimension of 0."""
    n = system.n_particles
    for path in (Path(GRID, system), make_path(system, GRID)):
        assert path.x.shape == (M, n, system.ndim)
        assert path.u.shape == (M, n, system.orientation_width)
        assert path.v_slice.shape == (M,)
        assert path.e_particle.shape == (M, n)
        for arr in (path.x, path.u, path.v_slice, path.e_particle):
            assert arr.dtype == np.float64
            assert arr.flags.c_contiguous and arr.flags.writeable
        assert path.grid is GRID and path.system is system


def test_new_path_is_a_valid_configuration():
    """A freshly allocated Path holds unit orientations (+z) and zero energies."""
    path = Path(GRID, both())
    np.testing.assert_array_equal(path.x, 0.0)
    np.testing.assert_array_equal(path.u, np.broadcast_to([0.0, 0.0, 1.0], path.u.shape))
    np.testing.assert_array_equal(path.v_slice, 0.0)
    np.testing.assert_array_equal(path.e_particle, 0.0)


# ------------------------------------------------------------------- initial conditions


def test_initial_condition_replicated(rng):
    """A single configuration is replicated to every slice."""
    system = both()
    x0, u0 = random_configuration(system, rng)
    path = Path.from_initial(GRID, system, (x0, u0), rng)
    for s in range(M):
        np.testing.assert_array_equal(path.x[s], x0)
        np.testing.assert_allclose(path.u[s], u0, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(path.v_slice, 0.0)
    np.testing.assert_array_equal(path.e_particle, 0.0)


def test_full_path_is_copied_not_aliased(rng):
    """A full path is used as-is, but copied: later changes to the input don't leak in."""
    system = both()
    x = rng.standard_normal((M, 3, 2))
    u = rng.standard_normal((M, 3, 3))
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    path = Path.from_initial(GRID, system, (x, u), rng)
    np.testing.assert_array_equal(path.x, x)
    np.testing.assert_allclose(path.u, u, rtol=0, atol=1e-15)
    assert not np.shares_memory(path.x, x) and not np.shares_memory(path.u, u)
    x[0, 0, 0] = 99.0
    assert path.x[0, 0, 0] != 99.0


def test_single_and_full_arrays_can_be_mixed(rng):
    """Each array is replicated or used as-is according to its own shape."""
    system = both()
    x = rng.standard_normal((M, 3, 2))
    path = Path.from_initial(GRID, system, (x, np.tile([1.0, 0.0, 0.0], (3, 1))), rng)
    np.testing.assert_array_equal(path.x, x)
    np.testing.assert_array_equal(path.u, np.broadcast_to([1.0, 0.0, 0.0], (M, 3, 3)))


def test_callable_initial_condition_receives_system_and_rng(rng):
    system = both()
    seen = []

    def initial(sys, gen):
        seen.append((sys, gen))
        return random_configuration(sys, gen)

    path = Path.from_initial(GRID, system, initial, rng)
    assert len(seen) == 1
    assert seen[0][0] is system and seen[0][1] is rng
    np.testing.assert_array_equal(path.x[0], path.x[-1])

    # A callable may also return a full path.
    full = (np.zeros((M, 3, 2)), np.tile([0.0, 1.0, 0.0], (M, 3, 1)))
    path = Path.from_initial(GRID, system, lambda sys, gen: full, rng)
    np.testing.assert_array_equal(path.u, full[1])


def test_integer_input_is_converted(rng):
    system = both(n=1)
    path = Path.from_initial(GRID, system, (np.array([[1, 2]]), np.array([[0, 0, 3]])), rng)
    assert path.x.dtype == np.float64
    np.testing.assert_array_equal(path.x[4], [[1.0, 2.0]])
    np.testing.assert_array_equal(path.u[4], [[0.0, 0.0, 1.0]])


def test_initial_orientations_are_normalised(rng):
    system = rotation_only()
    u0 = 5.0 * rng.standard_normal((3, 3))
    path = Path.from_initial(GRID, system, (np.zeros((3, 0)), u0), rng)
    np.testing.assert_allclose(np.linalg.norm(path.u, axis=-1), 1.0, rtol=0, atol=1e-15)
    np.testing.assert_allclose(
        path.u[0], u0 / np.linalg.norm(u0, axis=-1, keepdims=True), atol=1e-15
    )


def test_initial_positions_are_wrapped(rng):
    lengths = np.array([2.0, 3.0, math.inf])
    system = translation_only(n=4, ndim=3, boundary=PeriodicBox(lengths))
    x = rng.uniform(-20, 20, (M, 4, 3))
    path = Path.from_initial(GRID, system, (x, np.zeros((4, 0))), rng)
    np.testing.assert_array_equal(path.x, translation_of(system).boundary.wrapped(x))
    assert np.all((path.x[..., :2] >= 0) & (path.x[..., :2] < lengths[:2]))
    np.testing.assert_array_equal(path.x[..., 2], x[..., 2])  # the open dimension


def test_open_positions_are_not_wrapped(rng):
    system = translation_only(ndim=1)
    x = rng.uniform(-1e6, 1e6, (M, 3, 1))
    path = Path.from_initial(GRID, system, (x, np.zeros((3, 0))), rng)
    np.testing.assert_array_equal(path.x, x)


@pytest.mark.parametrize(
    ("x", "u"),
    [
        (np.zeros((4, 2)), np.ones((3, 3))),  # wrong N
        (np.zeros((3, 3)), np.ones((3, 3))),  # wrong d
        (np.zeros((3, 2)), np.ones((3, 2))),  # wrong orientation width
        (np.zeros((M + 2, 3, 2)), np.ones((3, 3))),  # wrong M
        (np.zeros((1, M, 3, 2)), np.ones((3, 3))),  # too many axes
        (np.zeros(2), np.ones((3, 3))),  # too few axes
    ],
)
def test_wrong_shape_raises(x, u, rng):
    with pytest.raises(ValueError, match="shape"):
        Path.from_initial(GRID, both(), (x, u), rng)


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((3, 2), dtype=complex),
        np.zeros((3, 2), dtype=bool),
        np.array([["a", "b"]] * 3),
        np.empty((3, 2), dtype=object),
    ],
    ids=["complex", "bool", "str", "object"],
)
def test_wrong_dtype_raises(bad, rng):
    with pytest.raises(TypeError, match="dtype"):
        Path.from_initial(GRID, both(), (bad, np.ones((3, 3))), rng)


@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_non_finite_input_raises(value, rng):
    x = np.zeros((3, 2))
    x[1, 0] = value
    with pytest.raises(ValueError, match="finite"):
        Path.from_initial(GRID, both(), (x, np.ones((3, 3))), rng)


def test_zero_length_orientation_raises(rng):
    u = np.ones((M, 3, 3))
    u[5, 2] = 0.0
    with pytest.raises(ValueError, match="zero length"):
        Path.from_initial(GRID, both(), (np.zeros((3, 2)), u), rng)


@pytest.mark.parametrize("initial", [np.zeros((3, 2)), (np.zeros((3, 2)),), "path", None])
def test_malformed_initial_condition_raises(initial, rng):
    with pytest.raises(TypeError, match="initial"):
        Path.from_initial(GRID, both(), initial, rng)


def test_callable_returning_garbage_raises(rng):
    with pytest.raises(TypeError, match="initial"):
        Path.from_initial(GRID, both(), lambda sys, gen: np.zeros((3, 2)), rng)  # type: ignore[arg-type]  # deliberately wrong return


# ---------------------------------------------------------------------------- copy_arrays


def test_copy_arrays_are_independent_copies():
    path = make_path(both(), GRID)
    arrays = path.copy_arrays()
    assert set(arrays) == {"x", "u", "v_slice", "e_particle"}
    for name, arr in arrays.items():
        original = getattr(path, name)
        np.testing.assert_array_equal(arr, original)
        assert not np.shares_memory(arr, original)


# ------------------------------------------------------------------------------- PathView


def test_path_view_is_read_only():
    """PathView arrays are not writeable, and neither are the helpers' results."""
    path = make_path(both(), GRID)
    view = path.view()
    assert isinstance(view, PathView)
    assert view.system is path.system and view.grid is path.grid
    for arr in (view.x, view.u, view.v_slice, *view.center(), *view.slices(1)):
        assert not arr.flags.writeable
        with pytest.raises(ValueError):
            arr[...] = 0.0
    for end in view.ends():
        for arr in end:
            assert not arr.flags.writeable
    assert path.x.flags.writeable  # the path itself stays writeable


def test_path_view_is_live():
    """A view reflects later changes to its path (it is a view, not a snapshot)."""
    path = make_path(both(), GRID)
    view = path.view()
    path.x[3, 1, 0] = 42.0
    path.v_slice[2] = -1.0
    assert view.x[3, 1, 0] == 42.0
    assert view.v_slice[2] == -1.0


def test_center_ends_and_slices(rng):
    """center(), ends() and slices(w) return the right slices."""
    system = both()
    x = rng.standard_normal((M, 3, 2))
    u = rng.standard_normal((M, 3, 3))
    view = Path.from_initial(GRID, system, (x, u), rng).view()
    c = GRID.center_slice

    xc, uc = view.center()
    np.testing.assert_array_equal(xc, x[c])
    np.testing.assert_array_equal(uc, view.u[c])
    (x0, u0), (xm, um) = view.ends()
    np.testing.assert_array_equal(x0, x[0])
    np.testing.assert_array_equal(xm, x[M - 1])
    np.testing.assert_array_equal(u0, view.u[0])
    np.testing.assert_array_equal(um, view.u[M - 1])

    for w in range(c + 1):
        xs, us = view.slices(w)
        assert xs.shape == (2 * w + 1, 3, 2) and us.shape == (2 * w + 1, 3, 3)
        np.testing.assert_array_equal(xs, x[c - w : c + w + 1])
        np.testing.assert_array_equal(us, view.u[c - w : c + w + 1])
    np.testing.assert_array_equal(view.slices(0)[0][0], xc)
    np.testing.assert_array_equal(view.slices(c)[0], x)


@pytest.mark.parametrize(
    ("window", "error"), [(GRID.center_slice + 1, ValueError), (-1, ValueError), (1.0, TypeError)]
)
def test_slices_window_too_large_raises(window, error):
    """Edge case: slices(w) with 2w + 1 > M raises."""
    view = make_path(both(), GRID).view()
    with pytest.raises(error, match="window"):
        view.slices(window)


def test_view_displacement_uses_the_boundary(rng):
    lengths = np.array([2.0, 3.0])
    system = both(n=5, boundary=PeriodicBox(lengths))
    view = make_path(system, GRID).view()
    xc, _ = view.center()
    d = view.displacement(xc[:, None, :], xc[None, :, :])  # broadcasts to (N, N, d)
    assert d.shape == (5, 5, 2)
    assert np.all(np.abs(d) <= lengths / 2)
    np.testing.assert_array_equal(d, -d.transpose(1, 0, 2))
    np.testing.assert_array_equal(
        d[1, 2], translation_of(system).boundary.displacement(xc[1], xc[2])
    )

    open_view = make_path(both(n=5), GRID).view()
    xc, _ = open_view.center()
    np.testing.assert_array_equal(open_view.displacement(xc[0], xc[1]), xc[0] - xc[1])


def test_view_displacement_without_translation():
    view = make_path(rotation_only(), GRID).view()
    xc, _ = view.center()
    assert view.displacement(xc[0], xc[1]).shape == (0,)


# ----------------------------------------------------------------------------- unwrapped


def random_walk(rng, n_slices, n, step, start):
    steps = step * rng.standard_normal((n_slices - 1, n, len(start)))
    return np.concatenate(
        [start[None, None, :] + np.zeros((1, n, 1)), start + np.cumsum(steps, axis=0)]
    )


@pytest.mark.parametrize(
    "lengths", [[1.0, 2.0, 1.5], [1.0, math.inf, 1.5], 0.8], ids=["box", "slab", "cube"]
)
def test_unwrapped_worldlines_are_continuous(lengths, rng):
    """unwrapped() reproduces every minimum-image link, has no link longer than L/2, keeps
    the centre slice in place, and recovers the true continuous worldline up to one
    lattice vector per particle."""
    grid = TimeGrid(1.0, 33)
    box = PeriodicBox(lengths)
    system = translation_only(n=4, ndim=3, boundary=box)
    true = random_walk(rng, grid.n_slices, 4, 0.05, np.full(3, 0.01))  # crosses cells
    view = Path.from_initial(grid, system, (true, np.zeros((4, 0))), rng).view()
    assert not np.allclose(view.x, true)  # wrapping did change the stored coordinates

    y = view.unwrapped()
    assert y.shape == view.x.shape and y.flags.writeable
    c = grid.center_slice
    np.testing.assert_array_equal(y[c], view.x[c])
    links = np.diff(y, axis=0)
    np.testing.assert_allclose(links, box.displacement(view.x[1:], view.x[:-1]), rtol=0, atol=1e-13)
    assert np.all(np.abs(links) <= box.box_lengths(3) / 2 + 1e-13)
    # The shift from the true worldline is constant along each worldline, and a lattice
    # vector (zero in open dimensions).
    shift = y - true
    np.testing.assert_allclose(shift, np.broadcast_to(shift[c], shift.shape), rtol=0, atol=1e-12)
    lattice = box.box_lengths(3)
    periodic = np.isfinite(lattice)
    n = shift[c][:, periodic] / lattice[periodic]
    np.testing.assert_allclose(n, np.rint(n), atol=1e-12)
    np.testing.assert_allclose(shift[c][:, ~periodic], 0.0, atol=1e-12)
    # Writing to the result does not touch the path.
    y[...] = 0.0
    assert not np.all(view.x == 0.0)


def test_unwrapped_equals_x_for_open_boundaries(rng):
    system = both(boundary=OpenBoundary())
    view = make_path(system, GRID, (rng.standard_normal((M, 3, 2)), np.ones((3, 3)))).view()
    y = view.unwrapped()
    np.testing.assert_array_equal(y, view.x)
    assert y.flags.writeable and not np.shares_memory(y, view.x)


def test_unwrapped_without_translation():
    view = make_path(rotation_only(), GRID).view()
    assert view.unwrapped().shape == (M, 3, 0)


def test_unwrapped_open_dimension_of_slab_is_exact(rng):
    """In a slab the open dimension of unwrapped() is x itself, bit for bit."""
    system = translation_only(n=2, ndim=3, boundary=PeriodicBox([1.0, 1.0, math.inf]))
    view = make_path(system, GRID, (rng.uniform(-5, 5, (M, 2, 3)), np.zeros((2, 0)))).view()
    np.testing.assert_array_equal(view.unwrapped()[..., 2], view.x[..., 2])
