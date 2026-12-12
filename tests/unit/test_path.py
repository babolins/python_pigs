"""Tests for ``pigs.path``: ``TimeGrid``, ``Path``, and ``PathView``."""

import math
import re

import numpy as np
import pytest

from helpers.harness import make_path, random_configuration, translation_of
from pigs import LinearRotor, PeriodicBox, System, TimeGrid, Translation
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
    """A full path is used as-is (orientations normalised), but copied: later changes to the
    input don't leak in."""
    system = both()
    x = rng.standard_normal((M, 3, 2))
    u = 5.0 * rng.standard_normal((M, 3, 3))
    path = Path.from_initial(GRID, system, (x, u), rng)
    np.testing.assert_array_equal(path.x, x)
    np.testing.assert_allclose(path.u, u / np.linalg.norm(u, axis=-1, keepdims=True), atol=1e-15)
    assert not np.shares_memory(path.x, x) and not np.shares_memory(path.u, u)
    x[0, 0, 0] = 99.0
    assert path.x[0, 0, 0] != 99.0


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


def test_initial_positions_are_wrapped(rng):
    lengths = np.array([2.0, 3.0, math.inf])
    system = translation_only(n=4, ndim=3, boundary=PeriodicBox(lengths))
    x = rng.uniform(-20, 20, (M, 4, 3))
    path = Path.from_initial(GRID, system, (x, np.zeros((4, 0))), rng)
    np.testing.assert_array_equal(path.x, translation_of(system).boundary.wrapped(x))
    assert np.all((path.x[..., :2] >= 0) & (path.x[..., :2] < lengths[:2]))
    np.testing.assert_array_equal(path.x[..., 2], x[..., 2])  # the open dimension


def _bad_inputs():
    ones = np.ones((3, 3))
    nan_x = np.zeros((3, 2))
    nan_x[1, 0] = math.nan
    inf_x = np.zeros((3, 2))
    inf_x[1, 0] = math.inf
    zero_u = np.ones((M, 3, 3))
    zero_u[5, 2] = 0.0
    wrong_shape = [
        (np.zeros((4, 2)), ones),  # wrong N
        (np.zeros((3, 3)), ones),  # wrong d
        (np.zeros((3, 2)), np.ones((3, 2))),  # wrong orientation width
        (np.zeros((M + 2, 3, 2)), ones),  # wrong M
        (np.zeros(2), ones),  # too few axes
    ]
    return [
        *[(x, u, ValueError, "shape") for x, u in wrong_shape],
        (np.zeros((3, 2), dtype=complex), ones, TypeError, "dtype"),
        (np.array([["a", "b"]] * 3), ones, TypeError, "dtype"),
        (nan_x, ones, ValueError, "finite"),
        (inf_x, ones, ValueError, "finite"),
        (np.zeros((3, 2)), zero_u, ValueError, "zero length"),
    ]


@pytest.mark.parametrize(("x", "u", "error", "match"), _bad_inputs())
def test_invalid_initial_arrays_raise(x, u, error, match, rng):
    """Wrong shapes, dtypes, non-finite values and zero-length orientations are rejected."""
    with pytest.raises(error, match=match):
        Path.from_initial(GRID, both(), (x, u), rng)


def test_malformed_initial_condition_raises(rng):
    for initial in (np.zeros((3, 2)), (np.zeros((3, 2)),), "path", None):
        with pytest.raises(TypeError, match="initial"):
            Path.from_initial(GRID, both(), initial, rng)  # type: ignore[arg-type]  # deliberately wrong
    with pytest.raises(TypeError, match="initial"):
        Path.from_initial(GRID, both(), lambda sys, gen: np.zeros((3, 2)), rng)  # type: ignore[arg-type]  # deliberately wrong return


# ------------------------------------------------------------------------------- PathView


def test_path_view_is_read_only_and_live(rng):
    """PathView arrays (and the helpers' results) are not writeable, a view reflects later
    changes to its path, and center(), ends() and slices(w) return the right slices."""
    system = both()
    x, u = rng.standard_normal((M, 3, 2)), rng.standard_normal((M, 3, 3))
    path = Path.from_initial(GRID, system, (x, u), rng)
    view = path.view()
    assert isinstance(view, PathView) and view.system is system and view.grid is GRID
    for arr in (view.x, view.u, view.v_slice, *view.center(), *view.slices(1), *view.ends()[0]):
        assert not arr.flags.writeable
    assert path.x.flags.writeable
    path.x[3, 1, 0] = 42.0
    assert view.x[3, 1, 0] == 42.0

    c = GRID.center_slice
    np.testing.assert_array_equal(view.center()[0], view.x[c])
    (x0, _), (_, um) = view.ends()
    np.testing.assert_array_equal(x0, view.x[0])
    np.testing.assert_array_equal(um, view.u[M - 1])
    for w in range(c + 1):
        xs, us = view.slices(w)
        np.testing.assert_array_equal(xs, view.x[c - w : c + w + 1])
        np.testing.assert_array_equal(us, view.u[c - w : c + w + 1])
    for window, error in [(c + 1, ValueError), (-1, ValueError), (1.0, TypeError)]:
        with pytest.raises(error, match="window"):
            view.slices(window)


def test_view_displacement_uses_the_boundary(rng):
    lengths = np.array([2.0, 3.0])
    system = both(n=5, boundary=PeriodicBox(lengths))
    view = make_path(system, GRID).view()
    xc, _ = view.center()
    d = view.displacement(xc[:, None, :], xc[None, :, :])  # broadcasts to (N, N, d)
    assert d.shape == (5, 5, 2) and np.all(np.abs(d) <= lengths / 2)
    np.testing.assert_array_equal(
        d[1, 2], translation_of(system).boundary.displacement(xc[1], xc[2])
    )
    rot = make_path(rotation_only(), GRID).view()  # without translation: empty
    assert rot.displacement(*rot.center()[0][:2]).shape == (0,)
    assert rot.unwrapped().shape == (M, 3, 0)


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


# ------------------------------------------------------------------------------- TimeGrid


def test_time_grid_derived_quantities_and_validation():
    """tau = beta / (M - 1), center_slice = (M - 1) // 2, max_level = floor(log2(M - 1));
    validate() enforces link_multiple and min_links and suggests the nearest valid M."""
    for beta, m in [(1.0, 3), (2.5, 9), (10.0, 101), (0.3, 1025)]:
        grid = TimeGrid(beta, m)
        assert grid.tau == beta / (m - 1) and grid.center_slice == (m - 1) // 2
    for m, expected in [(3, 1), (5, 2), (7, 2), (9, 3), (15, 3), (17, 4), (259, 8)]:
        assert TimeGrid(1.0, m).max_level == expected, m
    assert type(TimeGrid(1, 17).beta) is float

    for m in (9, 17, 1025):
        TimeGrid(1.0, m).validate(link_multiple=8)
    TimeGrid(1.0, 3).validate()
    TimeGrid(1.0, 9).validate(min_links=8)
    for m in (3, 7, 15):
        with pytest.raises(ValueError, match="multiple of 8"):
            TimeGrid(1.0, m).validate(link_multiple=8)
    with pytest.raises(ValueError, match="at least 16"):
        TimeGrid(1.0, 9).validate(min_links=16)
    for kwargs, error in [
        ({"link_multiple": 0}, ValueError),
        ({"min_links": 0}, ValueError),
        ({"link_multiple": 2.0}, TypeError),
    ]:
        with pytest.raises(error):
            TimeGrid(1.0, 9).validate(**kwargs)

    def suggestion(message: str) -> list[int]:
        match = re.search(r"nearest valid n_slices: ([\d, or]+)", message)
        assert match, message
        return [int(k) for k in re.findall(r"\d+", match.group(1))]

    with pytest.raises(ValueError) as info:
        TimeGrid(1.0, 15).validate(link_multiple=8, min_links=32)
    assert "multiple of 8" in str(info.value) and "at least 32" in str(info.value)
    assert suggestion(str(info.value)) == [33]
    for m, link_multiple, want in [(11, 8, [9]), (21, 8, [17, 25])]:
        with pytest.raises(ValueError) as info:
            TimeGrid(1.0, m).validate(link_multiple=link_multiple)
        assert suggestion(str(info.value)) == want
    with pytest.raises(ValueError) as info:
        TimeGrid(1.0, 2)
    assert "odd" in str(info.value) and "at least 3" in str(info.value)
    assert suggestion(str(info.value)) == [3]


@pytest.mark.parametrize(
    ("beta", "m", "error", "match"),
    [
        (1.0, 1, ValueError, "n_slices"),
        (1.0, 2, ValueError, "n_slices"),
        (1.0, 10, ValueError, "odd"),
        (0.0, 9, ValueError, "beta"),
        (-1.0, 9, ValueError, "beta"),
        (float("nan"), 9, ValueError, "beta"),
        (float("inf"), 9, ValueError, "beta"),
        (1.0, 9.0, TypeError, "n_slices"),
        (1.0, True, TypeError, "n_slices"),
    ],
)
def test_invalid_time_grids_raise(beta, m, error, match):
    with pytest.raises(error, match=match):
        TimeGrid(beta, m)
