"""Tests for pigs.path.TimeGrid (IMPLEMENTATION_PLAN step 1.4). Path and PathView are
tested in test_path.py."""

import re

import pytest

import pigs
from pigs.path import TimeGrid


def test_tau_and_center_slice():
    """tau = beta / (M - 1), and center_slice = (M - 1) // 2."""
    for beta, m in [(1.0, 3), (2.5, 9), (10.0, 101), (0.3, 1025)]:
        grid = TimeGrid(beta, m)
        assert grid.tau == beta / (m - 1)
        assert grid.center_slice == (m - 1) // 2
        assert grid.n_slices == m and grid.beta == beta


def test_level_tau():
    grid = TimeGrid(1.6, 17)
    for k in range(5):
        assert grid.level_tau(k) == 2**k * grid.tau
    with pytest.raises(ValueError, match="k"):
        grid.level_tau(-1)


def test_max_level():
    """max_level is the largest k with 2**k <= n_slices - 1: the coarsest link spacing."""
    for m, expected in [(3, 1), (5, 2), (7, 2), (9, 3), (15, 3), (17, 4), (257, 8), (259, 8)]:
        assert TimeGrid(1.0, m).max_level == expected, m


def test_smallest_grid():
    """Edge case: M = 3 is the smallest valid grid (two links, centre slice 1)."""
    grid = TimeGrid(1.0, 3)
    assert grid.center_slice == 1 and grid.tau == 0.5
    grid.validate()


def test_fields_are_normalised():
    grid = TimeGrid(1, 9)  # int beta is accepted ...
    assert type(grid.beta) is float  # ... and stored as float
    assert type(grid.n_slices) is int
    assert pigs.TimeGrid is TimeGrid


@pytest.mark.parametrize("m", [1, 2])
def test_too_few_slices_raise(m):
    """Edge case: M = 1 and M = 2 raise."""
    with pytest.raises(ValueError, match="n_slices"):
        TimeGrid(1.0, m)


@pytest.mark.parametrize("m", [4, 10, 100])
def test_even_slices_raise(m):
    """M must be odd so that a centre slice exists."""
    with pytest.raises(ValueError, match="odd"):
        TimeGrid(1.0, m)


@pytest.mark.parametrize("beta", [0.0, -1.0, float("nan"), float("inf")])
def test_bad_beta_raises(beta):
    """Edge case: beta <= 0 (or not finite) raises."""
    with pytest.raises(ValueError, match="beta"):
        TimeGrid(beta, 9)


@pytest.mark.parametrize("m", [9.0, "9", True])
def test_non_integer_slices_raise(m):
    with pytest.raises(TypeError, match="n_slices"):
        TimeGrid(1.0, m)


def test_validate_link_multiple():
    """validate() enforces multiples of the link count required by an action."""
    for m in range(3, 200, 2):
        TimeGrid(1.0, m).validate(link_multiple=2)  # every odd M >= 3
    for m in (9, 17, 25, 33, 1025):
        TimeGrid(1.0, m).validate(link_multiple=8)
    for m in (3, 7, 11, 15, 23):
        with pytest.raises(ValueError, match="multiple of 8"):
            TimeGrid(1.0, m).validate(link_multiple=8)


def test_odd_link_multiple_still_requires_odd_slices():
    """A requirement like link_multiple=3 combines with the centre-slice requirement."""
    TimeGrid(1.0, 7).validate(link_multiple=3)
    with pytest.raises(ValueError, match="multiple of 3"):
        TimeGrid(1.0, 9).validate(link_multiple=3)


def test_validate_min_links():
    """Bisection with L levels needs M - 1 >= 2**L."""
    TimeGrid(1.0, 9).validate(min_links=8)
    with pytest.raises(ValueError, match="at least 16"):
        TimeGrid(1.0, 9).validate(min_links=16)
    # Edge case: min_links larger than M - 1 raises.
    with pytest.raises(ValueError, match="at least 3"):
        TimeGrid(1.0, 3).validate(min_links=3)


def suggestion(message):
    match = re.search(r"nearest valid n_slices: ([\d, or]+)", message)
    assert match, message
    return [int(m) for m in re.findall(r"\d+", match.group(1))]


def test_error_lists_every_violation_and_suggests_nearest():
    """The message names every violated requirement and the nearest valid M."""
    with pytest.raises(ValueError) as info:
        TimeGrid(1.0, 15).validate(link_multiple=8, min_links=32)
    message = str(info.value)
    assert "multiple of 8" in message
    assert "at least 32" in message
    assert suggestion(message) == [33]

    with pytest.raises(ValueError) as info:
        TimeGrid(1.0, 15).validate(link_multiple=8)
    assert suggestion(str(info.value)) == [17]
    with pytest.raises(ValueError) as info:
        TimeGrid(1.0, 11).validate(link_multiple=8)
    assert suggestion(str(info.value)) == [9]
    with pytest.raises(ValueError) as info:  # 21 is equally far from 17 and 25
        TimeGrid(1.0, 21).validate(link_multiple=8)
    assert suggestion(str(info.value)) == [17, 25]


def test_constructor_error_lists_every_violation():
    with pytest.raises(ValueError) as info:
        TimeGrid(1.0, 2)
    message = str(info.value)
    assert "odd" in message and "at least 3" in message
    assert suggestion(message) == [3]
    with pytest.raises(ValueError) as info:
        TimeGrid(1.0, 10)
    assert suggestion(str(info.value)) == [9, 11]


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"link_multiple": 0}, ValueError),
        ({"min_links": 0}, ValueError),
        ({"link_multiple": 2.0}, TypeError),
    ],
)
def test_validate_rejects_bad_requirements(kwargs, error):
    with pytest.raises(error):
        TimeGrid(1.0, 9).validate(**kwargs)


def test_grid_is_immutable():
    grid = TimeGrid(1.0, 9)
    with pytest.raises(AttributeError):
        grid.n_slices = 11  # type: ignore[misc]  # deliberately assigning a frozen field
