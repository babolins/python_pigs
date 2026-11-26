"""Tests for pigs.path.TimeGrid. Path and PathView are tested in test_path.py."""

import re

import pytest

from pigs.path import TimeGrid


def test_derived_quantities():
    """tau = beta / (M - 1), center_slice = (M - 1) // 2, level_tau(k) = 2**k tau, and
    max_level is the largest k with 2**k <= M - 1; an int beta is stored as float."""
    for beta, m in [(1.0, 3), (2.5, 9), (10.0, 101), (0.3, 1025)]:
        grid = TimeGrid(beta, m)
        assert grid.tau == beta / (m - 1) and grid.center_slice == (m - 1) // 2
    for m, expected in [(3, 1), (5, 2), (7, 2), (9, 3), (15, 3), (17, 4), (259, 8)]:
        assert TimeGrid(1.0, m).max_level == expected, m
    grid = TimeGrid(1, 17)
    assert type(grid.beta) is float and grid.level_tau(3) == 8 * grid.tau
    with pytest.raises(ValueError, match="k"):
        grid.level_tau(-1)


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
def test_invalid_grids_raise(beta, m, error, match):
    with pytest.raises(error, match=match):
        TimeGrid(beta, m)


def test_validate_enforces_the_actions_requirements():
    """link_multiple (the extrapolated action needs 8 | M - 1) and min_links (bisection with
    L levels needs M - 1 >= 2**L); the smallest grid, M = 3, is valid otherwise."""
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


def suggestion(message):
    match = re.search(r"nearest valid n_slices: ([\d, or]+)", message)
    assert match, message
    return [int(m) for m in re.findall(r"\d+", match.group(1))]


def test_error_lists_every_violation_and_suggests_nearest():
    """The message names every violated requirement and the nearest valid M (both, when
    equally far)."""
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
