"""Tests for pigs.moves.base.MoveStats and the Move base class."""

import json
import math

import numpy as np
import pytest

from pigs.moves.base import (
    ACCEPTS,
    ATTEMPTS,
    LEVELS,
    NEGATIVE_WEIGHTS,
    Move,
    MoveStats,
    counter_width,
)


class DummyMove(Move):
    def build_kernel(self, context):
        raise NotImplementedError

    def steps_hint(self, n_particles, grid):
        return 1.0


def _plain(value):
    """Recursively assert that ``value`` is made only of str/int/float/list/dict."""
    t = type(value)
    assert t in (str, int, float, list, dict), f"non-plain type {t}"
    if t is list:
        for item in value:
            _plain(item)
    if t is dict:
        for key, item in value.items():
            assert type(key) is str, f"non-str key {key!r}"
            _plain(item)


# --- MoveStats construction ---------------------------------------------------------


def test_default_row_is_zero_int64():
    stats = MoveStats("m")
    assert stats.attempts == stats.accepts == stats.negative_weights == 0
    assert stats.level_attempts.shape == (0,)
    assert stats.level_attempts.dtype == np.int64


def test_own_row_has_counter_width():
    stats = MoveStats("m", n_levels=4)
    assert stats.level_attempts.shape == (4,)
    assert stats.level_accepts.shape == (4,)
    assert stats.level_attempts.dtype == np.int64
    assert stats.level_accepts.dtype == np.int64
    assert not stats.level_attempts.any()
    assert not stats.level_accepts.any()


def test_name_is_kept():
    assert MoveStats("abc").to_dict()["name"] == "abc"


def test_is_a_view_of_the_row():
    n_levels = 3
    arr = np.zeros((2, counter_width(n_levels)), dtype=np.int64)
    stats = MoveStats("m", n_levels, counts=arr[1])
    arr[1, ATTEMPTS] = 10
    arr[1, ACCEPTS] = 4
    arr[1, NEGATIVE_WEIGHTS] = 2
    arr[1, LEVELS : LEVELS + n_levels] = [9, 8, 7]
    arr[1, LEVELS + n_levels : LEVELS + 2 * n_levels] = [3, 2, 1]
    assert stats.attempts == 10
    assert stats.accepts == 4
    assert stats.negative_weights == 2
    assert stats.level_attempts.tolist() == [9, 8, 7]
    assert stats.level_accepts.tolist() == [3, 2, 1]
    # later writes show up too
    arr[1, ATTEMPTS] += 5
    arr[1, LEVELS + n_levels] = 99
    assert stats.attempts == 15
    assert stats.level_accepts.tolist() == [99, 2, 1]


def test_level_arrays_are_views():
    arr = np.zeros(counter_width(2), dtype=np.int64)
    stats = MoveStats("m", 2, counts=arr)
    stats.level_attempts[1] = 5
    stats.level_accepts[0] = 6
    assert arr[LEVELS + 1] == 5
    assert arr[LEVELS + 2] == 6


def test_longer_row_is_fine():
    arr = np.zeros(counter_width(1) + 5, dtype=np.int64)
    stats = MoveStats("m", 1, counts=arr)
    arr[LEVELS] = 7
    arr[LEVELS + 1] = 3
    arr[-1] = 123  # extra column must not leak into the level counters
    assert stats.level_attempts.tolist() == [7]
    assert stats.level_accepts.tolist() == [3]


def test_counts_are_python_ints():
    arr = np.array([5, 3, 1], dtype=np.int64)
    stats = MoveStats("m", counts=arr)
    assert type(stats.attempts) is int
    assert type(stats.accepts) is int
    assert type(stats.negative_weights) is int


def test_acceptance():
    arr = np.zeros(counter_width(0), dtype=np.int64)
    stats = MoveStats("m", counts=arr)
    assert math.isnan(stats.acceptance)
    arr[ATTEMPTS] = 8
    arr[ACCEPTS] = 2
    assert stats.acceptance == 0.25
    assert type(stats.acceptance) is float


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n_levels": -1}, "n_levels"),
        ({"counts": np.zeros(3, dtype=np.int32)}, "int64"),
        ({"counts": np.zeros(3, dtype=np.float64)}, "int64"),
        ({"counts": np.zeros((2, 3), dtype=np.int64)}, r"1-D|dimension|shape"),
        ({"n_levels": 2, "counts": np.zeros(counter_width(2) - 1, dtype=np.int64)}, None),
        ({"counts": np.zeros(counter_width(0) - 1, dtype=np.int64)}, None),
    ],
)
def test_constructor_errors(kwargs, match):
    with pytest.raises(ValueError, match=match):
        MoveStats("m", **kwargs)


# --- to_dict / from_dict ------------------------------------------------------------


def test_to_dict_is_plain_data_with_documented_keys():
    arr = np.zeros(counter_width(2), dtype=np.int64)
    arr[ATTEMPTS], arr[ACCEPTS], arr[NEGATIVE_WEIGHTS] = 10, 5, 1
    arr[LEVELS : LEVELS + 2] = [10, 6]
    arr[LEVELS + 2 : LEVELS + 4] = [5, 2]
    d = MoveStats("bis", 2, counts=arr).to_dict()
    assert set(d) == {
        "name",
        "attempts",
        "accepts",
        "negative_weights",
        "acceptance",
        "level_attempts",
        "level_accepts",
    }
    _plain(d)
    assert d["name"] == "bis"
    assert type(d["attempts"]) is int
    assert type(d["acceptance"]) is float
    assert d["acceptance"] == 0.5
    assert d["level_attempts"] == [10, 6]
    assert d["level_accepts"] == [5, 2]
    json.dumps(d)


def test_to_dict_zero_attempts_is_plain():
    d = MoveStats("m").to_dict()
    _plain(d)
    assert d["level_attempts"] == []
    assert math.isnan(d["acceptance"])


def test_round_trip():
    arr = np.zeros(counter_width(3), dtype=np.int64)
    arr[:] = np.arange(len(arr)) + 1
    d = MoveStats("m", 3, counts=arr).to_dict()
    back = MoveStats.from_dict(d)
    assert back.to_dict() == d


@pytest.mark.parametrize("big", [2**31 + 1, 2**32 + 5, 2**40 + 3, 2**62 - 1])
def test_large_counts_survive_round_trip(big):
    """Counts beyond 32 bits do not overflow (legacy B4: the Fortran counters did)."""
    arr = np.zeros(counter_width(2), dtype=np.int64)
    arr[ATTEMPTS] = big
    arr[ACCEPTS] = big - 1
    arr[NEGATIVE_WEIGHTS] = big - 2
    arr[LEVELS : LEVELS + 2] = [big, big - 3]
    arr[LEVELS + 2 : LEVELS + 4] = [big - 4, big - 5]
    stats = MoveStats("m", 2, counts=arr)
    d = stats.to_dict()
    json.loads(json.dumps(d))
    back = MoveStats.from_dict(json.loads(json.dumps(d)))
    assert back.attempts == big
    assert back.accepts == big - 1
    assert back.negative_weights == big - 2
    assert back.level_attempts.tolist() == [big, big - 3]
    assert back.level_accepts.tolist() == [big - 4, big - 5]
    assert back.level_attempts.dtype == np.int64


# --- Move base class ----------------------------------------------------------------


def test_move_defaults():
    m = DummyMove("translation")
    assert m.dof == "translation"
    assert m.scale == 1.0
    assert m.name == "DummyMove(translation)"
    assert m.n_levels == 0


def test_move_explicit_name_and_scale():
    m = DummyMove("rotation", scale=2.5, name="mine")
    assert m.name == "mine"
    assert m.scale == 2.5


@pytest.mark.parametrize("dof", ["spin", "", "Translation"])
def test_move_rejects_unknown_dof(dof):
    with pytest.raises(ValueError, match="dof"):
        DummyMove(dof)


@pytest.mark.parametrize("scale", [0.0, -1.0, math.nan, math.inf, -math.inf])
def test_move_rejects_bad_scale(scale):
    with pytest.raises(ValueError, match="scale"):
        DummyMove("translation", scale=scale)
