"""``MoveStats`` (a view of a counter row, plain-data round trip) and the ``Move`` base class."""

import json
import math

import numpy as np
import pytest

from pigs.moves.base import (
    ACCEPTS,
    ATTEMPTS,
    NEGATIVE_WEIGHTS,
    STAGES,
    Move,
    MoveStats,
    counter_width,
)


class DummyMove(Move):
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


def test_default_row_is_zero_and_a_longer_row_does_not_leak():
    stats = MoveStats("m", n_stages=4)
    assert stats.attempts == stats.accepts == stats.negative_weights == 0
    assert stats.stage_attempts.shape == stats.stage_accepts.shape == (4,)
    assert stats.stage_attempts.dtype == np.int64
    arr = np.zeros(counter_width(1) + 5, dtype=np.int64)
    arr[-1] = 123  # an extra column must not leak into the stage counters
    assert MoveStats("m", 1, counts=arr).stage_accepts.tolist() == [0]


def test_is_a_view_of_the_row():
    n_stages = 3
    arr = np.zeros((2, counter_width(n_stages)), dtype=np.int64)
    stats = MoveStats("m", n_stages, counts=arr[1])
    arr[1, ATTEMPTS] = 10
    arr[1, ACCEPTS] = 4
    arr[1, NEGATIVE_WEIGHTS] = 2
    arr[1, STAGES : STAGES + n_stages] = [9, 8, 7]
    arr[1, STAGES + n_stages : STAGES + 2 * n_stages] = [3, 2, 1]
    assert stats.attempts == 10
    assert stats.accepts == 4
    assert stats.negative_weights == 2
    assert stats.stage_attempts.tolist() == [9, 8, 7]
    assert stats.stage_accepts.tolist() == [3, 2, 1]
    # later writes show up too
    arr[1, ATTEMPTS] += 5
    arr[1, STAGES + n_stages] = 99
    assert stats.attempts == 15
    assert stats.stage_accepts.tolist() == [99, 2, 1]


def test_counts_are_python_ints_and_acceptance_is_their_ratio():
    arr = np.zeros(counter_width(0), dtype=np.int64)
    stats = MoveStats("m", counts=arr)
    assert math.isnan(stats.acceptance)
    arr[ATTEMPTS] = 8
    arr[ACCEPTS] = 2
    assert stats.acceptance == 0.25
    assert type(stats.acceptance) is float and type(stats.attempts) is int


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n_stages": -1}, "n_stages"),
        ({"counts": np.zeros(3, dtype=np.int32)}, "int64"),
        ({"counts": np.zeros((2, 3), dtype=np.int64)}, r"1-D|dimension|shape"),
        ({"n_stages": 2, "counts": np.zeros(counter_width(2) - 1, dtype=np.int64)}, None),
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
    arr[STAGES : STAGES + 2] = [10, 6]
    arr[STAGES + 2 : STAGES + 4] = [5, 2]
    d = MoveStats("bis", 2, counts=arr).to_dict()
    assert set(d) == {
        "name",
        "attempts",
        "accepts",
        "negative_weights",
        "coarse_dominated",
        "acceptance",
        "stage_attempts",
        "stage_accepts",
    }
    _plain(d)
    assert d["name"] == "bis"
    assert type(d["attempts"]) is int
    assert type(d["acceptance"]) is float
    assert d["acceptance"] == 0.5
    assert d["stage_attempts"] == [10, 6]
    assert d["stage_accepts"] == [5, 2]
    json.dumps(d)


def test_dict_round_trip_keeps_counts_beyond_32_bits():
    big = 2**40 + 3
    arr = np.zeros(counter_width(2), dtype=np.int64)
    arr[ATTEMPTS] = big
    arr[ACCEPTS] = big - 1
    arr[NEGATIVE_WEIGHTS] = big - 2
    arr[STAGES : STAGES + 2] = [big, big - 3]
    arr[STAGES + 2 : STAGES + 4] = [big - 4, big - 5]
    stats = MoveStats("m", 2, counts=arr)
    d = stats.to_dict()
    json.loads(json.dumps(d))
    back = MoveStats.from_dict(json.loads(json.dumps(d)))
    assert back.attempts == big
    assert back.accepts == big - 1
    assert back.negative_weights == big - 2
    assert back.stage_attempts.tolist() == [big, big - 3]
    assert back.stage_accepts.tolist() == [big - 4, big - 5]
    assert back.stage_attempts.dtype == np.int64


# --- Move base class ----------------------------------------------------------------


def test_move_names_and_validation():
    assert DummyMove("rotation").name == "DummyMove(rotation)"
    assert DummyMove("rotation", scale=2.5, name="mine").name == "mine"
    with pytest.raises(ValueError, match="dof"):
        DummyMove("spin")
    for scale in (0.0, -1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="scale"):
            DummyMove("translation", scale=scale)
