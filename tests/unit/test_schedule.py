"""Tests for pigs.moves.MoveSchedule, using fake moves (independent of SingleBead)."""

import functools
import math
import sys
from typing import Any, cast

import numba
import numpy as np
import pytest

import pigs
from helpers.stats import assert_counts_match
from pigs.moves.base import ACCEPTS, ATTEMPTS, Move, MoveContext, MoveStats, counter_width
from pigs.moves.schedule import MoveSchedule
from pigs.path import TimeGrid

GRID = TimeGrid(1.0, 9)


class FakeMove(Move):
    """Counts attempts; adds ``int(scale)`` to the ACCEPTS column to show the scale."""

    def __init__(
        self, name, dof="translation", hint=1.0, n_levels=0, fail_validate=False, scale=1.0
    ):
        super().__init__(dof, scale=scale, name=name)
        self.hint = hint
        self._n_levels = n_levels
        self.fail_validate = fail_validate
        self.validated_with = None

    @property
    def n_levels(self):
        return self._n_levels

    def validate(self, grid):
        self.validated_with = grid
        if self.fail_validate:
            raise ValueError("fake validation failure")

    def build_kernel(self, context):
        @numba.njit
        def kernel(state, scratch, rng, scale, counts):
            counts[ATTEMPTS] += 1
            counts[ACCEPTS] += int(scale)

        return kernel

    def steps_hint(self, n_particles, grid):
        return self.hint


CONTEXTS = cast("dict[str, MoveContext]", {"translation": None, "rotation": None})


def _dummies():
    return np.zeros(2), np.zeros(2), np.random.Generator(np.random.PCG64DXSM(1))


def _rng(seed=1):
    return np.random.Generator(np.random.PCG64DXSM(seed))


def _schedule(weights, **kwargs):
    moves = [(FakeMove(f"m{i}"), w) for i, w in enumerate(weights)]
    return MoveSchedule(moves, **kwargs)


@functools.cache
def _compiled(weights):
    schedule = _schedule(weights)
    return schedule, schedule.build_sweep(CONTEXTS)


def _run(weights, n_steps, scales=None, seed=1):
    schedule, sweep = _compiled(weights)
    counts, _ = schedule.new_stats()
    state, scratch, _ = _dummies()
    if scales is None:
        scales = np.ones(len(weights))
    sweep(state, scratch, _rng(seed), np.asarray(scales, dtype=np.float64), n_steps, counts)
    return counts


# --- sweep behaviour ----------------------------------------------------------------


def test_single_move_does_exactly_n_steps():
    counts = _run((1.0,), 137)
    assert counts[0, ATTEMPTS] == 137


def test_zero_steps_does_nothing():
    assert not _run((1.0, 2.0), 0).any()


def test_each_move_gets_its_own_scale_and_row():
    scales = [1.0, 2.0, 3.0]
    counts = _run((1.0, 2.0, 5.0), 5000, scales=scales)
    for i, s in enumerate(scales):
        assert counts[i, ATTEMPTS] > 0
        # the fake adds int(scale) to ACCEPTS on each attempt: exact check
        assert counts[i, ACCEPTS] == counts[i, ATTEMPTS] * int(s)
    assert counts[:, ATTEMPTS].sum() == 5000


def test_selection_frequencies_match_weights():
    weights = (1.0, 2.0, 5.0)
    counts = _run(weights, 300_000, seed=7)
    assert counts[:, ATTEMPTS].sum() == 300_000
    # steps are independent draws, so chi-square is valid
    assert_counts_match(counts[:, ATTEMPTS], np.array(weights) / sum(weights))


def test_zero_weight_is_never_selected():
    for weights in [(1.0, 0.0, 2.0), (0.0, 1.0, 1.0), (1.0, 1.0, 0.0), (0.0, 0.0, 3.0)]:
        counts = _run(weights, 20_000)
        for i, w in enumerate(weights):
            if w == 0.0:
                assert not counts[i].any(), (weights, i)
        assert counts[:, ATTEMPTS].sum() == 20_000


def test_sweep_is_one_compiled_call():
    """The number of Python-level calls does not grow with n_steps."""
    weights = (1.0, 2.0, 5.0)
    schedule, sweep = _compiled(weights)
    counts, _ = schedule.new_stats()
    state, scratch, rng = _dummies()
    scales = np.ones(3)
    sweep(state, scratch, rng, scales, 5, counts)  # compile

    def count_calls(n_steps):
        calls = 0

        def profiler(frame, event, arg):
            nonlocal calls
            if event == "call":
                calls += 1

        sys.setprofile(profiler)
        try:
            sweep(state, scratch, rng, scales, n_steps, counts)
        finally:
            sys.setprofile(None)
        return calls

    calls_short = count_calls(10)
    calls_long = count_calls(100_000)
    assert calls_short < 100
    assert calls_long <= calls_short + 2


def test_same_seed_same_counts():
    a = _run((1.0, 2.0, 5.0), 10_000, seed=3)
    b = _run((1.0, 2.0, 5.0), 10_000, seed=3)
    c = _run((1.0, 2.0, 5.0), 10_000, seed=4)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


# --- construction -------------------------------------------------------------------


def test_attributes():
    m0, m1 = FakeMove("a"), FakeMove("b")
    schedule = cast("Any", MoveSchedule([(m0, 1), (m1, 3)]))  # attributes are documented only
    assert schedule.moves == (m0, m1)
    assert schedule.names == ("a", "b")
    assert schedule.weights.dtype == np.float64
    assert schedule.weights.tolist() == [1.0, 3.0]


def test_all_weights_zero_raises():
    with pytest.raises(ValueError, match=r"zero|weight"):
        _schedule((0.0, 0.0))


def test_empty_raises():
    with pytest.raises(ValueError, match="move"):
        MoveSchedule([])


@pytest.mark.parametrize("bad", [-1.0, math.nan, math.inf, -math.inf])
def test_bad_weight_raises(bad):
    with pytest.raises(ValueError, match="weight"):
        _schedule((1.0, bad))


def test_duplicate_names_raise():
    with pytest.raises(ValueError, match="name"):
        MoveSchedule([(FakeMove("x"), 1.0), (FakeMove("x"), 1.0)])


def test_bad_steps_per_sweep_raises():
    with pytest.raises(ValueError, match="steps_per_sweep"):
        _schedule((1.0,), steps_per_sweep=0)


@pytest.mark.parametrize("entry", [FakeMove("x"), (FakeMove("x"),), (1.0, FakeMove("x")), "ab"])
def test_non_pair_entry_raises(entry):
    with pytest.raises(TypeError):
        MoveSchedule(cast("Any", [entry]))


# --- steps_per_sweep ----------------------------------------------------------------


def test_explicit_steps_per_sweep_is_returned():
    schedule = _schedule((1.0,), steps_per_sweep=17)
    assert schedule.resolve_steps_per_sweep(5, GRID) == 17


def test_default_steps_per_sweep_sums_hints_of_active_moves():
    moves = [
        (FakeMove("a", hint=2.3), 1.0),
        (FakeMove("b", hint=100.0), 0.0),  # zero weight: excluded
        (FakeMove("c", hint=4.0), 2.0),
    ]
    assert MoveSchedule(moves).resolve_steps_per_sweep(5, GRID) == math.ceil(6.3)


def test_default_steps_per_sweep_at_least_one():
    schedule = MoveSchedule([(FakeMove("a", hint=0.0), 1.0)])
    assert schedule.resolve_steps_per_sweep(5, GRID) == 1


# --- validate -----------------------------------------------------------------------


def test_validate_rejects_missing_dof():
    system = pigs.System(2, translation=pigs.Translation(1, 0.5, pigs.OpenBoundary()))
    schedule = MoveSchedule([(FakeMove("r", dof="rotation"), 1.0)])
    with pytest.raises(ValueError, match="rotation"):
        schedule.validate(GRID, system)


def test_validate_accepts_present_dofs():
    system = pigs.System(
        2, translation=pigs.Translation(1, 0.5, pigs.OpenBoundary()), rotation=pigs.LinearRotor(1.0)
    )
    t, r = FakeMove("t"), FakeMove("r", dof="rotation")
    MoveSchedule([(t, 1.0), (r, 1.0)]).validate(GRID, system)
    assert t.validated_with is GRID
    assert r.validated_with is GRID


def test_validate_calls_move_validate():
    system = pigs.System(2, translation=pigs.Translation(1, 0.5, pigs.OpenBoundary()))
    schedule = MoveSchedule([(FakeMove("bad", fail_validate=True), 1.0)])
    with pytest.raises(ValueError, match="fake validation failure"):
        schedule.validate(GRID, system)


# --- new_stats ----------------------------------------------------------------------


def test_new_stats_layout_and_views():
    moves = [(FakeMove("a"), 1.0), (FakeMove("b", n_levels=3), 1.0), (FakeMove("c", n_levels=1), 0)]
    schedule = MoveSchedule(moves)
    counts, stats = schedule.new_stats()
    assert counts.dtype == np.int64
    assert counts.shape == (3, counter_width(3))
    assert not counts.any()
    assert len(stats) == 3
    assert all(isinstance(s, MoveStats) for s in stats)
    assert [s.to_dict()["name"] for s in stats] == ["a", "b", "c"]
    counts[1, ATTEMPTS] = 11
    counts[2, ACCEPTS] = 4
    assert [s.attempts for s in stats] == [0, 11, 0]
    assert [s.accepts for s in stats] == [0, 0, 4]
    assert stats[1].level_attempts.shape == (3,)
    assert stats[2].level_attempts.shape == (1,)


def test_new_stats_returns_fresh_arrays():
    schedule = _schedule((1.0,))
    a, _ = schedule.new_stats()
    b, _ = schedule.new_stats()
    a[0, ATTEMPTS] = 1
    assert b[0, ATTEMPTS] == 0


def test_stats_follow_the_sweep():
    schedule, sweep = _compiled((1.0, 3.0))
    counts, stats = schedule.new_stats()
    state, scratch, rng = _dummies()
    sweep(state, scratch, rng, np.ones(2), 1000, counts)
    assert stats[0].attempts + stats[1].attempts == 1000
