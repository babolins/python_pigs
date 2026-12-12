"""``MoveSchedule``, ``MoveStats``, ``Move`` base class, and default-schedule sampling."""

import functools
import json
import math
from typing import Any, cast

import numpy as np
import pytest

import pigs
from helpers.harness import schedule_sampler, schedule_setup
from helpers.reference import GaussianPath
from helpers.stats import DEFAULT_ALPHA, assert_counts_match, assert_mean_close
from pigs.moves.base import (
    ACCEPTS,
    ATTEMPTS,
    NEGATIVE_WEIGHTS,
    STAGES,
    Move,
    MoveStats,
    counter_width,
)
from pigs.moves.schedule import MoveSchedule, default_schedule
from pigs.path import TimeGrid

GRID = TimeGrid(1.0, 9)


class FakeMove(Move):
    """Counts attempts; adds ``int(scale)`` to the ACCEPTS column to show the scale."""

    def __init__(
        self, name, dof="translation", hint=1.0, n_stages=0, fail_validate=False, scale=1.0
    ):
        super().__init__(dof, scale=scale, name=name)
        self.hint = hint
        self._n_stages = n_stages
        self.fail_validate = fail_validate
        self.validated_with = None

    @property
    def n_stages(self):
        return self._n_stages

    def validate(self, grid):
        self.validated_with = grid
        if self.fail_validate:
            raise ValueError("fake validation failure")

    def steps_hint(self, n_particles, grid):
        return self.hint


def _rng(seed=1):
    return np.random.Generator(np.random.PCG64DXSM(seed))


def _schedule(weights, **kwargs):
    moves = [(FakeMove(f"m{i}"), w) for i, w in enumerate(weights)]
    return MoveSchedule(moves, **kwargs)


# --- construction -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("moves", "error", "match"),
    [
        ([], ValueError, "move"),
        ([(FakeMove("a"), 0.0), (FakeMove("b"), 0.0)], ValueError, "weight"),
        ([(FakeMove("a"), 1.0), (FakeMove("b"), math.nan)], ValueError, "weight"),
        ([(FakeMove("a"), 1.0), (FakeMove("b"), -1.0)], ValueError, "weight"),
        ([(FakeMove("x"), 1.0), (FakeMove("x"), 1.0)], ValueError, "name"),
        ([(FakeMove("x"),)], TypeError, None),
    ],
)
def test_invalid_schedules_raise(moves, error, match):
    with pytest.raises(error, match=match):
        MoveSchedule(cast("Any", moves))
    with pytest.raises(ValueError, match="steps_per_sweep"):
        _schedule((1.0,), steps_per_sweep=0)
    assert _schedule((1.0,), steps_per_sweep=1).resolve_steps_per_sweep(5, GRID) == 1


# --- steps_per_sweep ----------------------------------------------------------------


def _rule_schedule(*specs):
    """Schedule of fake moves from ``(dof, hint, weight)`` triples."""
    moves = [(FakeMove(f"m{i}", dof=d, hint=h), w) for i, (d, h, w) in enumerate(specs)]
    return MoveSchedule(moves)


def test_default_steps_per_sweep_two_moves_on_one_dof():
    # Summing the hints would give 3 + 5 = 8; the rule combines coverage rates instead.
    # Weights 1 and 2, hints 3 and 5: W = 3, sum(w/h) = 1/3 + 2/5 = 11/15,
    # W / sum = 45/11 = 4.09 -> 5. Scaling both weights changes nothing (W = 6, 22/15 -> same).
    for weights in [(1.0, 2.0), (2.0, 4.0)]:
        schedule = _rule_schedule(
            ("translation", 3.0, weights[0]), ("translation", 5.0, weights[1])
        )
        assert schedule.resolve_steps_per_sweep(5, GRID) == 5


def test_default_steps_per_sweep_covers_the_least_covered_dof_once():
    # Weights 1 (translation) and 3 (rotation), W = 4. Translation takes W / (1 / h_t) = 4 h_t
    # steps to be covered once, rotation 4 h_r / 3; the result is the larger.
    # h_t = 2.5, h_r = 10: 10 and 13.33 -> 14 (rotation is the least covered).
    # h_t = 5.3, h_r = 3: 21.2 and 4 -> 22 (translation is). Summing the hints would give 13 and 9.
    both = _rule_schedule(("translation", 2.5, 1.0), ("rotation", 10.0, 3.0))
    assert both.resolve_steps_per_sweep(5, GRID) == 14
    both = _rule_schedule(("translation", 5.3, 1.0), ("rotation", 3.0, 3.0))
    assert both.resolve_steps_per_sweep(5, GRID) == 22


def test_default_steps_per_sweep_ignores_zero_weight_moves():
    # Only "a" counts: W = 1, W / (1 / 3.5) = 3.5 -> 4. A zero-weight rotation move
    # (hint 100) neither adds steps nor makes its DOF count as a DOF to cover.
    schedule = _rule_schedule(("translation", 3.5, 1.0), ("rotation", 100.0, 0.0))
    assert schedule.resolve_steps_per_sweep(5, GRID) == 4
    # Same-DOF zero-weight move: "a" 2.3 w1, "c" 4 w2, "b" excluded.
    # W = 3, sum(w/h) = 1/2.3 + 2/4 = 0.9348, 3 / 0.9348 = 3.21 -> 4
    # (summing the hints: ceil(6.3) = 7).
    moves = [
        (FakeMove("a", hint=2.3), 1.0),
        (FakeMove("b", hint=100.0), 0.0),
        (FakeMove("c", hint=4.0), 2.0),
    ]
    assert MoveSchedule(moves).resolve_steps_per_sweep(5, GRID) == 4


def test_steps_hints_and_exact_integer_rounding():
    """Bisection(L=3) hint is N * M / (2**3 - 1) = N*M/7 (not 2*3-1); SingleBead hint is N * M;
    an exact integer quotient like 4 / (1/6) == 24 does not round up to 25."""
    grid = TimeGrid(1.0, 17)
    assert pigs.Bisection("translation", levels=3).steps_hint(2, grid) == pytest.approx(
        2 * 17 / 7, rel=1e-13
    )
    assert pigs.SingleBead("translation").steps_hint(3, grid) == pytest.approx(3 * 17, rel=1e-13)
    # W = 3, w = 1 on hint = 1/3 -> total / coverage = 3 / 3 = 1; 4 / (1/6) = 24 exactly
    sched = _rule_schedule(("translation", 6.0, 1.0), ("rotation", 6.0, 3.0))
    assert sched.resolve_steps_per_sweep(1, grid) == 24


# --- validate -----------------------------------------------------------------------


def test_validate_rejects_missing_dof():
    system = pigs.System(2, translation=pigs.Translation(1, 0.5, pigs.OpenBoundary()))
    schedule = MoveSchedule([(FakeMove("r", dof="rotation"), 1.0)])
    with pytest.raises(ValueError, match="rotation"):
        schedule.validate(GRID, system)


def test_validate_calls_move_validate():
    system = pigs.System(2, translation=pigs.Translation(1, 0.5, pigs.OpenBoundary()))
    schedule = MoveSchedule([(FakeMove("bad", fail_validate=True), 1.0)])
    with pytest.raises(ValueError, match="fake validation failure"):
        schedule.validate(GRID, system)


def test_validate_rejects_bisection_level_too_large_for_the_grid():
    system = pigs.System(2, translation=pigs.Translation(1, 0.5, pigs.OpenBoundary()))
    schedule = MoveSchedule([(pigs.Bisection("translation", levels=4), 1.0)])
    with pytest.raises(ValueError):  # 16 slices = 15 links < 2**4
        schedule.validate(TimeGrid(1.0, 16), system)
    schedule.validate(TimeGrid(1.0, 17), system)  # 16 links = 2**4: allowed


# --- new_stats ----------------------------------------------------------------------


def test_new_stats_layout_and_views():
    moves = [(FakeMove("a"), 1.0), (FakeMove("b", n_stages=3), 1.0), (FakeMove("c", n_stages=1), 0)]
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
    assert stats[1].stage_attempts.shape == (3,)


# --- default_schedule ---------------------------------------------------------------

SYSTEMS = {
    "translation": lambda: pigs.System(2, translation=pigs.Translation(1, 0.5)),
    "rotation": lambda: pigs.System(2, rotation=pigs.LinearRotor(1.0)),
    "both": lambda: pigs.System(
        2, translation=pigs.Translation(1, 0.5), rotation=pigs.LinearRotor(1.0)
    ),
}
# M -> (L, rigid weight): L = min(3, max_level) with max_level = floor(log2(M - 1)), and the
# rigid weight (2**L - 1) / (9 M).
#   M = 3:  max_level 1, L = 1, 1 / 27
#   M = 5:  max_level 2, L = 2, 3 / 45
#   M = 17: max_level 4, L = 3, 7 / 153
DEFAULTS = {3: (1, 1 / 27), 17: (3, 7 / 153)}


@pytest.mark.parametrize("n_slices", sorted(DEFAULTS))
@pytest.mark.parametrize("kind", ["translation", "both"])
def test_default_schedule_contents(kind, n_slices):
    levels, rigid_weight = DEFAULTS[n_slices]
    system, grid = SYSTEMS[kind](), TimeGrid(1.0, n_slices)
    schedule = default_schedule(system, grid)
    dofs = ["translation", "rotation"] if kind == "both" else [kind]
    # Per DOF (translation first): Bisection, then RigidMove.
    assert [type(m) for m in schedule.moves] == [pigs.Bisection, pigs.RigidMove] * len(dofs)
    assert [m.dof for m in schedule.moves] == [d for d in dofs for _ in range(2)]
    for move in schedule.moves[::2]:
        assert isinstance(move, pigs.Bisection)
        assert move.levels == levels
    assert schedule.weights.tolist() == pytest.approx([1.0, rigid_weight] * len(dofs), rel=1e-12)
    assert len(set(schedule.names)) == len(schedule.names)
    assert schedule.steps_per_sweep is None
    schedule.validate(grid, system)


# --- end-to-end behaviour -----------------------------------------------------------

N, M, BETA = 2, 9, 2.0


def _mixed_problem():
    system = pigs.System(N, translation=pigs.Translation(1, 0.5), rotation=pigs.LinearRotor(1.0))
    return (
        system,
        pigs.TimeGrid(BETA, M),
        pigs.HarmonicTrap(1.0) + pigs.ExternalField(1.0),
        pigs.GaussianTrial(0.3) * pigs.FieldAlignedRotorTrial(0.5),
        pigs.PrimitiveAction(),
    )


@functools.cache
def _frozen_setup():
    moves = MoveSchedule([(pigs.Bisection("translation", levels=2), 1.0)])
    return schedule_setup(*_mixed_problem(), moves, seed=5)


@functools.cache
def _mixed_setup():
    moves = MoveSchedule(
        [
            (pigs.Bisection("translation", levels=3), 1.0),
            (pigs.Bisection("rotation", levels=2), 3.0),
        ]
    )
    return schedule_setup(*_mixed_problem(), moves, seed=6)


def test_dof_without_moves_is_frozen():
    setup = _frozen_setup()
    setup.counts[:] = 0
    u0, x0 = setup.path.u.copy(), setup.path.x.copy()
    setup.run_steps(
        setup.state, setup.scratch, _rng(2), setup.scales, 200 * setup.steps_per_sweep, setup.counts
    )
    assert np.array_equal(setup.path.u, u0)  # bit for bit
    assert not np.array_equal(setup.path.x, x0)
    assert setup.stats[0].attempts == 200 * setup.steps_per_sweep


def test_mixed_moves_follow_their_weights():
    """Selection is by independent draws, so the attempt counts are multinomial with
    probabilities 1/4 and 3/4 (chi-square valid). Equal selection (a weights bug) would
    give 20000 / 20000 against the expected 10000 / 30000, a chi-square of 4000 for 1 dof."""
    setup = _mixed_setup()
    setup.counts[:] = 0
    x0, u0 = setup.path.x.copy(), setup.path.u.copy()
    n_steps = 40_000
    setup.run_steps(setup.state, setup.scratch, _rng(3), setup.scales, n_steps, setup.counts)
    attempts = setup.counts[:, ATTEMPTS]
    assert attempts.sum() == n_steps
    assert_counts_match(attempts, [0.25, 0.75])
    assert not np.array_equal(setup.path.x, x0)  # both DOFs move
    assert not np.array_equal(setup.path.u, u0)
    assert setup.stats[0].accepts > 0
    assert setup.stats[1].accepts > 0
    # hints 18/7 (L = 3) and 6 (L = 2): max(4 / (1 / (18/7)), 4 / (3 / 6)) = 10.29 -> 11
    assert setup.steps_per_sweep == 11


@functools.cache
def _oscillator():
    system = pigs.System(1, translation=pigs.Translation(1, 0.5))
    grid = pigs.TimeGrid(2.0, 17)
    setup = schedule_setup(
        system,
        grid,
        pigs.HarmonicTrap(1.0),
        pigs.GaussianTrial(0.3),
        pigs.PrimitiveAction(),
        default_schedule(system, grid),
        initial=(np.zeros((1, 1)), np.zeros((1, 0))),
    )
    return setup, schedule_sampler(setup)


def test_default_schedule_reproduces_the_gaussian_path():
    """Oscillator (M = 17, alpha = 0.3) under the full default schedule (Bisection L = 3 plus
    RigidMove): all bead means and pair covariances match GaussianPath."""
    setup, run = _oscillator()
    n_slices = setup.path.grid.n_slices
    cov = GaussianPath(2.0, n_slices, lam=0.5, k=1.0, trial_alpha=0.3).covariance[:, 0, :, 0]
    row, col = np.triu_indices(n_slices)
    rng = _rng(11)
    run(rng, 2_000, setup.steps_per_sweep)  # burn in
    x = run(rng, 200_000, setup.steps_per_sweep)[:, :, 0, 0]
    # The move selection is independent per step: 7/160 of the steps are rigid.
    weights = setup.schedule.weights
    assert_counts_match(setup.counts[:, ATTEMPTS], weights / weights.sum())
    assert_mean_close(x, 0.0, DEFAULT_ALPHA / 2, atol=0.0)
    assert_mean_close(x[:, row] * x[:, col], cov[row, col], DEFAULT_ALPHA / 2)


# --- MoveStats and Move base class --------------------------------------------------


def test_move_stats_view_acceptance_and_json_roundtrip():
    """MoveStats is a live view over a counter row, reports NaN acceptance at 0 attempts,
    does not leak extra trailing columns, and survives JSON round-trips past 32-bit ints."""
    empty = MoveStats("m", n_stages=4)
    assert empty.attempts == empty.accepts == empty.negative_weights == 0
    assert math.isnan(empty.acceptance)
    extra = np.zeros(counter_width(1) + 5, dtype=np.int64)
    extra[-1] = 123
    assert MoveStats("m", 1, counts=extra).stage_accepts.tolist() == [0]

    big = 2**40 + 3
    arr = np.zeros((2, counter_width(2)), dtype=np.int64)
    stats = MoveStats("bis", 2, counts=arr[1])
    arr[1, ATTEMPTS], arr[1, ACCEPTS], arr[1, NEGATIVE_WEIGHTS] = big, big - 1, big - 2
    arr[1, STAGES : STAGES + 2] = [big, big - 3]
    arr[1, STAGES + 2 : STAGES + 4] = [big - 4, big - 5]
    assert stats.attempts == big and stats.accepts == big - 1 and stats.negative_weights == big - 2
    assert stats.acceptance == pytest.approx((big - 1) / big, rel=1e-15)
    assert stats.stage_attempts.tolist() == [big, big - 3]
    assert stats.stage_accepts.tolist() == [big - 4, big - 5]

    d = stats.to_dict()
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
    back = MoveStats.from_dict(json.loads(json.dumps(d)))
    assert back.attempts == big and back.accepts == big - 1 and back.negative_weights == big - 2
    assert back.stage_attempts.tolist() == [big, big - 3]
    assert back.stage_accepts.tolist() == [big - 4, big - 5]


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
def test_move_stats_invalid_args_raise(kwargs, match):
    with pytest.raises(ValueError, match=match):
        MoveStats("m", **kwargs)


def test_move_base_names_and_validation():
    assert FakeMove(name=None, dof="rotation").name == "FakeMove(rotation)"
    assert FakeMove("mine", dof="rotation", scale=2.5).name == "mine"
    with pytest.raises(ValueError, match="dof"):
        FakeMove("bad", dof="spin")
    for scale in (0.0, -1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="scale"):
            FakeMove("bad", scale=scale)
