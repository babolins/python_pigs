"""Tests for pigs.moves.MoveSchedule, using fake moves (independent of SingleBead)."""

import functools
import math
import sys
from typing import Any, cast

import numba
import numpy as np
import pytest

import pigs
from helpers.harness import schedule_sampler, schedule_setup
from helpers.reference import GaussianPath
from helpers.stats import DEFAULT_ALPHA, assert_counts_match, assert_mean_close
from pigs.moves.base import ACCEPTS, ATTEMPTS, Move, MoveContext, MoveStats, counter_width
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
    return schedule, schedule.build_runner(CONTEXTS)


def _run(weights, n_steps, scales=None, seed=1):
    schedule, run_steps = _compiled(weights)
    counts, _ = schedule.new_stats()
    state, scratch, _ = _dummies()
    if scales is None:
        scales = np.ones(len(weights))
    run_steps(state, scratch, _rng(seed), np.asarray(scales, dtype=np.float64), n_steps, counts)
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
    schedule, run_steps = _compiled(weights)
    counts, _ = schedule.new_stats()
    state, scratch, rng = _dummies()
    scales = np.ones(3)
    run_steps(state, scratch, rng, scales, 5, counts)  # compile

    def count_calls(n_steps):
        calls = 0

        def profiler(frame, event, arg):
            nonlocal calls
            if event == "call":
                calls += 1

        sys.setprofile(profiler)
        try:
            run_steps(state, scratch, rng, scales, n_steps, counts)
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


def _rule_schedule(*specs):
    """Schedule of fake moves from ``(dof, hint, weight)`` triples."""
    moves = [(FakeMove(f"m{i}", dof=d, hint=h), w) for i, (d, h, w) in enumerate(specs)]
    return MoveSchedule(moves)


def test_explicit_steps_per_sweep_is_returned():
    schedule = _schedule((1.0,), steps_per_sweep=17)
    assert schedule.resolve_steps_per_sweep(5, GRID) == 17


def test_default_steps_per_sweep_of_one_move_is_its_hint():
    # One move on its DOF: W / (w / h) = h = 6.5 for any weight; ceil -> 7.
    for weight in (1.0, 3.0):
        schedule = _rule_schedule(("translation", 6.5, weight))
        assert schedule.resolve_steps_per_sweep(5, GRID) == 7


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


def test_default_steps_per_sweep_at_least_one():
    # A hint of 0 is invalid (hints must be positive). A tiny
    # hint gives W / (w / h) = 0.01, which the rule raises to 1.
    schedule = MoveSchedule([(FakeMove("a", hint=0.01), 1.0)])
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


def test_validate_rejects_bisection_level_too_large_for_the_grid():
    system = pigs.System(2, translation=pigs.Translation(1, 0.5, pigs.OpenBoundary()))
    schedule = MoveSchedule([(pigs.Bisection("translation", levels=4), 1.0)])
    with pytest.raises(ValueError):  # 16 slices = 15 links < 2**4
        schedule.validate(TimeGrid(1.0, 16), system)
    schedule.validate(TimeGrid(1.0, 17), system)  # 16 links = 2**4: allowed


def test_validate_rejects_real_move_on_absent_dof():
    system = pigs.System(2, translation=pigs.Translation(1, 0.5, pigs.OpenBoundary()))
    schedule = MoveSchedule([(pigs.Bisection("rotation", levels=2), 1.0)])
    with pytest.raises(ValueError, match="rotation"):
        schedule.validate(GRID, system)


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
    assert stats[2].stage_attempts.shape == (1,)


def test_new_stats_returns_fresh_arrays():
    schedule = _schedule((1.0,))
    a, _ = schedule.new_stats()
    b, _ = schedule.new_stats()
    a[0, ATTEMPTS] = 1
    assert b[0, ATTEMPTS] == 0


def test_stats_follow_the_sweep():
    schedule, run_steps = _compiled((1.0, 3.0))
    counts, stats = schedule.new_stats()
    state, scratch, rng = _dummies()
    run_steps(state, scratch, rng, np.ones(2), 1000, counts)
    assert stats[0].attempts + stats[1].attempts == 1000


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
DEFAULTS = {3: (1, 1 / 27), 5: (2, 3 / 45), 17: (3, 7 / 153)}


@pytest.mark.parametrize("n_slices", sorted(DEFAULTS))
@pytest.mark.parametrize("kind", sorted(SYSTEMS))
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
    # Also covers what a Simulation-level test would: the runner is the one Simulation uses.
    setup = _frozen_setup()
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
    # Hints: N * M / (2**L - 1) = 18 / 7 (translation, L = 3) and 18 / 3 = 6 (rotation, L = 2).
    # W = 4; translation: 4 / (1 / (18/7)) = 72/7 = 10.29; rotation: 4 / (3 / 6) = 8.
    # The larger, rounded up: 11. (Summing the hints would give ceil(8.57) = 9.)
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
    """Harmonic oscillator (lam = 1/2, k = 1, beta = 2, M = 17, alpha = 0.3) under the
    full default schedule (Bisection L = 3 plus RigidMove): all bead means and pair
    covariances match GaussianPath.

    Effect size: a default schedule whose moves are individually valid but wrongly
    composed or dispatched (e.g. the rigid move applied with the bisection's counters or
    scale, or a move run on the wrong DOF's path) leaves the stationary distribution
    wrong by an amount that depends on the bug. For scale, the end-bead variance is 0.628
    here against 1.035 for a missing trial ratio (alpha -> 0) and the centre variance
    0.534 against 0.655, i.e. several percent of a ~1e-3 standard error at 2e5 sweeps;
    a rigid move missing the trial ratio, with 4.4% of the steps, shifts the variances by
    a fraction of those differences. # guessed: tau_int of a sweep (3 steps) <= 30."""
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


# --- performance structure ----------------------------------------------------------


def _freevar(dispatcher, name):
    code = dispatcher.py_func.__code__
    return dispatcher.py_func.__closure__[code.co_freevars.index(name)].cell_contents


def test_move_kernels_and_dispatch_are_inlined():
    """``inline="always"`` on the compiled move kernels, the dispatch chain and
    ``run_steps`` removes the atomic reference counting on ~25 array arguments per move
    attempt (measured 1.2-1.6x faster); this guards against an accidental revert."""
    moves = MoveSchedule(
        [
            (pigs.SingleBead("translation"), 1.0),
            (pigs.RigidMove("translation"), 1.0),
            (pigs.Bisection("rotation", levels=2), 1.0),
        ]
    )
    run_steps = schedule_setup(*_mixed_problem(), moves).run_steps
    inlined = {"run_steps": run_steps}
    chain = _freevar(run_steps, "dispatch")
    kernels = 0
    while True:
        inlined[f"dispatch{len(inlined)}"] = chain
        names = chain.py_func.__code__.co_freevars
        for name in ("kernel", "first"):
            if name in names:
                inlined[f"kernel{kernels}"] = _freevar(chain, name)
                kernels += 1
        if "previous" not in names:
            break
        chain = _freevar(chain, "previous")
    assert kernels == 3
    for name, dispatcher in inlined.items():
        assert cast(Any, dispatcher).targetoptions.get("inline") == "always", name
