"""``pigs._core.Engine`` around the moves (tested in their own files): ``run_steps`` is a
selection draw ``u = rng.random() * total`` plus ``attempt`` of the first move with
``u < cumulative``; ``scales``/``counts`` are shared with Python. ``recompute``/``project`` are
tested in test_periodic_check.py."""

import importlib
import threading
import time
from functools import cache
from typing import Any

import numpy as np
import pytest

import pigs
from helpers.harness import ScheduleSetup, reset_path, schedule_setup
from pigs.moves.base import ACCEPTS, ATTEMPTS, STAGES, counter_width
from pigs.moves.schedule import MoveSchedule

M = 9
N = 3
WEIGHTS = (1.0, 2.0, 5.0)
KINDS = [
    ("single_bead", "translation", 0),
    ("rigid", "translation", 0),
    ("bisection", "rotation", 2),
]


def make_rng(seed: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64DXSM(seed))


def core() -> Any:
    return importlib.import_module("pigs._core")


def _setup(system, potential, trial, schedule, grid=None, action=None, **kw) -> ScheduleSetup:
    grid, action = grid or pigs.TimeGrid(1.0, M), action or pigs.PrimitiveAction()
    return schedule_setup(system, grid, potential, trial, action, schedule, **kw)


SYSTEM = pigs.System(
    N, translation=pigs.Translation(2, [0.5, 0.8, 0.6]), rotation=pigs.LinearRotor(1.0)
)


@cache
def open_case() -> ScheduleSetup:
    """3 particles in 2D (distinct lam) with rotors: SingleBead, RigidMove (translation) and
    Bisection (rotation) with the weights 1 : 2 : 5, matching ``KINDS``."""
    schedule = MoveSchedule(
        [
            (pigs.SingleBead("translation"), WEIGHTS[0]),
            (pigs.RigidMove("translation"), WEIGHTS[1]),
            (pigs.Bisection("rotation", levels=2), WEIGHTS[2]),
        ]
    )
    return _setup(
        SYSTEM,
        pigs.HarmonicTrap(1.0) + pigs.ExternalField(1.0),
        pigs.GaussianTrial(0.3) * pigs.FieldAlignedRotorTrial(0.5),
        schedule,
    )


def fresh(setup: ScheduleSetup, seed: int = 1) -> ScheduleSetup:
    new = reset_path(setup, seed=seed)
    assert isinstance(new, ScheduleSetup)
    return new


def engine_of(setup: ScheduleSetup) -> Any:
    return setup.cpp.engine


def raw_kwargs(setup: ScheduleSetup, **overrides: Any) -> dict[str, Any]:
    """Valid ``Engine`` keyword arguments over the open case's path and C++ components."""
    system = SYSTEM
    ctx: dict[str, Any] = setup.contexts
    kwargs: dict[str, Any] = dict(
        x=setup.path.x,
        u=setup.path.u,
        species=system.species_array(),
        lam=system.lam_array(),
        B=system.B_array(),
        translation=ctx["translation"].dof,
        rotation=ctx["rotation"].dof,
        action=ctx["translation"].action,
        energy=ctx["translation"].energy.energy,
        trial=ctx["translation"].trial.trial,
        moves=list(KINDS),
        weights=np.array(WEIGHTS),
        scales=setup.scales,
        counts=np.zeros((3, counter_width(3)), dtype=np.int64),
    )
    kwargs.update(overrides)
    return kwargs


def snapshot(setup: ScheduleSetup) -> list[np.ndarray]:
    return [a.copy() for a in (setup.path.x, setup.path.u, setup.state.cache.v_slice, setup.counts)]


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param({"x": np.zeros((M, N + 1, 2))}, id="x-particles"),
        pytest.param({"u": np.zeros((M, N, 2))}, id="u-width"),
        pytest.param({"scales": np.ones(2)}, id="scales-length"),
        pytest.param({"counts": np.zeros((3, STAGES), dtype=np.int64)}, id="counts-narrow"),
        pytest.param({"weights": np.array([1.0, -1.0, 1.0])}, id="weights-negative"),
        pytest.param({"moves": [("swap", "translation", 0), *KINDS[1:]]}, id="unknown-kind"),
        pytest.param({"rotation": None}, id="dof-missing"),
        pytest.param({"x": np.asfortranarray(np.zeros((M, N, 2)))}, id="x-layout"),
    ],
)
def test_constructor_rejects_inconsistent_arguments(bad):
    with pytest.raises((TypeError, ValueError)):
        core().Engine(**raw_kwargs(open_case(), **bad))


def test_run_steps_is_a_selection_draw_plus_attempt():
    """``run_steps`` equals the documented loop over ``attempt`` (bit for bit, same
    generator state afterwards, same counters); ``attempt(n)`` is n single attempts."""
    case = open_case()
    engine, cumulative = engine_of(case), np.cumsum(WEIGHTS)

    setup, rng = fresh(case, seed=2), make_rng(5)
    engine.run_steps(rng, 300)
    mine, state = snapshot(setup), rng.bit_generator.state

    setup, rng = fresh(case, seed=2), make_rng(5)
    for _ in range(300):
        u = rng.random() * cumulative[-1]
        engine.attempt(rng, min(int(np.searchsorted(cumulative, u, side="right")), 2), 1)
    for a, b in zip(mine, snapshot(setup), strict=True):
        np.testing.assert_array_equal(a, b)
    assert rng.bit_generator.state == state
    assert np.all(mine[3][:, ATTEMPTS] > 0) and mine[3][:, ACCEPTS].sum() > 0

    setup = fresh(case, seed=3)
    engine.attempt(make_rng(6), 2, 40)
    counts = setup.counts
    assert counts[2, ATTEMPTS] == 40 and counts[:, ATTEMPTS].sum() == 40
    assert counts[2, STAGES:].any() and not counts[:2, STAGES:].any()


def test_scales_and_counts_are_shared_with_python():
    case = open_case()
    setup = fresh(case, seed=5)
    engine = engine_of(case)

    setup.scales[0] = 1e-6  # tiny moves are (almost) always accepted
    engine.attempt(make_rng(9), 0, 200)
    assert setup.counts[0, ATTEMPTS] == 200  # the Python array is the engine's counter
    assert setup.counts[0, ACCEPTS] >= 190


@cache
def negative_weight_case(policy: str) -> ScheduleSetup:
    """One particle in a trap, extrapolated action (tau = 0.5): wide moves can go negative."""
    return _setup(
        pigs.System(1, translation=pigs.Translation(1, 0.5)),
        pigs.HarmonicTrap(1.0),
        pigs.ConstantTrial(),
        MoveSchedule([(pigs.SingleBead("translation"), 1.0)]),
        grid=pigs.TimeGrid(4.0, M),
        action=pigs.ExtrapolatedAction(negative_policy=policy),  # type: ignore[arg-type]  # valid policies
        initial=lambda system, rng: (np.zeros((1, 1)), np.zeros((1, 0))),
    )


@pytest.mark.parametrize("policy", ["reject", "raise"])
def test_a_negative_weight_of_the_current_path_raises_under_either_policy(policy):
    """V = x^2 / 2 is 10 at slices 1 and 3 and 0 elsewhere: a block with a negative weight."""
    case = negative_weight_case(policy)
    x = np.zeros((M, 1, 1))
    x[[1, 3]] = np.sqrt(20.0)
    reset_path(case, lambda system, rng: (x, np.zeros((M, 1, 0))), seed=0)
    with pytest.raises(RuntimeError, match="negative weight"):
        engine_of(case).attempt(make_rng(3), 0, 50)


def test_the_gil_is_released_during_run_steps():
    """While the main thread is inside ``run_steps`` (about 0.3 s), a Python thread keeps
    ticking (about 1 ms each); a thread starved of the GIL ticks at most a handful of times."""
    case = open_case()
    fresh(case, seed=12)
    engine, rng = engine_of(case), make_rng(17)
    t0 = time.perf_counter()
    engine.run_steps(rng, 2_000)
    n = int(min(0.3 * 2_000 / max(time.perf_counter() - t0, 1e-4), 20_000_000))

    ticks, stop = [0], threading.Event()

    def spin() -> None:
        while not stop.is_set():
            ticks[0] += 1
            time.sleep(0.001)

    thread = threading.Thread(target=spin)
    thread.start()
    try:
        time.sleep(0.01)
        before = ticks[0]
        engine.run_steps(rng, n)
        during = ticks[0] - before
    finally:
        stop.set()
        thread.join()
    assert during >= 20, f"only {during} ticks in a run of {n} steps"
