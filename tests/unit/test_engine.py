"""The C++ sweep engine (``pigs._core.Engine``) and its builder (``pigs._cpp.build_engine``):
what it adds around the moves, which are tested in test_single_bead.py, test_bisection.py,
test_rigid.py and test_moves_detailed_balance.py.

``run_steps(rng, n)`` makes ``n`` steps, each a draw ``u = rng.random() * total`` selecting the
first move with ``u < cumulative`` and one attempt of it; ``attempt(rng, move, n)`` skips the
selection; ``sample`` records copies of ``x`` or ``u``; ``recompute()`` returns the cache
drift; ``project()`` wraps positions and renormalises orientations. ``scales`` and ``counts``
are shared with Python.
"""

import gc
import importlib
import threading
import time
import weakref
from functools import cache
from typing import Any, NamedTuple

import numpy as np
import pytest

import pigs
from helpers.harness import ScheduleSetup, reset_path, schedule_setup
from pigs.moves.base import ACCEPTS, ATTEMPTS, STAGES, Move, counter_width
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


class Case(NamedTuple):
    setup: ScheduleSetup
    system: pigs.System
    trial: Any
    potential: Any
    grid: pigs.TimeGrid
    action: Any


def _case(system, potential, trial, schedule, grid=None, action=None, **kwargs) -> Case:
    grid = grid or pigs.TimeGrid(1.0, M)
    action = action or pigs.PrimitiveAction()
    setup = schedule_setup(system, grid, potential, trial, action, schedule, **kwargs)
    return Case(setup, system, trial, potential, grid, action)


@cache
def open_case() -> Case:
    """3 particles in 2D (distinct lam) with rotors: SingleBead, RigidMove (translation) and
    Bisection (rotation) with the weights 1 : 2 : 5, matching ``KINDS``."""
    system = pigs.System(
        N, translation=pigs.Translation(2, [0.5, 0.8, 0.6]), rotation=pigs.LinearRotor(1.0)
    )
    schedule = MoveSchedule(
        [
            (pigs.SingleBead("translation"), WEIGHTS[0]),
            (pigs.RigidMove("translation"), WEIGHTS[1]),
            (pigs.Bisection("rotation", levels=2), WEIGHTS[2]),
        ]
    )
    return _case(
        system,
        pigs.HarmonicTrap(1.0) + pigs.ExternalField(1.0),
        pigs.GaussianTrial(0.3) * pigs.FieldAlignedRotorTrial(0.5),
        schedule,
    )


@cache
def periodic_case() -> Case:
    system = pigs.System(
        1,
        translation=pigs.Translation(2, 0.5, pigs.PeriodicBox(4.0)),
        rotation=pigs.LinearRotor(1.0),
    )
    schedule = MoveSchedule([(pigs.SingleBead("translation"), 1.0)])
    return _case(system, pigs.ExternalField(1.0), pigs.FieldAlignedRotorTrial(0.5), schedule)


def fresh(case: Case, seed: int = 1) -> ScheduleSetup:
    setup = reset_path(case.setup, seed=seed)
    assert isinstance(setup, ScheduleSetup)
    return setup


def engine_of(case: Case) -> Any:
    return case.setup.cpp.engine


def raw_kwargs(case: Case, **overrides: Any) -> dict[str, Any]:
    """Valid ``Engine`` keyword arguments over the open case's path and C++ components."""
    setup, system = case.setup, case.system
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


def snapshot(setup: ScheduleSetup) -> dict[str, np.ndarray]:
    cache = setup.state.cache
    return {
        "x": setup.path.x.copy(),
        "u": setup.path.u.copy(),
        "v_slice": cache.v_slice.copy(),
        "e_particle": cache.e_particle.copy(),
        "counts": setup.counts.copy(),
    }


def assert_same(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> None:
    for name in a:
        np.testing.assert_array_equal(a[name], b[name], err_msg=name)


# ------------------------------------------------------------ constructor validation


def test_constructor_accepts_valid_arguments_and_keeps_them_alive():
    """The arrays are referenced, not copied, and outlive the caller's names."""
    case = open_case()
    fresh(case)
    scales, counts = case.setup.scales.copy(), np.zeros((3, counter_width(3)), dtype=np.int64)
    refs = [weakref.ref(a) for a in (scales, counts)]
    engine = core().Engine(**raw_kwargs(case, scales=scales, counts=counts))
    del scales, counts
    gc.collect()
    engine.run_steps(make_rng(0), 50)
    kept = refs[1]()
    assert refs[0]() is not None and kept is not None and kept[:, ATTEMPTS].sum() == 50


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param({"x": np.zeros((M, N + 1, 2))}, id="x-particles"),
        pytest.param({"u": np.zeros((M, N, 2))}, id="u-width"),
        pytest.param({"lam": np.ones(N + 1)}, id="lam"),
        pytest.param({"scales": np.ones(2)}, id="scales-length"),
        pytest.param({"counts": np.zeros((3, STAGES), dtype=np.int64)}, id="counts-narrow"),
        pytest.param({"weights": np.array([1.0, -1.0, 1.0])}, id="weights-negative"),
        pytest.param({"weights": np.zeros(3)}, id="weights-zero"),
        pytest.param({"moves": [("swap", "translation", 0), *KINDS[1:]]}, id="unknown-kind"),
        pytest.param({"moves": [("single_bead", "spin", 0), *KINDS[1:]]}, id="unknown-dof"),
        pytest.param({"rotation": None}, id="dof-missing"),
        pytest.param({"x": np.asfortranarray(np.zeros((M, N, 2)))}, id="x-layout"),
        pytest.param(
            {"counts": np.zeros((3, counter_width(3)), dtype=np.int32)}, id="counts-int32"
        ),
    ],
)
def test_constructor_rejects_inconsistent_arguments(bad):
    with pytest.raises((TypeError, ValueError)):
        core().Engine(**raw_kwargs(open_case(), **bad))


def test_unsupported_move_is_a_type_error_naming_the_supported_moves():
    class Other(Move):
        @property
        def n_stages(self) -> int:
            return 0

        def steps_hint(self, n_particles, grid):
            return 1.0

    case = open_case()
    schedule = MoveSchedule([(Other("translation", name="other"), 1.0)])
    setup = case.setup
    counts, _ = schedule.new_stats()
    with pytest.raises(TypeError, match="SingleBead") as info:
        importlib.import_module("pigs._cpp").build_engine(
            case.system, case.grid, case.potential, case.trial, case.action, schedule,
            setup.path.x, setup.path.u, setup.state.cache, "particle", np.ones(1), counts,
        )  # fmt: skip
    assert "Bisection" in str(info.value) and "RigidMove" in str(info.value)


# --------------------------------------------------------- selection and the moves


def test_run_steps_is_a_selection_draw_plus_attempt():
    """``run_steps`` equals the documented loop over ``attempt`` (bit for bit, same
    generator state afterwards, same counters); ``attempt(n)`` is n single attempts."""
    case = open_case()
    engine = engine_of(case)
    cumulative = np.cumsum(WEIGHTS)
    n = 300

    setup = fresh(case, seed=2)
    rng = make_rng(5)
    engine.run_steps(rng, n)
    mine, state = snapshot(setup), rng.bit_generator.state

    setup = fresh(case, seed=2)
    rng = make_rng(5)
    for _ in range(n):
        u = rng.random() * cumulative[-1]
        i = 0
        while i < 2 and not u < cumulative[i]:
            i += 1
        engine.attempt(rng, i, 1)
    assert_same(mine, snapshot(setup))
    assert rng.bit_generator.state == state
    assert np.all(mine["counts"][:, ATTEMPTS] > 0) and mine["counts"][:, ACCEPTS].sum() > 0

    setup = fresh(case, seed=3)
    rng = make_rng(6)
    engine.attempt(rng, 2, 40)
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

    setup.counts[0, :] = 0
    setup.scales[0] = 1e3  # huge ones almost never
    engine.attempt(make_rng(9), 0, 200)
    assert setup.counts[0, ATTEMPTS] == 200
    assert setup.counts[0, ACCEPTS] <= 10


def test_sample_is_n_times_steps_then_record_and_continues_the_chain():
    case = open_case()
    engine = engine_of(case)
    setup = fresh(case, seed=6)
    x = engine.sample(make_rng(10), 4, 3, 0)
    assert x.shape == (4, M, N, 2)
    u = engine.sample(make_rng(10), 5, 3, 1)
    assert u.shape == (5, M, N, 3)
    np.testing.assert_array_equal(u[-1], setup.path.u)  # the last record is the final state
    x[...] = 0.0  # a copy: the path is untouched
    assert np.any(setup.path.x != 0.0)

    for move in (-1, 1):  # the explicit loop; two calls continue one chain
        setup = fresh(case, seed=7)
        rng = make_rng(11)
        got = np.concatenate([engine.sample(rng, 3, 5, 0, move), engine.sample(rng, 3, 5, 0, move)])
        after, state = snapshot(setup), rng.bit_generator.state

        fresh(case, seed=7)
        rng = make_rng(11)
        expected = []
        for _ in range(6):
            engine.run_steps(rng, 5) if move == -1 else engine.attempt(rng, move, 5)
            expected.append(case.setup.path.x.copy())
        np.testing.assert_array_equal(got, np.array(expected))
        assert_same(after, snapshot(case.setup))
        assert rng.bit_generator.state == state


# ---------------------------------------------------------------- project, recompute


def test_project_wraps_positions_and_renormalises_orientations():
    case = periodic_case()
    setup = fresh(case, seed=9)
    rng = make_rng(13)
    setup.path.x[...] = rng.uniform(-10.0, 14.0, setup.path.x.shape)
    old_u = rng.standard_normal(setup.path.u.shape) * 2.5
    setup.path.u[...] = old_u
    old_x = setup.path.x.copy()
    engine_of(case).project()
    np.testing.assert_allclose(setup.path.x, np.mod(old_x, 4.0), atol=1e-12)
    np.testing.assert_allclose(
        setup.path.u, old_u / np.linalg.norm(old_u, axis=-1, keepdims=True), atol=1e-14
    )


def test_recompute_returns_the_drift_and_repairs_the_cache():
    case = open_case()
    setup = fresh(case, seed=10)
    engine = engine_of(case)
    engine.run_steps(make_rng(15), 500)
    cache = setup.state.cache
    good = [a.copy() for a in cache]
    assert engine.recompute() < 1e-10  # commits keep the cache consistent

    cache.v_slice[3] += 0.5
    cache.e_particle[2, 1] -= 0.25
    assert engine.recompute() == pytest.approx(0.5, rel=1e-6, abs=1e-8)
    for a, g in zip(cache, good, strict=True):
        np.testing.assert_allclose(a, g, rtol=1e-9, atol=1e-10)  # repaired


def test_kinetic_local_of_the_gaussian_and_rotor_trials():
    """``-lam laplacian(psi)/psi`` for ``psi = exp(-alpha x^2)`` is ``lam (2 alpha d - 4 alpha^2
    x^2)`` and for ``ln psi = a z`` on the sphere ``B (2 a z - a^2 (1 - z^2))``, summed over
    particles."""
    case = open_case()
    setup = fresh(case, seed=11)
    engine = engine_of(case)
    engine.run_steps(make_rng(16), 300)
    alpha, a = 0.3, 0.5
    lam, b = case.system.lam_array(), case.system.B_array()
    for s in (0, M - 1):
        x, u = np.ascontiguousarray(setup.path.x[s]), np.ascontiguousarray(setup.path.u[s])
        z = u[:, 2]
        expected = np.sum(lam * (2 * alpha * 2 - 4 * alpha**2 * np.sum(x**2, axis=1)))
        expected += np.sum(b * (2 * a * z - a**2 * (1 - z**2)))
        assert engine.kinetic_local(x, u) == pytest.approx(expected, rel=1e-12)


# -------------------------------------------------------------------- exceptions


@cache
def negative_weight_case(policy: str) -> Case:
    """One particle in a trap with the extrapolated action (tau = 0.5): a wide move can
    produce a negative weight."""
    system = pigs.System(1, translation=pigs.Translation(1, 0.5))

    def zeros(system, rng):
        return np.zeros((1, 1)), np.zeros((1, 0))

    return _case(
        system,
        pigs.HarmonicTrap(1.0),
        pigs.ConstantTrial(),
        MoveSchedule([(pigs.SingleBead("translation"), 1.0)]),
        grid=pigs.TimeGrid(4.0, M),
        action=pigs.ExtrapolatedAction(negative_policy=policy),  # type: ignore[arg-type]  # valid policies
        initial=zeros,
    )


def test_raise_policy_raises_runtime_error_on_a_negative_proposal():
    case = negative_weight_case("raise")
    setup = fresh(case, seed=0)
    setup.scales[0] = 20.0
    with pytest.raises(RuntimeError):
        engine_of(case).attempt(make_rng(3), 0, 5_000)


@pytest.mark.parametrize("policy", ["reject", "raise"])
def test_a_negative_weight_of_the_current_path_raises_under_either_policy(policy):
    """V = x^2 / 2 is 10 at slices 1 and 3 and 0 elsewhere: a block with a negative weight."""
    case = negative_weight_case(policy)
    x = np.zeros((M, 1, 1))
    x[[1, 3]] = np.sqrt(20.0)
    reset_path(case.setup, lambda system, rng: (x, np.zeros((M, 1, 0))), seed=0)
    with pytest.raises(RuntimeError, match="negative weight"):
        engine_of(case).attempt(make_rng(3), 0, 50)


# ---------------------------------------------------------------------------- GIL


def test_the_gil_is_released_during_run_steps():
    """While the main thread is inside ``run_steps`` (about 0.3 s), a Python thread keeps
    ticking (about 1 ms each); a thread starved of the GIL ticks at most a handful of times."""
    case = open_case()
    fresh(case, seed=12)
    engine = engine_of(case)
    rng = make_rng(17)
    t0 = time.perf_counter()
    engine.run_steps(rng, 2_000)
    per_step = max((time.perf_counter() - t0) / 2_000, 1e-7)
    n = int(min(0.3 / per_step, 20_000_000))

    ticks = 0
    stop = threading.Event()

    def spin() -> None:
        nonlocal ticks
        while not stop.is_set():
            ticks += 1
            time.sleep(0.001)

    thread = threading.Thread(target=spin)
    thread.start()
    try:
        while ticks == 0:
            time.sleep(0.001)
        before = ticks
        engine.run_steps(rng, n)
        during = ticks - before
    finally:
        stop.set()
        thread.join()
    assert during >= 20, f"only {during} ticks in a run of {n} steps"
