"""Tests for the full ``Simulation`` driver (IMPLEMENTATION_PLAN step 8.3).

One simulation is built for the whole module (compile budget, §0.6):

* ``sim_a``: two free particles in a small 1D periodic box with a frozen rotor (``B =
  [1, 0]``, so the second particle exercises the zero-kinetic-constant rule), a
  ``SingleBead`` schedule and two user observables. All the ``run``/``equilibrate`` tests
  share it, so they only make *relative* statements about its counters, except through the
  ``BLOCKS`` counter, which tracks the blocks completed so that block indices are exact
  whatever the test order.
Failures during construction are tested without building: ``no_compile`` makes any kernel
compilation raise ``AssertionError``, so a check that comes too late fails the test. The
bridge-width warning is emitted before compilation too, so it is tested the same way
(construction then stops at the first compilation).
"""

import functools
import math
import warnings
from typing import Literal

import numpy as np
import pytest
from numba import njit

import pigs

M = 9
BETA = 2.0
LAM = 0.5
MOVE = "SingleBead(translation)"
SB_SCALE = 0.7
SWEEPS = 4


# --------------------------------------------------------------------------- helpers


class Recorder:
    """Plain-Python observable (no base class, no ``bind``): the centre-slice positions."""

    name = "x_c"
    shape = (2,)

    def __init__(self):
        self.samples = []

    def measure(self, view):
        sample = np.array(view.x[(view.x.shape[0] - 1) // 2, :, 0])
        self.samples.append(sample)
        return sample


class Probe:
    """Observable with ``bind`` that logs its calls and can be told to misbehave."""

    name = "probe"
    shape = ()

    def __init__(self):
        self.events = []
        self.values = []
        self.mode = "ok"

    def bind(self, simulation, system, grid):
        self.events.append("bind")
        self.bound_with = (simulation, system, grid)

    def measure(self, view):
        self.events.append("measure")
        if self.mode == "raise":
            raise RuntimeError("boom")
        if self.mode == "wrong_shape":
            return np.zeros(3)
        value = float(len(self.values) + 1)
        self.values.append(value)
        return np.float64(value)


@njit
def zero_pair(dr, ui, uj, i, j, species_i, species_j, params):
    return 0.0


def box_system(length, *, n=1, lam: float | list[float] = LAM, rotation=None):
    return pigs.System(
        n,
        translation=pigs.Translation(1, lam, pigs.PeriodicBox(length)),
        rotation=rotation,
    )


def construct(system=None, **overrides):
    """A ``Simulation`` of free particles; overrides are keyword arguments."""
    system = box_system(10.0) if system is None else system
    kwargs: dict = {
        "potential": pigs.Potential(),
        "trial": pigs.ConstantTrial(),
        "grid": pigs.TimeGrid(BETA, M),
        "action": pigs.PrimitiveAction(),
        "moves": pigs.MoveSchedule([(pigs.SingleBead("translation"), 1.0)]),
        "rng": 1,
    }
    kwargs.update(overrides)
    return pigs.Simulation(system, **kwargs)


@pytest.fixture
def no_compile(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("kernels were compiled before the failing check")

    monkeypatch.setattr("pigs._assembly.make_energy_kernels", fail)
    monkeypatch.setattr("pigs._assembly.make_trial_kernels", fail)


def bridge_warnings(records):
    return [
        w for w in records if issubclass(w.category, UserWarning) and "bridge" in str(w.message)
    ]


def bridge_warnings_before_compiling(length):
    """Bridge warnings from constructing a translation-Bisection simulation in a box of
    ``length`` (under ``no_compile``, construction stops at the first compilation)."""
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        with pytest.raises(AssertionError, match="compiled"):
            construct(system=box_system(length), moves=BISECTION)
    return bridge_warnings(records)


BISECTION = pigs.MoveSchedule([(pigs.Bisection("translation", 3, scale=2.0), 1.0)])


@functools.cache
def build_a():
    rotor = pigs.LinearRotor([1.0, 0.0])
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        sim = construct(
            box_system(1.0, n=2, rotation=rotor),
            moves=pigs.MoveSchedule([(pigs.SingleBead("translation", SB_SCALE), 1.0)]),
            observables=list(a_observables()),
        )
    return sim, bridge_warnings(records)


def sim_a():
    return build_a()[0]


@functools.cache
def a_observables() -> tuple[Recorder, Probe]:
    return Recorder(), Probe()


def observables(sim):
    return a_observables()


#: Blocks completed by ``sim_a`` so far (every completed block goes through run_blocks).
BLOCKS = [0]


def run_blocks(sim, n_blocks, sweeps_per_block):
    results = list(sim.run(n_blocks, sweeps_per_block))
    BLOCKS[0] += len(results)
    return results


def attempts(sim):
    return sim.move_stats[MOVE]["attempts"]


# -------------------------------------------------------------------- construction


def test_grid_is_checked_against_the_action(no_compile):
    # The default extrapolated action needs n_slices - 1 to be a multiple of 8.
    with pytest.raises(ValueError, match="n_slices"):
        construct(action=None, grid=pigs.TimeGrid(BETA, 7))


def test_grid_is_checked_against_the_bisection_levels(no_compile):
    # 4 levels need 16 links; M = 9 has 8.
    moves = pigs.MoveSchedule([(pigs.Bisection("translation", 4), 1.0)])
    with pytest.raises(ValueError, match="n_slices"):
        construct(moves=moves)


def test_dofs_are_checked_against_the_schedule(no_compile):
    moves = pigs.MoveSchedule([(pigs.SingleBead("rotation"), 1.0)])
    with pytest.raises(ValueError, match="rotation"):
        construct(moves=moves)


def test_duplicate_observable_names_are_rejected(no_compile):
    with pytest.raises(ValueError, match="x_c"):
        construct(observables=[Recorder(), Recorder()])


def test_check_interval_must_be_a_positive_integer(no_compile):
    with pytest.raises(ValueError, match="check_interval"):
        construct(check_interval=0)
    with pytest.raises(ValueError, match="check_interval"):
        construct(check_interval=-3)
    with pytest.raises(TypeError, match="check_interval"):
        construct(check_interval=2.5)


def test_minimum_image_cutoff_beyond_half_the_box_is_rejected(no_compile):
    potential = pigs.Potential(pair=zero_pair, params=np.zeros(1), cutoff=6.0)
    with pytest.raises(ValueError, match="cutoff"):
        construct(box_system(10.0, n=2), potential=potential)


def test_cutoff_rules_per_pair_term():
    periodic = box_system(10.0, n=2)

    def term(cutoff: float = math.inf, images: Literal["minimum", "included"] = "minimum"):
        return pigs.Potential(pair=zero_pair, params=np.zeros(1), cutoff=cutoff, images=images)

    term(4.0).validate(periodic)
    term(5.0).validate(periodic)  # exactly L_min / 2
    term(images="included").validate(periodic)  # no check, however long-ranged
    (term(4.0) + term(images="included")).validate(periodic)
    term().validate(pigs.System(2, translation=pigs.Translation(1, LAM)))  # open: never checked
    with pytest.raises(ValueError, match="cutoff"):
        term().validate(periodic)  # unbounded in a periodic box
    with pytest.raises(ValueError, match="cutoff"):
        (term(4.0) + term(6.0)).validate(periodic)  # one bad term is enough


def test_zero_kinetic_constant_needs_a_constant_worldline_translation(no_compile):
    system = box_system(10.0, n=2, lam=[0.5, 0.0])
    x = np.zeros((M, 2, 1))
    x[:, 1, 0] = np.linspace(1.0, 2.0, M)  # particle 1 (lam = 0) moves in imaginary time
    with pytest.raises(ValueError, match=r"translation") as excinfo:
        construct(system, initial=(x, np.zeros((2, 0))))
    assert "1" in str(excinfo.value)
    # A worldline of the lam > 0 particle may vary freely; only particle 1 is checked, so
    # the same path with the roles swapped passes the check (it stops at the first compile).
    x[:, 0, 0], x[:, 1, 0] = x[:, 1, 0].copy(), 0.0
    with pytest.raises(AssertionError, match="compiled"):
        construct(system, initial=(x, np.zeros((2, 0))))


def test_zero_rotational_constant_needs_a_constant_worldline_orientation(no_compile):
    system = box_system(10.0, n=2, rotation=pigs.LinearRotor([0.0, 1.0]))
    u = np.zeros((M, 2, 3))
    u[:, :, 2] = 1.0
    u[:, 0, 2], u[:, 0, 0] = np.cos(np.linspace(0.0, 1.0, M)), np.sin(np.linspace(0.0, 1.0, M))
    with pytest.raises(ValueError, match="rotation") as excinfo:
        construct(system, initial=(np.zeros((2, 1)), u))
    assert "0" in str(excinfo.value)


def test_zero_kinetic_constant_with_constant_worldline_builds():
    sim = sim_a()  # B = [1, 0], default initial condition: orientations constant in time
    assert np.all(sim.path.u[:, 1] == sim.path.u[0, 1])


# ------------------------------------------------------------------ bridge warning


def test_bridge_warning_fires_for_a_small_periodic_box(no_compile):
    # sqrt(2 d lam 2^L tau) = sqrt(2 * 0.5 * 8 * 0.25) = 1.41 > L_min / 4 = 0.25.
    assert len(bridge_warnings_before_compiling(1.0)) == 1


def test_bridge_warning_does_not_fire_in_a_large_box(no_compile):
    # Same bridge width 1.41 against L_min / 4 = 2.5.
    assert bridge_warnings_before_compiling(10.0) == []


def test_bridge_warning_never_fires_without_a_translation_bisection():
    # sim_a has the same small box, 1.0 (width 0.25 limit), but only SingleBead moves.
    _, warned = build_a()
    assert warned == []


# ----------------------------------------------------------------------------- run


def test_run_yields_blocks_with_every_observable_and_counts_blocks():
    sim = sim_a()
    first = BLOCKS[0]  # 0 when this is the first use of sim_a
    results = run_blocks(sim, 3, SWEEPS)
    assert len(results) == 3
    assert all(isinstance(r, pigs.BlockResult) for r in results)
    assert [r.index for r in results] == [first, first + 1, first + 2]
    assert [r.n_sweeps for r in results] == [SWEEPS] * 3
    for r in results:
        assert set(r.means) == {"x_c", "probe"}
        assert r.means["x_c"].shape == (2,)
        assert np.shape(r.means["probe"]) == ()
        assert math.isfinite(r.energy_drift) and r.energy_drift >= 0.0
        assert r.wall_time > 0.0
    # The index continues across run calls.
    again = run_blocks(sim, 2, 1)
    assert [r.index for r in again] == [first + 3, first + 4]


def test_means_are_the_means_of_the_per_sweep_samples():
    sim = sim_a()
    recorder, probe = observables(sim)
    start = len(recorder.samples)
    results = run_blocks(sim, 3, SWEEPS)
    samples = np.array(recorder.samples[start:])
    values = np.array(probe.values[-3 * SWEEPS :])
    assert samples.shape == (3 * SWEEPS, 2)
    for b, r in enumerate(results):
        block = slice(b * SWEEPS, (b + 1) * SWEEPS)
        np.testing.assert_allclose(r.means["x_c"], samples[block].mean(axis=0), rtol=1e-12)
        np.testing.assert_allclose(r.means["probe"], values[block].mean(), rtol=1e-12)
    # The samples vary, so a mean of the wrong sweeps would show.
    assert samples.std(axis=0).min() > 0.0


def test_one_sweep_per_block_returns_the_single_sample():
    sim = sim_a()
    recorder, _ = observables(sim)
    results = run_blocks(sim, 2, 1)
    assert [r.n_sweeps for r in results] == [1, 1]
    np.testing.assert_array_equal(results[1].means["x_c"], recorder.samples[-1])
    np.testing.assert_array_equal(results[0].means["x_c"], recorder.samples[-2])


def test_move_stats_are_cumulative_snapshots():
    sim = sim_a()
    base = attempts(sim)
    per_block = 2 * sim.steps_per_sweep
    results = run_blocks(sim, 3, 2)
    assert [r.move_stats[MOVE]["attempts"] for r in results] == [
        base + per_block,
        base + 2 * per_block,
        base + 3 * per_block,
    ]
    snapshot = [dict(r.move_stats[MOVE]) for r in results]
    run_blocks(sim, 1, 2)  # later blocks change neither the counters of earlier results
    assert [dict(r.move_stats[MOVE]) for r in results] == snapshot
    assert attempts(sim) == base + 4 * per_block


def test_run_with_no_blocks_yields_nothing_and_does_nothing():
    sim = sim_a()
    recorder, _ = observables(sim)
    n_samples, n_attempts = len(recorder.samples), attempts(sim)
    assert run_blocks(sim, 0, 3) == []
    assert len(recorder.samples) == n_samples
    assert attempts(sim) == n_attempts


def test_run_checks_its_arguments_when_called():
    sim = sim_a()
    with pytest.raises(ValueError, match="n_blocks"):
        sim.run(-1, 1)
    with pytest.raises(ValueError, match="sweeps_per_block"):
        sim.run(1, 0)
    with pytest.raises(TypeError, match="n_blocks"):
        sim.run(1.5, 1)  # type: ignore[arg-type]  # the check under test
    with pytest.raises(TypeError, match="sweeps_per_block"):
        sim.run(1, 2.0)  # type: ignore[arg-type]  # the check under test


def test_run_does_not_reset_the_move_counters():
    sim = sim_a()
    run_blocks(sim, 1, 1)
    before = attempts(sim)
    assert before > 0
    run_blocks(sim, 1, 1)
    assert attempts(sim) == before + sim.steps_per_sweep


# ------------------------------------------------------------------- observables


def test_plain_python_observable_is_accepted_and_bind_is_called_once_at_construction():
    sim = sim_a()
    recorder, probe = observables(sim)  # recorder has no bind and no base class
    assert not hasattr(recorder, "bind")
    sim.measure()
    assert probe.events[0] == "bind"
    assert probe.events.count("bind") == 1
    assert "measure" in probe.events
    bound_sim, bound_system, bound_grid = probe.bound_with
    assert bound_sim is sim and bound_system is sim.system and bound_grid is sim.grid


def test_an_observable_that_raises_propagates_and_the_simulation_stays_usable():
    sim = sim_a()
    recorder, probe = observables(sim)
    probe.mode = "raise"
    try:
        with pytest.raises(RuntimeError, match="boom"):
            run_blocks(sim, 1, 2)
    finally:
        probe.mode = "ok"
    start = len(recorder.samples)
    results = run_blocks(sim, 2, 2)  # the partial block of the failed run leaks nothing
    samples = np.array(recorder.samples[start:])
    np.testing.assert_allclose(results[0].means["x_c"], samples[:2].mean(axis=0), rtol=1e-12)
    np.testing.assert_allclose(results[1].means["x_c"], samples[2:].mean(axis=0), rtol=1e-12)


def test_an_observable_with_the_wrong_shape_raises_valueerror():
    sim = sim_a()
    _, probe = observables(sim)
    probe.mode = "wrong_shape"
    try:
        with pytest.raises(ValueError, match="probe"):
            run_blocks(sim, 1, 1)
    finally:
        probe.mode = "ok"
    assert len(run_blocks(sim, 1, 1)) == 1


# ------------------------------------------------------------------- equilibrate


def test_equilibrate_advances_the_chain_measures_nothing_and_zeroes_the_counters():
    sim = sim_a()
    recorder, probe = observables(sim)
    sim.sweep()
    assert attempts(sim) > 0
    x_before = np.array(sim.path.x)
    u_before = np.array(sim.path.u)
    n_samples, n_events = len(recorder.samples), len(probe.events)
    sim.equilibrate(3)
    assert len(recorder.samples) == n_samples and len(probe.events) == n_events
    assert not np.array_equal(sim.path.x, x_before)
    assert np.array_equal(sim.path.u, u_before)  # no rotation moves in the schedule
    stats = sim.move_stats[MOVE]
    assert stats["attempts"] == stats["accepts"] == 0
    assert not any(stats["stage_attempts"]) and not any(stats["stage_accepts"])


def test_equilibrate_zero_sweeps_only_zeroes_the_counters():
    sim = sim_a()
    recorder, _ = observables(sim)
    sim.sweep()
    assert attempts(sim) > 0
    x_before = np.array(sim.path.x)
    n_samples = len(recorder.samples)
    sim.equilibrate(0)
    assert np.array_equal(sim.path.x, x_before)
    assert len(recorder.samples) == n_samples
    assert attempts(sim) == 0


def test_equilibrate_rejects_bad_arguments_without_touching_the_chain():
    sim = sim_a()
    sim.sweep()
    x_before, n_attempts = np.array(sim.path.x), attempts(sim)
    with pytest.raises(ValueError, match="n_sweeps"):
        sim.equilibrate(-1)
    for target in (0.0, 1.0, -0.2, 1.5):
        with pytest.raises(ValueError, match="target_acceptance"):
            sim.equilibrate(2, target_acceptance=target)
    with pytest.raises(TypeError, match="n_sweeps"):
        sim.equilibrate(2.5)  # type: ignore[arg-type]  # the check under test
    assert np.array_equal(sim.path.x, x_before)
    assert attempts(sim) == n_attempts


# ------------------------------------------------------------------------- scales


def test_scales_start_at_each_moves_scale_and_are_a_copy():
    sim = sim_a()
    assert sim.scales == {MOVE: SB_SCALE}
    sim.scales[MOVE] = 123.0
    sim.scales.clear()
    assert sim.scales == {MOVE: SB_SCALE}
    assert sim.schedule.moves[0].scale == SB_SCALE
