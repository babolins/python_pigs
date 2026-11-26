"""The ``Simulation`` driver: construction checks, ``run`` blocks, observables, ``equilibrate``.

One simulation (``sim_a``) is built for the whole module: two free particles in a small 1D
periodic box with a frozen rotor (``B = [1, 0]``), a ``SingleBead`` schedule and two user
observables. The ``run``/``equilibrate`` tests share it, so they only make *relative*
statements about its counters, except through ``BLOCKS``, which tracks the blocks completed.
"""

import functools
import math
import warnings

import numpy as np
import pytest
from numba import njit

import pigs
from helpers.reference import extrapolated_log_weight_exact
from pigs.moves import default_schedule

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
def wall(x, u, p, species_p, params):
    """Infinite potential for x > 1."""
    if x[0] > 1.0:
        return np.inf
    return 0.5 * x[0] * x[0]


@njit
def zero_pair(dr, ui, uj, i, j, species_i, species_j, params):
    return 0.0


def box_system(length, *, n=1, lam: float | list[float] = LAM, rotation=None):
    return pigs.System(
        n,
        translation=pigs.Translation(1, lam, pigs.PeriodicBox(length)),
        rotation=rotation,
    )


def open_system():
    return pigs.System(1, translation=pigs.Translation(1, LAM))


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


def bridge_warnings(records):
    return [
        w for w in records if issubclass(w.category, UserWarning) and "bridge" in str(w.message)
    ]


def bridge_warnings_for(length):
    """Bridge warnings from a translation-Bisection simulation in a box of ``length``."""
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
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


def _only(move):
    return pigs.MoveSchedule([(move, 1.0)])


@pytest.mark.parametrize(
    ("overrides", "error", "match"),
    [
        # the default extrapolated action needs n_slices - 1 to be a multiple of 8
        ({"action": None, "grid": pigs.TimeGrid(BETA, 7)}, ValueError, "n_slices"),
        # 4 levels need 16 links; M = 9 has 8
        (
            {"moves": _only(pigs.Bisection("translation", 4))},
            ValueError,
            "n_slices",
        ),
        (
            {"moves": _only(pigs.SingleBead("rotation"))},
            ValueError,
            "rotation",
        ),
        ({"observables": [Recorder(), Recorder()]}, ValueError, "x_c"),
        ({"check_interval": 0}, ValueError, "check_interval"),
        ({"potential": pigs.HarmonicTrap(1.0, center=[0.0, 0.0])}, ValueError, ""),
        ({"trial": pigs.GaussianTrial(0.5)}, ValueError, ""),  # no periodic Gaussian trial
        ({"check_interval": 2.5}, TypeError, "check_interval"),
        (
            {"potential": pigs.Potential(pair=zero_pair, params=np.zeros(1), cutoff=6.0)},
            ValueError,
            "cutoff",  # beyond half the box
        ),
    ],
    ids=[
        "action-grid",
        "bisection-grid",
        "dof",
        "duplicate-observable",
        "check-interval",
        "potential-validated",
        "trial-validated",
        "check-interval-type",
        "cutoff",
    ],
)
def test_construction_rejects_invalid_configurations(overrides, error, match):
    with pytest.raises(error, match=match or None):
        construct(box_system(10.0, n=2), **overrides)


def test_nonfinite_initial_energy_names_the_slice():
    potential = pigs.Potential(one_body=wall, params=np.zeros(1))
    initial = (np.full((1, 1), 2.0), np.zeros((1, 0)))
    with pytest.raises(ValueError, match=r"slice\s*0"):
        construct(open_system(), potential=potential, initial=initial)


def test_negative_initial_extrapolated_weight_names_the_block():
    # beta = 4 (tau = 0.5), V = x^2 / 2, x = 3 at slices 1 and 3, 0 elsewhere: block 0 has
    # w = 64/45 exp(-tau * 9) - 4/9 + 1/45 < 0.
    x = np.zeros((M, 1, 1))
    x[1] = x[3] = 3.0
    assert extrapolated_log_weight_exact(0.5 * x[:5, 0, 0] ** 2, 0.5) is None
    with pytest.raises(ValueError, match=r"[Bb]lock\s*0"):
        construct(
            open_system(),
            potential=pigs.HarmonicTrap(1.0),
            grid=pigs.TimeGrid(4.0, M),
            action=pigs.ExtrapolatedAction(),
            initial=(x, np.zeros((1, 0))),
        )


def test_moves_none_uses_the_default_schedule():
    sim = construct(open_system(), moves=None)
    expected = default_schedule(sim.system, pigs.TimeGrid(BETA, M))  # M = 9: L = 3, rigid 7/81
    assert sim.schedule.names == expected.names
    assert sim.schedule.names == ("Bisection(translation)", "RigidMove(translation)")
    assert sim.schedule.weights.tolist() == pytest.approx(expected.weights.tolist())
    assert sim.steps_per_sweep == 2  # W / sum(w / h) = 88/70 -> 2
    sim.sweep()
    assert sum(sim.move_stats[name]["attempts"] for name in expected.names) == 2


def test_zero_kinetic_constant_needs_a_constant_worldline_translation():
    system = box_system(10.0, n=2, lam=[0.5, 0.0])
    x = np.zeros((M, 2, 1))
    x[:, 1, 0] = np.linspace(1.0, 2.0, M)  # particle 1 (lam = 0) moves in imaginary time
    with pytest.raises(ValueError, match=r"translation") as excinfo:
        construct(system, initial=(x, np.zeros((2, 0))))
    assert "1" in str(excinfo.value)
    # only particle 1 is checked: the same path with the roles swapped builds
    x[:, 0, 0], x[:, 1, 0] = x[:, 1, 0].copy(), 0.0
    construct(system, initial=(x, np.zeros((2, 0))))


def test_zero_rotational_constant_needs_a_constant_worldline_orientation():
    system = box_system(10.0, n=2, rotation=pigs.LinearRotor([0.0, 1.0]))
    u = np.zeros((M, 2, 3))
    u[:, :, 2] = 1.0
    u[:, 0, 2], u[:, 0, 0] = np.cos(np.linspace(0.0, 1.0, M)), np.sin(np.linspace(0.0, 1.0, M))
    with pytest.raises(ValueError, match="rotation") as excinfo:
        construct(system, initial=(np.zeros((2, 1)), u))
    assert "0" in str(excinfo.value)


# ------------------------------------------------------------------ bridge warning


def test_bridge_warning_only_for_a_small_box_with_a_translation_bisection():
    # sqrt(2 d lam 2^L tau) = 1.41 > L_min / 4 = 0.25 in the box of 1, not in the box of 10
    assert len(bridge_warnings_for(1.0)) == 1
    assert bridge_warnings_for(10.0) == []
    assert build_a()[1] == []  # the small box of sim_a, but only SingleBead moves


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
    assert samples.std(axis=0).min() > 0.0  # the samples vary, so a wrong sweep would show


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


# ------------------------------------------------------------------- observables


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
