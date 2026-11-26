"""The periodic recomputation and renormalisation.

Every ``check_interval`` sweeps the simulation projects the path (renormalising
orientations) and recomputes the energy cache; the drift found is reported in
``BlockResult.energy_drift`` (module docstring of ``pigs.simulation``).

Two simulations are built for the whole module and their chains evolve from test to test.
Each test starts from ``synced_sim``, which repairs any leftover corruption and then
aligns the sweep counter: it denormalises a frozen orientation and sweeps until the check
renormalises it. The simulation is then exactly at the start of a check period, so the
check falls on the K-th sweep from there. The orientations are frozen (translation moves
only), so a deliberate denormalisation stays until a check. The potential does not depend
on the orientation, so that denormalisation costs no energy drift.

Setting ``sim.check_interval`` after construction assumes the attribute is read at every sweep.
"""

import contextlib
import functools
import warnings

import numpy as np
import pytest

import pigs

K = 4  # check_interval of the main simulation
M = 9
N = 2
DELTA = 0.5  # size of a deliberate energy corruption (energies are O(0.1 - 1))
EPS = 1e-3  # size of a deliberate denormalisation


class Unit:
    """Plain-Python observable (no base class, no ``bind``)."""

    name = "one"
    shape = ()

    def measure(self, view) -> np.ndarray:
        return np.asarray(1.0)


@functools.cache
def main_sim() -> pigs.Simulation:
    """Translation + frozen rotation; two particles in a harmonic trap (nonzero energies)."""
    system = pigs.System(N, translation=pigs.Translation(1, 0.5), rotation=pigs.LinearRotor(1.0))
    x0 = np.array([[0.3], [-0.4]])
    u0 = np.array([[0.0, 0.6, 0.8], [1.0, 0.0, 0.0]])
    return pigs.Simulation(
        system,
        potential=pigs.HarmonicTrap(1.0),
        trial=pigs.GaussianTrial(0.5),
        grid=pigs.TimeGrid(2.0, M),
        action=pigs.PrimitiveAction(),
        moves=pigs.MoveSchedule([(pigs.SingleBead("translation"), 1.0)]),
        observables=[Unit()],
        rng=11,
        initial=(x0, u0),
        cache="particle",
        check_interval=K,
    )


@functools.cache
def rotor_sim() -> pigs.Simulation:
    """Free rotors: every energy is exactly zero."""
    return pigs.Simulation(
        pigs.System(N, rotation=pigs.LinearRotor(1.0)),
        potential=pigs.ExternalField(0.0),
        trial=pigs.ConstantTrial(),
        grid=pigs.TimeGrid(1.0, M),
        action=pigs.PrimitiveAction(),
        moves=pigs.MoveSchedule([(pigs.SingleBead("rotation"), 1.0)]),
        observables=[Unit()],
        rng=5,
        check_interval=3,
    )


def cache_error(sim: pigs.Simulation) -> float:
    """Largest difference between the cache and the harmonic trap evaluated directly."""
    p = sim.path
    e_particle = 0.5 * p.x[:, :, 0] ** 2
    return max(
        float(np.max(np.abs(e_particle.sum(axis=1) - p.v_slice))),
        float(np.max(np.abs(e_particle - p.e_particle))),
    )


def norm_error(sim: pigs.Simulation) -> float:
    return float(np.max(np.abs(np.linalg.norm(sim.path.u, axis=-1) - 1.0)))


def sweep_n(sim: pigs.Simulation, n: int) -> None:
    for _ in range(n):
        sim.sweep()


@pytest.fixture
def synced_sim():
    sim = main_sim()
    sim.check_interval = K
    sim.recompute_energies()
    sim.path.u[...] /= np.linalg.norm(sim.path.u, axis=-1, keepdims=True)
    sim.path.u[4, 0] *= 1 + EPS
    for _ in range(K):
        sim.sweep()
        if norm_error(sim) < 1e-12:
            break
    assert norm_error(sim) < 1e-12, "the check never renormalised in K sweeps"
    assert cache_error(sim) < 1e-9
    return sim


@contextlib.contextmanager
def interval(sim: pigs.Simulation, value: int):
    sim.check_interval = value
    try:
        yield
    finally:
        sim.check_interval = K


@contextlib.contextmanager
def no_runtime_warning():
    """Turn any RuntimeWarning (a reported drift) into an error."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


# ------------------------------------------------------------ repair after k sweeps


@pytest.mark.parametrize("array", ["v_slice", "e_particle"])
def test_corrupted_cache_is_repaired_at_the_kth_sweep(synced_sim, array):
    sim = synced_sim
    getattr(sim.path, array)[2, ...] += DELTA if array == "v_slice" else [0.0, DELTA]
    for _ in range(K - 1):
        sim.sweep()
        assert cache_error(sim) > 0.9 * DELTA
    with pytest.warns(RuntimeWarning):
        sim.sweep()
    assert cache_error(sim) < 1e-9
    assert sim.recompute_energies() < 1e-9


def test_denormalised_orientation_is_renormalised_at_the_kth_sweep(synced_sim):
    sim = synced_sim
    target = sim.path.u[6, 1] / np.linalg.norm(sim.path.u[6, 1])
    sim.path.u[6, 1] *= 1 + EPS
    for _ in range(K - 1):
        sim.sweep()
        assert norm_error(sim) > 0.9 * EPS
    sim.sweep()
    assert norm_error(sim) < 1e-12
    np.testing.assert_allclose(sim.path.u[6, 1], target, rtol=0, atol=1e-12)


@pytest.mark.parametrize("how", ["step", "equilibrate", "run"])
def test_only_whole_sweeps_count_towards_the_check(synced_sim, how):
    sim = synced_sim
    sim.path.u[2, 0] *= 1 + EPS
    if how == "step":
        sim.step(3 * K * sim.steps_per_sweep)  # attempts, but no sweep
        assert norm_error(sim) > 0.9 * EPS
        sweep_n(sim, K - 1)
    elif how == "equilibrate":
        sim.equilibrate(K - 1)
    else:
        list(sim.run(1, K - 1))
    assert norm_error(sim) > 0.9 * EPS
    sweep_n(sim, 1)
    assert norm_error(sim) < 1e-12


# ------------------------------------------------------------------ drift reporting


def test_block_with_repair_reports_the_corruption_size_then_negligible_drift(synced_sim):
    sim = synced_sim
    sim.path.v_slice[3] += DELTA
    with pytest.warns(RuntimeWarning):
        (block,) = sim.run(1, K)
    assert block.energy_drift == pytest.approx(DELTA, abs=1e-6)
    with no_runtime_warning():
        blocks = list(sim.run(3, K))
    assert all(0.0 <= b.energy_drift < 1e-9 for b in blocks)


def test_block_without_a_check_reports_exactly_zero(synced_sim):
    sim = synced_sim
    sim.path.v_slice[3] += DELTA  # present but not yet found
    with no_runtime_warning():
        (block,) = sim.run(1, K - 1)
    assert block.energy_drift == 0.0
    assert cache_error(sim) > 0.9 * DELTA


# ---------------------------------------------------------------------- edge cases


def test_check_interval_one_checks_every_sweep(synced_sim):
    sim = synced_sim
    with interval(sim, 1):
        sim.path.v_slice[3] += DELTA
        sim.path.u[2, 0] *= 1 + EPS
        with pytest.warns(RuntimeWarning):
            sim.sweep()
        assert cache_error(sim) < 1e-9
        assert norm_error(sim) < 1e-12


def test_check_interval_longer_than_the_run_never_checks(synced_sim):
    sim = synced_sim
    with interval(sim, 10**6):
        sim.path.v_slice[3] += DELTA
        sim.path.u[2, 0] *= 1 + EPS
        with no_runtime_warning():
            blocks = list(sim.run(3, 5))
        assert [b.energy_drift for b in blocks] == [0.0, 0.0, 0.0]
        assert cache_error(sim) > 0.9 * DELTA
        assert norm_error(sim) > 0.9 * EPS


def test_free_rotors_with_all_energies_zero_give_zero_drift():
    sim = rotor_sim()
    with no_runtime_warning():
        blocks = list(sim.run(2, 3))  # check_interval = 3: a check ends every block
    assert [b.energy_drift for b in blocks] == [0.0, 0.0]
    assert not np.any(sim.path.v_slice)
    assert np.all(np.isfinite(sim.path.u))
    assert np.max(np.abs(np.linalg.norm(sim.path.u, axis=-1) - 1.0)) < 1e-12
