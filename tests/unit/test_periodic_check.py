"""Tests for the periodic recomputation and renormalisation (IMPLEMENTATION_PLAN step 8.4).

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

Setting ``sim.check_interval`` after construction (edge cases) assumes the attribute is
read at every sweep.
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
    """Largest difference between the cache and a fresh evaluation, without repairing."""
    p = sim.path
    species, params = sim.system.species_array(), sim.potential.params
    err = 0.0
    for s in range(M):
        e_out, work = np.empty(N), np.empty(1)
        v = sim.energy_kernels.slice_energy(p.x[s], p.u[s], species, params, e_out, work)
        err = max(err, abs(v - p.v_slice[s]), float(np.max(np.abs(e_out - p.e_particle[s]))))
    return err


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


def test_corrupted_v_slice_is_repaired_at_the_kth_sweep(synced_sim):
    sim = synced_sim
    sim.path.v_slice[3] += DELTA
    for _ in range(K - 1):
        sim.sweep()
        assert cache_error(sim) > 0.9 * DELTA
    with pytest.warns(RuntimeWarning):
        sim.sweep()
    assert cache_error(sim) < 1e-9
    assert sim.recompute_energies() < 1e-9


def test_corrupted_e_particle_is_repaired_at_the_kth_sweep(synced_sim):
    sim = synced_sim
    sim.path.e_particle[2, 1] += DELTA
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


def test_step_does_not_count_as_a_sweep(synced_sim):
    sim = synced_sim
    sim.path.u[2, 0] *= 1 + EPS
    sim.step(3 * K * sim.steps_per_sweep)
    assert norm_error(sim) > 0.9 * EPS
    sweep_n(sim, K - 1)
    assert norm_error(sim) > 0.9 * EPS
    sim.sweep()
    assert norm_error(sim) < 1e-12


def test_equilibrate_sweeps_count(synced_sim):
    sim = synced_sim
    sim.path.u[2, 0] *= 1 + EPS
    sim.equilibrate(K - 1)
    assert norm_error(sim) > 0.9 * EPS
    sim.equilibrate(1)
    assert norm_error(sim) < 1e-12


def test_run_sweeps_count(synced_sim):
    sim = synced_sim
    sim.path.u[2, 0] *= 1 + EPS
    list(sim.run(1, K - 1))
    assert norm_error(sim) > 0.9 * EPS
    list(sim.run(1, 1))
    assert norm_error(sim) < 1e-12


# ------------------------------------------------------------------ drift reporting


def test_block_with_repair_reports_the_corruption_size(synced_sim):
    sim = synced_sim
    sim.path.v_slice[3] += DELTA
    with pytest.warns(RuntimeWarning):
        (block,) = sim.run(1, K)
    assert block.energy_drift == pytest.approx(DELTA, abs=1e-6)


def test_later_blocks_report_negligible_drift_and_no_warning(synced_sim):
    sim = synced_sim
    sim.path.v_slice[3] += DELTA
    with pytest.warns(RuntimeWarning):
        list(sim.run(1, K))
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
        sim.path.e_particle[1, 0] += DELTA
        with pytest.warns(RuntimeWarning):
            sim.sweep()
        assert cache_error(sim) < 1e-9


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
