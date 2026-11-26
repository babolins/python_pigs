"""The minimal ``Simulation`` and ``MixedEnergy``: a 1D harmonic oscillator (lam = 1/2, k = 1,
beta = 2, M = 9, primitive action) with a Gaussian trial function. The exact discrete path
distribution is Gaussian (``GaussianPath``), so every mean below is known for any alpha."""

import functools
from typing import Any

import numpy as np
import pytest
from numba import njit

import pigs
from helpers.harness import SharedSimulation
from helpers.reference import GaussianPath, extrapolated_log_weight_exact
from helpers.stats import DEFAULT_ALPHA, assert_mean_close
from pigs.moves import default_schedule

BETA = 2.0
M = 9
LAM = 0.5
MOVE_NAME = "SingleBead(translation)"


@njit
def wall(x, u, p, species_p, params):
    """Infinite potential for x > 1."""
    if x[0] > 1.0:
        return np.inf
    return 0.5 * x[0] * x[0]


def make_sim(
    alpha=0.5,
    *,
    n=1,
    lam=LAM,
    beta=BETA,
    n_slices=M,
    seed=1234,
    potential=None,
    trial=None,
    action=None,
    initial: Any = "origin",
    moves: Any = "default",
    observables=None,
    system=None,
):
    if system is None:
        system = pigs.System(n, translation=pigs.Translation(1, lam))
    if potential is None:
        potential = pigs.HarmonicTrap(1.0)
    if trial is None:
        trial = pigs.GaussianTrial(alpha)
    if action is None:
        action = pigs.PrimitiveAction()
    if initial == "origin":
        initial = (np.zeros((system.n_particles, 1)), np.zeros((system.n_particles, 0)))
    if moves == "default":
        moves = pigs.MoveSchedule([(pigs.SingleBead("translation"), 1.0)])
    if observables is None:
        observables = [pigs.MixedEnergy()]
    return pigs.Simulation(
        system,
        potential=potential,
        trial=trial,
        grid=pigs.TimeGrid(beta, n_slices),
        action=action,
        moves=moves,
        observables=observables,
        rng=seed,
        initial=initial,
    )


TWO_LAMS = np.array([0.5, 0.25])
TWO_ALPHA = 0.4


@functools.cache
def _built(kind: str) -> SharedSimulation:
    """Build each distinct configuration once per module and snapshot it right after
    construction. The trial alpha is a
    runtime parameter, so ``"one"`` (the 1D oscillator) serves every alpha through
    ``fresh``; ``"two"`` has two particles with their own ``lam``."""
    if kind == "two":
        system = pigs.System(2, translation=pigs.Translation(1, TWO_LAMS))
        initial = (np.array([[0.3], [-0.2]]), np.zeros((2, 0)))
        shared = SharedSimulation(make_sim(TWO_ALPHA, system=system, initial=initial))
    else:
        shared = SharedSimulation(make_sim(0.5))
    return shared


def fresh(alpha: float | str = 0.5, seed: int | None = None):
    """The shared simulation of this configuration, restored (see ``SharedSimulation``);
    a float ``alpha`` sets the trial alpha of the one-particle oscillator in place."""
    if isinstance(alpha, str):
        return _built(alpha).fresh(seed)
    return _built("one").fresh(seed, trial_params=[alpha])


def sample_energy(sim, n_sweeps, burn_in=500):
    for _ in range(burn_in):
        sim.sweep()
    out = np.empty((n_sweeps, 3))
    for i in range(n_sweeps):
        sim.sweep()
        out[i] = sim.measure()["energy"]
    return out


# ----------------------------------------------------------------------- basics


def test_sweep_advances_the_chain_and_step_adds_attempts():
    assert fresh("two").steps_per_sweep == 2 * M
    sim = fresh(0.5, seed=11)
    n = sim.steps_per_sweep
    assert n == M
    assert sim.move_stats[MOVE_NAME]["attempts"] == 0
    x_before = sim.view.x.copy()
    sim.sweep()
    assert sim.move_stats[MOVE_NAME]["attempts"] == n
    assert not np.array_equal(sim.view.x, x_before)
    sim.step(5)
    assert sim.move_stats[MOVE_NAME]["attempts"] == n + 5
    sim.sweep()
    assert sim.move_stats[MOVE_NAME]["attempts"] == 2 * n + 5


def test_measure_returns_per_particle_energy_triple():
    sim = fresh(0.3, seed=7)
    for _ in range(20):
        sim.sweep()
    out = sim.measure()
    assert set(out) == {"energy"}
    v_c, t, e_mix = out["energy"]
    assert out["energy"].shape == (3,)
    assert t == pytest.approx(e_mix - v_c, abs=1e-12)
    assert v_c == pytest.approx(sim.path.v_slice[sim.grid.center_slice] / sim.system.n_particles)


# ---------------------------------------------------------------------- physics


def test_mixed_energy_matches_exact_discrete_value():
    alpha = 0.8
    exact = GaussianPath(BETA, M, lam=LAM, k=1.0, trial_alpha=alpha)
    expected = np.array(exact.energy())  # (V_c, T, E_mix), N = 1
    sim = fresh(alpha, seed=2024)
    samples = sample_energy(sim, n_sweeps=40_000)
    # a missing trial ratio at the ends biases E_mix by +0.129 / -0.505 (>= 20 sigma)
    assert_mean_close(samples, expected, alpha=DEFAULT_ALPHA)


def test_zero_variance_with_exact_ground_state():
    sim = fresh(0.5, seed=99)
    samples = sample_energy(sim, n_sweeps=2000, burn_in=100)
    np.testing.assert_allclose(samples[:, 2], 0.5, rtol=0, atol=1e-10)
    np.testing.assert_allclose(samples[:, 1], 0.5 - samples[:, 0], rtol=0, atol=1e-10)
    assert samples[:, 0].std() > 1e-2  # V_c itself fluctuates


# ------------------------------------------------------------------- validation


def test_duplicate_observable_name_raises():
    with pytest.raises(ValueError, match="energy"):
        make_sim(observables=[pigs.MixedEnergy(), pigs.MixedEnergy()])


def test_potential_and_trial_are_validated():
    with pytest.raises(ValueError):
        make_sim(potential=pigs.HarmonicTrap(1.0, center=[0.0, 0.0]))
    system = pigs.System(1, translation=pigs.Translation(1, LAM, boundary=pigs.PeriodicBox(10.0)))
    with pytest.raises(ValueError):
        make_sim(system=system, potential=pigs.Potential(), trial=pigs.GaussianTrial(0.5))


def test_nonfinite_initial_energy_names_the_slice():
    potential = pigs.Potential(one_body=wall, params=np.zeros(1))
    initial = (np.full((1, 1), 2.0), np.zeros((1, 0)))
    with pytest.raises(ValueError, match=r"slice\s*0"):
        make_sim(potential=potential, initial=initial)


def test_negative_initial_extrapolated_weight_names_the_block():
    # M = 9, beta = 4 (tau = 0.5), V = x^2 / 2, x = 3 at slices 1 and 3, 0 elsewhere. Block 0
    # (slices 0..4) has V = (0, 4.5, 0, 4.5, 0), so
    #   w = 64/45 exp(-tau * 9) - 4/9 + 1/45 = 0.016 - 0.4 < 0.
    x = np.zeros((M, 1, 1))
    x[1] = x[3] = 3.0
    v = 0.5 * x[:, 0, 0] ** 2
    assert extrapolated_log_weight_exact(v[:5], 0.5) is None  # the reference agrees
    with pytest.raises(ValueError, match=r"[Bb]lock\s*0"):
        make_sim(
            beta=4.0,
            action=pigs.ExtrapolatedAction(),
            initial=(x, np.zeros((1, 0))),
        )


def test_moves_none_uses_the_default_schedule():
    sim = make_sim(moves=None, seed=21)
    grid = pigs.TimeGrid(BETA, M)
    expected = default_schedule(sim.system, grid)  # M = 9: L = 3, rigid weight 7/81
    assert (
        sim.schedule.names == expected.names == ("Bisection(translation)", "RigidMove(translation)")
    )
    assert sim.schedule.weights.tolist() == pytest.approx(expected.weights.tolist())
    assert sim.schedule.steps_per_sweep is None
    assert sim.steps_per_sweep == 2  # W / sum(w / h) = 88/70 -> 2 (summing the hints: 3)
    sim.sweep()
    stats = sim.move_stats
    assert sum(stats[name]["attempts"] for name in expected.names) == 2


# ---------------------------------------------------------------- other behaviour


def test_recompute_energies_reports_negligible_drift():
    sim = fresh(0.3, seed=7)
    for _ in range(2000):
        sim.sweep()
    assert sim.recompute_energies() < 1e-9


def test_view_is_read_only():
    sim = fresh(0.3)
    view = sim.view
    assert isinstance(view, pigs.PathView)
    for arr in (view.x, view.u, view.v_slice):
        with pytest.raises(ValueError):
            arr[...] = 0.0
