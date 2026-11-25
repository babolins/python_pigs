"""Tests for the minimal ``Simulation`` and ``MixedEnergy``.

Physics check: a 1D harmonic oscillator (lam = 1/2, k = 1, beta = 2, M = 9, primitive
action) with a Gaussian trial function. The exact discrete path distribution is Gaussian
(``GaussianPath``), so every mean below is known exactly, for any trial alpha.
"""

import functools
import time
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


BUILD_SECONDS: dict[str, float] = {}


@functools.cache
def _built(kind: str) -> SharedSimulation:
    """Build each distinct configuration once per module (every build compiles its own
    kernels, about 1.5 s) and snapshot it right after construction. The trial alpha is a
    runtime parameter, so ``"one"`` (the 1D oscillator) serves every alpha through
    ``fresh``; ``"two"`` has two particles with their own ``lam``."""
    t0 = time.perf_counter()
    if kind == "two":
        system = pigs.System(2, translation=pigs.Translation(1, TWO_LAMS))
        initial = (np.array([[0.3], [-0.2]]), np.zeros((2, 0)))
        shared = SharedSimulation(make_sim(TWO_ALPHA, system=system, initial=initial))
    else:
        shared = SharedSimulation(make_sim(0.5))
    shared.sim.sweep()  # first sweep inside the timed block (lazy compilation)
    BUILD_SECONDS[kind] = time.perf_counter() - t0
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


def test_builds_and_exposes_attributes():
    sim = fresh(0.3)
    assert sim.steps_per_sweep == 1 * M
    assert sim.system.n_particles == 1
    assert sim.grid.n_slices == M
    assert isinstance(sim.schedule, pigs.MoveSchedule)
    assert sim.path.x.shape == (M, 1, 1)
    assert sim.energy_kernels is not None
    assert sim.trial_kernels is not None
    assert sim.potential is not None and sim.trial is not None
    assert isinstance(sim.action, pigs.PrimitiveAction)
    assert isinstance(sim.rng, np.random.Generator)


def test_steps_per_sweep_scales_with_particles():
    sim = fresh("two")
    assert sim.steps_per_sweep == 2 * M


def test_sweep_advances_the_chain_and_step_adds_attempts():
    sim = fresh(0.5, seed=11)
    n = sim.steps_per_sweep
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


def test_measure_two_particles_with_different_masses():
    lams, alpha = TWO_LAMS, TWO_ALPHA
    sim = fresh("two", seed=5)
    for _ in range(30):
        sim.sweep()
    x = np.array(sim.view.x)[:, :, 0]  # (M, N)
    v = 0.5 * np.sum(x**2, axis=1)
    e_local = lambda s: np.sum(lams * (2 * alpha - 4 * alpha**2 * x[s] ** 2)) + v[s]  # noqa: E731
    e_mix = 0.5 * (e_local(0) + e_local(M - 1))
    v_c = v[sim.grid.center_slice]
    expected = np.array([v_c, e_mix - v_c, e_mix]) / 2
    np.testing.assert_allclose(sim.measure()["energy"], expected, rtol=1e-10, atol=1e-12)
    # The simulation's own cache agrees with the direct evaluation.
    assert sim.path.v_slice[sim.grid.center_slice] == pytest.approx(v_c, rel=1e-10)


# ---------------------------------------------------------------------- physics


@pytest.mark.parametrize("alpha", [0.3, 0.8])
def test_mixed_energy_matches_exact_discrete_value(alpha):
    exact = GaussianPath(BETA, M, lam=LAM, k=1.0, trial_alpha=alpha)
    expected = np.array(exact.energy())  # (V_c, T, E_mix), N = 1
    sim = fresh(alpha, seed=2024)
    samples = sample_energy(sim, n_sweeps=40_000)
    # Effect size of plausible bugs, from GaussianPath, with n = 40000 sweeps. The std of one
    # E_mix sample is 0.20 (alpha = 0.3) / 0.30 (alpha = 0.8); the integrated autocorrelation
    # time of a sweep series is assumed to be <= 10 sweeps, so sigma(E_mix mean) <= ~0.006.
    #   - trial ratio missing at the ends (path sampled with alpha = 0, same estimator):
    #     E_mix is biased by +0.129 (alpha = 0.3) and -0.505 (alpha = 0.8) -> >= 20 sigma.
    #   - E_L evaluated at the centre slice instead of the ends: bias -0.030 (alpha = 0.3,
    #     ~5 sigma, so only marginally caught there) and -0.066 (alpha = 0.8, ~11 sigma).
    #   - V_c taken from the wrong slice is caught through the V_c component.
    # Holm correction across the three components is applied inside assert_mean_close.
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


def test_potential_is_validated():
    with pytest.raises(ValueError):
        make_sim(potential=pigs.HarmonicTrap(1.0, center=[0.0, 0.0]))


def test_trial_is_validated():
    system = pigs.System(1, translation=pigs.Translation(1, LAM, boundary=pigs.PeriodicBox(10.0)))
    with pytest.raises(ValueError):
        make_sim(system=system, potential=pigs.Potential(), trial=pigs.GaussianTrial(0.5))


def test_schedule_is_validated():
    moves = pigs.MoveSchedule([(pigs.SingleBead("rotation"), 1.0)])
    with pytest.raises(ValueError):
        make_sim(moves=moves)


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
    # Hints for N = 1: Bisection M / 7 = 9/7, RigidMove 1; W = 88/81, sum(w/h) = 7/9 + 7/81 =
    # 70/81; W / sum = 88/70 = 1.257 -> 2 (summing the hints would give 3).
    assert sim.steps_per_sweep == 2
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


def test_same_seed_reproduces_the_path_exactly():
    # One shared simulation, restored three times, so each run is its own chain.
    paths = []
    for seed in (42, 42, 43):
        sim = fresh(0.5, seed=seed)
        for _ in range(50):
            sim.sweep()
        paths.append(np.array(sim.view.x))
    a, b, c = paths
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_construction_and_first_sweep_stay_within_compile_budget():
    # Every Simulation compiles its own kernel chain; ``_built`` timed the construction
    # plus first sweep of the shared one-particle build. The budget is generous.
    _built("one")
    elapsed = BUILD_SECONDS["one"]
    print(f"\nSimulation construction + first sweep: {elapsed:.2f} s")
    assert elapsed < 30.0


def test_fresh_restores_runtime_parameters_and_caches():
    # The alpha overrides above rely on this: no test sees another's alpha.
    shared = _built("one")
    built = float(shared.sim.trial.params[0])
    sim = shared.fresh(trial_params=[0.8])
    assert sim.trial.params[0] == 0.8
    sim = shared.fresh()
    assert sim.trial.params[0] == built
    assert sim.recompute_energies() < 1e-12
