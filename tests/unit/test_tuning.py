"""Step-size tuning, ``Simulation.equilibrate(tune=True)``.

Three simulations are built for the whole module (each is shared through ``functools.cache``):

* ``oscillator()``: 1D harmonic oscillator (lam = 1/2, k = 1, beta = 2, M = 9, primitive
  action, ``GaussianTrial(0.5)``), ``SingleBead`` and ``RigidMove`` started far from their
  good scales. Its path distribution is known exactly (``GaussianPath``).
* ``free_particle()``: a free particle with a lone ``RigidMove``, which is accepted with
  probability 1 whatever its scale, so the tuning rule can be checked to rounding error.
* ``stiff_bisection()``: an oscillator with a ``Bisection`` at scale 2, where it is
  almost never accepted.

Each builder snapshots the state right after construction; every call restores it, so each
test starts from the same chain and scales whatever the test order.
"""

import functools
import re
import warnings

import numpy as np
import pytest

import pigs
from helpers.harness import SharedSimulation
from helpers.reference import GaussianPath
from helpers.stats import DEFAULT_ALPHA, assert_mean_close
from pigs.simulation import BISECTION_LOW_ACCEPTANCE

BETA = 2.0
M = 9
LAM = 0.5
K = 1.0
ALPHA = 0.5

SINGLE = "SingleBead(translation)"
RIGID = "RigidMove(translation)"
BISECTION = "Bisection(translation)"

SINGLE_SCALE0 = 5.0  # acceptance ~0.25 (the target 0.5 is at scale ~2)
RIGID_SCALE0 = 0.05  # acceptance ~0.97 (the target 0.5 is at scale ~1)


def build(system, potential, trial, moves, seed):
    return pigs.Simulation(
        system,
        potential=potential,
        trial=trial,
        grid=pigs.TimeGrid(BETA, M),
        action=pigs.PrimitiveAction(),
        moves=moves,
        rng=seed,
        initial=(np.zeros((system.n_particles, 1)), np.zeros((system.n_particles, 0))),
    )


def oscillator() -> pigs.Simulation:
    return _oscillator().fresh()


def free_particle() -> pigs.Simulation:
    return _free_particle().fresh()


def stiff_bisection() -> pigs.Simulation:
    return _stiff_bisection().fresh()


@functools.cache
def _oscillator() -> SharedSimulation:
    moves = pigs.MoveSchedule(
        [
            (pigs.SingleBead("translation", scale=SINGLE_SCALE0), 1.0),
            (pigs.RigidMove("translation", scale=RIGID_SCALE0), 1.0),
        ]
    )
    system = pigs.System(1, translation=pigs.Translation(1, LAM))
    return SharedSimulation(
        build(system, pigs.HarmonicTrap(K), pigs.GaussianTrial(ALPHA), moves, seed=8501)
    )


@functools.cache
def _free_particle() -> SharedSimulation:
    moves = pigs.MoveSchedule([(pigs.RigidMove("translation", scale=0.3), 1.0)])
    system = pigs.System(1, translation=pigs.Translation(1, LAM))
    return SharedSimulation(
        build(system, pigs.HarmonicTrap(0.0), pigs.ConstantTrial(), moves, seed=8502)
    )


@functools.cache
def _stiff_bisection() -> SharedSimulation:
    # Measured acceptance at scale 1 with 10000 attempts: 0.18 (k = 1), 0.11 (k = 2); target 0.5.
    moves = pigs.MoveSchedule([(pigs.Bisection("translation", levels=3, scale=2.0), 1.0)])
    system = pigs.System(1, translation=pigs.Translation(1, LAM))
    return SharedSimulation(
        build(system, pigs.HarmonicTrap(2.0), pigs.GaussianTrial(ALPHA), moves, seed=8503)
    )


def production_acceptance(sim: pigs.Simulation, n_sweeps: int) -> dict[str, float]:
    """Acceptance of every move in one production block (the counters were just zeroed by
    ``equilibrate``)."""
    (block,) = sim.run(1, n_sweeps)
    return {name: stats["acceptance"] for name, stats in block.move_stats.items()}


# ----------------------------------------------------------------- acceptance targets


def test_tuning_reaches_target_acceptance():
    """From far-off scales tuning brings both moves to within +-0.1 of the target, first 0.5
    then 0.3 (untuned: ~0.25 and ~0.97)."""
    sim = oscillator()
    for target in (0.5, 0.3):
        sim.equilibrate(2000, tune=True, target_acceptance=target)
        acceptance = production_acceptance(sim, 10_000)
        assert set(acceptance) == {SINGLE, RIGID}
        for name, a in acceptance.items():
            assert abs(a - target) < 0.1, f"{name}: acceptance {a:.3f}, target {target}"


def test_scales_are_frozen_outside_tuning():
    """``run`` and ``equilibrate(tune=False)`` never change the scales or the Move objects."""
    sim = oscillator()
    sim.equilibrate(100, tune=True)
    frozen = sim.scales
    list(sim.run(3, 200))
    assert sim.scales == frozen
    sim.equilibrate(300)
    assert sim.scales == frozen
    sim.equilibrate(300, tune=False, target_acceptance=0.1)
    assert sim.scales == frozen
    sim.step(50)
    sim.sweep()
    assert sim.scales == frozen
    assert {m.name: m.scale for m in sim.schedule.moves} == {
        SINGLE: SINGLE_SCALE0,
        RIGID: RIGID_SCALE0,
    }


# ------------------------------------------------------------- the rule, deterministically


@pytest.mark.parametrize(("n_sweeps", "target"), [(3, 0.5), (7, 0.75)])
def test_always_accepted_move_follows_the_update_rule(n_sweeps, target):
    """A free particle\'s rigid translation is always accepted, so with R = min(20, n) rounds
    the scale is s0 * exp(R * (1 - target)) exactly."""
    sim = free_particle()
    s0 = sim.scales[RIGID]
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # below the bound: no warning
        sim.equilibrate(n_sweeps, tune=True, target_acceptance=target)
    rounds = min(20, n_sweeps)
    assert rounds * (1 - target) < np.log(100)
    assert sim.scales[RIGID] == pytest.approx(s0 * np.exp(rounds * (1 - target)), rel=1e-12)
    # The acceptance really is 1 (the counters were zeroed, so this is a fresh run).
    assert production_acceptance(sim, 50)[RIGID] == 1.0


def test_always_accepted_move_stops_at_the_upper_bound():
    """The scale stops exactly at 100 * s0 and warns, naming the move; again from there."""
    sim = free_particle()
    s0 = sim.scales[RIGID]
    with pytest.warns(UserWarning, match=re.escape(RIGID)):
        sim.equilibrate(40, tune=True)
    assert sim.scales[RIGID] == pytest.approx(100 * s0, rel=1e-12)
    assert production_acceptance(sim, 50)[RIGID] == 1.0

    s1 = sim.scales[RIGID]
    with pytest.warns(UserWarning, match=re.escape(RIGID)):
        sim.equilibrate(500, tune=True)
    assert sim.scales[RIGID] == pytest.approx(100 * s1, rel=1e-12)


# --------------------------------------------------------------- bisection not tuned


def test_bisection_scale_is_not_tuned():
    """Tuning leaves a bisection\'s scale alone (2 stays 2); its acceptance there is below
    ``BISECTION_LOW_ACCEPTANCE``, so a ``UserWarning`` names the move and suggests fewer levels."""
    sim = stiff_bisection()
    assert sim.scales[BISECTION] == 2.0
    with pytest.warns(UserWarning, match=re.escape(BISECTION)) as record:
        sim.equilibrate(400, tune=True)
    assert sim.scales[BISECTION] == 2.0
    assert any("levels" in str(w.message) for w in record)
    assert production_acceptance(sim, 3000)[BISECTION] < BISECTION_LOW_ACCEPTANCE


# ---------------------------------------------------------------------------- physics


def test_path_covariance_is_exact_after_tuning():
    """After tuning the path distribution is the exact discrete Gaussian one (a tuner that
    kept adapting during production would bias the variances)."""
    sim = oscillator()
    sim.equilibrate(2000, tune=True)
    sim.equilibrate(500)
    n = 150_000
    x = np.empty((n, M))
    for i in range(n):
        sim.sweep()
        x[i] = sim.path.x[:, 0, 0]
    exact = GaussianPath(BETA, M, lam=LAM, k=K, trial_alpha=ALPHA)
    cov = exact.covariance[:, 0, :, 0]
    c = M // 2
    pairs = [(s, s) for s in range(M)] + [(0, c), (0, M - 1), (c, c + 1), (1, M - 2)]
    products = np.stack([x[:, i] * x[:, j] for i, j in pairs], axis=1)
    alpha = DEFAULT_ALPHA / 2
    assert_mean_close(x, np.zeros(M), alpha=alpha, atol=1e-12)
    assert_mean_close(products, [cov[i, j] for i, j in pairs], alpha=alpha)
