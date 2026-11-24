"""Tests for step-size tuning, ``Simulation.equilibrate(tune=True)`` (step 8.5).

Three simulations are built for the whole module (each is shared through ``functools.cache``):

* ``oscillator()``: 1D harmonic oscillator (lam = 1/2, k = 1, beta = 2, M = 9, primitive
  action, ``GaussianTrial(0.5)``), ``SingleBead`` and ``RigidMove`` started far from their
  good scales. Its path distribution is known exactly (``GaussianPath``).
* ``free_particle()``: a free particle with a lone ``RigidMove``, which is accepted with
  probability 1 whatever its scale, so the tuning rule can be checked to rounding error.
* ``stiff_bisection()``: an oscillator where a ``Bisection`` at its floor scale of 1 is
  accepted less often than the target.

Each builder compiles once and snapshots the state right after construction; every call
restores that snapshot (``set_state``, which also restores the scales), so each test starts
from the same chain and the starting scales whatever the test order.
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
    """From scales far from good ones (SingleBead 5, Rigid 0.05) tuning brings both moves
    to within +-0.1 of the target, first 0.5 then 0.3 (the second tuning starts from the
    scales of the first, so the scales must move back the other way).

    Untuned, the acceptances are ~0.25 and ~0.97 (0.5 and 0.3 are 0.25-0.47 away); a tuner
    that moves the scale the wrong way, or not at all, fails by many times the tolerance. The
    production acceptance over 10000 attempts has a standard error of ~0.005, the scale
    jitter of the last tuning rounds changes it by ~0.03.
    """
    sim = oscillator()
    for target in (0.5, 0.3):
        sim.equilibrate(2000, tune=True, target_acceptance=target)
        acceptance = production_acceptance(sim, 10_000)
        assert set(acceptance) == {SINGLE, RIGID}
        for name, a in acceptance.items():
            assert abs(a - target) < 0.1, f"{name}: acceptance {a:.3f}, target {target}"


def test_tuning_actually_changes_the_scales():
    """The tuned scales are different from the starting ones, and the Move objects keep theirs
    (``Simulation.scales`` is the only place they change)."""
    sim = oscillator()
    moves = {m.name: m for m in sim.schedule.moves}
    before = sim.scales
    sim.equilibrate(400, tune=True)
    after = sim.scales
    assert set(after) == {SINGLE, RIGID}
    assert all(after[name] != before[name] for name in after)
    assert all(np.isfinite(s) and s > 0 for s in after.values())
    assert moves[SINGLE].scale == SINGLE_SCALE0
    assert moves[RIGID].scale == RIGID_SCALE0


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


def test_equilibrate_zero_rounds_changes_nothing_but_the_counters():
    sim = oscillator()
    sim.equilibrate(50, tune=True)
    for _ in range(5):
        sim.sweep()
    assert all(s["attempts"] > 0 for s in sim.move_stats.values())
    scales, x = sim.scales, sim.path.x.copy()
    sim.equilibrate(0, tune=True)
    assert sim.scales == scales
    np.testing.assert_array_equal(sim.path.x, x)
    assert all(s["attempts"] == 0 and s["accepts"] == 0 for s in sim.move_stats.values())


# ------------------------------------------------------------- the rule, deterministically


@pytest.mark.parametrize(("n_sweeps", "target"), [(3, 0.5), (1, 0.5), (2, 0.25), (7, 0.75)])
def test_always_accepted_move_follows_the_update_rule(n_sweeps, target):
    """A free particle's rigid translation is always accepted, so with R = min(20, n) rounds
    the scale is s0 * exp(R * (1 - target)) exactly (all below the bound 100 * s0). A wrong
    round count, a wrong target or a different update formula changes the result by a factor
    of at least exp(0.25), i.e. by 10 orders of magnitude more than the tolerance."""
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
    """With n = 40 (R = 20) the unclipped scale would be s0 * exp(10): the scale ends exactly
    at 100 * s0, warns (naming the move), and a further tuning from there is bounded again
    (relative to the new s0)."""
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


# ------------------------------------------------------------------- bisection floor


def test_bisection_scale_is_floored_at_one():
    """A stiff oscillator (k = 2): a Bisection at scale 1 is accepted ~0.11 of the time,
    below the target 0.5, so tuning from scale 2 descends to the floor and stays there: the
    scale is exactly 1.0, a ``UserWarning`` names the move and suggests fewer levels, and the
    acceptance in production really is below the target. Without the floor the scale would
    keep falling towards s0 / 100 = 0.02."""
    sim = stiff_bisection()
    assert sim.scales[BISECTION] == 2.0
    with pytest.warns(UserWarning, match=re.escape(BISECTION)) as record:
        sim.equilibrate(400, tune=True)
    assert sim.scales[BISECTION] == 1.0
    assert any("levels" in str(w.message) for w in record)
    a = production_acceptance(sim, 3000)[BISECTION]
    assert a < 0.4  # guessed: the measured value is ~0.11, the target 0.5


# ---------------------------------------------------------------------------- physics


def test_path_covariance_is_exact_after_tuning():
    """After tuning, the sampled path distribution is the exact discrete Gaussian one:
    means (0), variances and a few covariances of the beads (``GaussianPath``).

    Tuning happens before production, so the chain must be unaffected; a tuner that kept
    adapting during production would bias the variances. Autocorrelated samples go through
    binning errors. With 150000 sweeps the variances have a relative error of ~1.6%
    (measured), so a 10% error in the width of the path is ~6 sigma. Holm is applied inside
    each call; the two calls share alpha by Bonferroni.
    """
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
