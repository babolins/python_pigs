"""Coarse-dominated blocks of ``ExtrapolatedAction`` through the public ``Simulation`` API.

The scalar block criterion ``tau * (a - c) > ln 64`` is unit-tested in CTest
(``cpp/tests/test_action.cpp``). Here we verify that ``Simulation`` counts coarse-dominated
accepted proposals, warns when their fraction exceeds ``1e-3``, stays quiet for smooth
potentials and ``PrimitiveAction``, and preserves the counter across ``get_state`` / ``set_state``.
"""

import functools
import warnings

import numpy as np
import pytest
from numba import njit

import pigs
from helpers.harness import SharedSimulation
from pigs.action.base import Action
from pigs.moves.base import COARSE_DOMINATED

N = 4
BETA = 12.0  # M = 33: tau = 0.375, coarse blocks of 1.5
SWEEPS = 60
SIGMA = 1.0


@njit(nogil=True)
def stiff_core(dr, ui, uj, i, j, si, sj, params):
    s = 0.0
    for k in range(dr.shape[0]):
        s += dr[k] * dr[k]
    return (params[0] * params[0] / s) ** 6


@njit(nogil=True)
def soft_core(dr, ui, uj, i, j, si, sj, params):
    s = 0.0
    for k in range(dr.shape[0]):
        s += dr[k] * dr[k]
    return params[0] * np.exp(-s)


def build(pair, action: Action) -> SharedSimulation:
    angles = np.arange(N) * 2.0 * np.pi / N
    x0 = 1.2 * SIGMA * np.stack([np.cos(angles), np.sin(angles)], axis=1)
    sim = pigs.Simulation(
        pigs.System(N, translation=pigs.Translation(2, 0.5)),
        potential=pigs.HarmonicTrap(1.0) + pigs.Potential(pair=pair, params=np.array([SIGMA])),
        trial=pigs.GaussianTrial(0.5),
        grid=pigs.TimeGrid(BETA, 33),
        action=action,
        observables=[pigs.MixedEnergy()],
        rng=pigs.default_rng(1),
        initial=(x0, np.zeros((N, 0))),
    )
    return SharedSimulation(sim)


@functools.cache
def stiff() -> SharedSimulation:
    return build(stiff_core, pigs.ExtrapolatedAction())


@functools.cache
def stiff_primitive() -> SharedSimulation:
    return build(stiff_core, pigs.PrimitiveAction())


@functools.cache
def soft() -> SharedSimulation:
    return build(soft_core, pigs.ExtrapolatedAction())


def run_quietly(sim: pigs.Simulation) -> list[pigs.BlockResult]:
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        return list(sim.run(2, SWEEPS))


def test_stiff_core_counts_coarse_dominated_and_warns():
    sim = stiff().fresh(seed=7)
    with pytest.warns(RuntimeWarning, match="PrimitiveAction") as record:
        blocks = list(sim.run(2, SWEEPS))
    moves = {m.name for m in sim.schedule.moves}
    assert any("Bisection" in str(w.message) for w in record), f"no warning names a move: {moves}"
    stats = blocks[-1].move_stats
    assert all("coarse_dominated" in s for s in stats.values())
    assert sum(s["coarse_dominated"] for s in stats.values()) > 0
    for s in stats.values():
        assert 0 <= s["coarse_dominated"] <= s["accepts"]
    assert sim.move_stats == stats


@pytest.mark.parametrize("build_sim", [stiff_primitive, soft], ids=["primitive", "soft"])
def test_no_coarse_dominated_blocks_and_no_warning(build_sim):
    stats = run_quietly(build_sim().fresh(seed=7))[-1].move_stats
    assert all(s["coarse_dominated"] == 0 for s in stats.values())
    assert sum(s["accepts"] for s in stats.values()) > 0


def test_counter_survives_get_state_set_state():
    shared = stiff()
    sim = shared.fresh(seed=7)
    with pytest.warns(RuntimeWarning):
        next(sim.run(1, SWEEPS))
    state = sim.get_state()
    column = np.asarray(state["counts"])[:, COARSE_DOMINATED]
    assert column.sum() > 0
    stats = sim.move_stats
    shared.fresh()
    assert all(s["coarse_dominated"] == 0 for s in sim.move_stats.values())
    sim.set_state(state)
    assert np.array_equal(np.asarray(sim.get_state()["counts"])[:, COARSE_DOMINATED], column)
    assert sim.move_stats == stats
