"""Coarse-dominated blocks of ``ExtrapolatedAction``.

A block is coarse-dominated when ``1/45 e^{-tau c} > 64/45 e^{-tau a}``, i.e.
``y = tau (a - c) > ln 64``: the extrapolation is then invalid there. Accepted proposals that
leave such a block are counted in ``counts[COARSE_DOMINATED]`` and ``Simulation`` warns when
their fraction exceeds ``1e-3``. Simulations: 4 particles in 2D, M = 33, steep core
(sigma/r)^12 with each action, and a smooth Gaussian repulsion.
"""

import functools
import importlib
import math
import warnings

import numpy as np
import pytest
from numba import njit

import pigs
from helpers.harness import SharedSimulation
from pigs.action.base import Action
from pigs.moves.base import COARSE_DOMINATED

LN64 = math.log(64.0)


def block_coarse_dominated(v: np.ndarray, i: int, tau: float) -> bool:
    return importlib.import_module("pigs._core").testing.block_coarse_dominated(v, i, tau)


def block(y: float, tau: float, ends: float = 0.0) -> np.ndarray:
    """Slice energies of one block with ``tau (a - c) = y``: ``V0 = V4 = ends``, the rest
    ``s`` with ``a - c = 3 (s - ends)``."""
    s = ends + y / (3.0 * tau)
    return np.array([ends, s, s, s, ends])


@pytest.mark.parametrize("tau", [0.01, 0.5])
@pytest.mark.parametrize("ends", [0.0, -1.0])
def test_criterion_at_its_boundary(tau, ends):
    assert block_coarse_dominated(block(LN64 - 1e-9, tau, ends), 0, tau) is False
    assert block_coarse_dominated(block(LN64 + 1e-9, tau, ends), 0, tau) is True


def test_criterion_uses_the_block_at_offset_i():
    tau = 0.0625
    v = np.concatenate([np.zeros(4), block(LN64 + 0.5, tau)[:4], np.zeros(5)])
    v[8] = 0.0
    assert [block_coarse_dominated(v, i, tau) for i in (0, 4, 8)] == [False, True, False]


def test_criterion_matches_the_defining_comparison():
    """Random blocks against ``1/45 e^{-tau c} > 64/45 e^{-tau a}`` (NumPy)."""
    rng = np.random.default_rng(5)
    tau = 0.2
    agree = 0
    for _ in range(500):
        v = rng.uniform(-3.0, 12.0, 5)
        a = (v[0] + v[4]) / 2 + v[1] + v[2] + v[3]
        c = 2 * (v[0] + v[4])
        if abs(tau * (a - c) - LN64) < 1e-6:
            continue
        expected = math.exp(-tau * c) / 45 > 64 / 45 * math.exp(-tau * a)
        assert block_coarse_dominated(v, 0, tau) is expected
        agree += 1
    assert agree > 400


# ------------------------------------------------------------------ simulations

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
    """Two production blocks; any ``RuntimeWarning`` is an error."""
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
    total = sum(s["coarse_dominated"] for s in stats.values())
    assert total > 0
    for s in stats.values():
        assert 0 <= s["coarse_dominated"] <= s["accepts"]
    # the counter is the same number everywhere it is reported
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
    shared.fresh()  # back to the just-built state: counters zero
    assert all(s["coarse_dominated"] == 0 for s in sim.move_stats.values())
    sim.set_state(state)
    assert np.array_equal(np.asarray(sim.get_state()["counts"])[:, COARSE_DOMINATED], column)
    assert sim.move_stats == stats
