"""Tests for the coarse-dominated block diagnostic of ``ExtrapolatedAction``.

A block of the extrapolated action is *coarse-dominated* when its coarsest term exceeds its
finest term, ``1/45 e^{-tau c} > 64/45 e^{-tau a}``, i.e. ``y = tau (a - c) > ln 64``. Then
the extrapolation is invalid there (interior beads of a block overlap while the end slices
do not). Moves count the accepted proposals that leave at least one such block among the
blocks they changed in ``counts[COARSE_DOMINATED]``, next to ``NEGATIVE_WEIGHTS``;
``Simulation`` warns once per block if that fraction of accepts exceeds ``1e-3``.

Interface the implementer must provide (the tests below are frozen):

- ``pigs.action.extrapolated.block_coarse_dominated(v: NDArray[np.float64], i: int,
  tau: float) -> bool`` (``@njit(nogil=True)``, beside ``block_log_weight``): ``True`` iff
  ``tau (a - c) > ln 64`` for the block of slices ``i..i+4`` of the slice energies ``v``
  (strict inequality).
- ``pigs.moves.base.COARSE_DOMINATED``: column of the counter row, between
  ``NEGATIVE_WEIGHTS`` and ``STAGES``; ``MoveStats.coarse_dominated`` (``int`` property);
  key ``"coarse_dominated"`` in ``MoveStats.to_dict`` / ``from_dict``.
- The end-of-block ``RuntimeWarning`` names the move (``move.name``, e.g.
  ``"Bisection(translation)"``) and contains the word ``PrimitiveAction``.

Three ``Simulation`` builds, all 4 particles in 2D with ``HarmonicTrap`` and M = 33: the
steep core ``(sigma/r)^12`` with the extrapolated and with the primitive action, and a
smooth Gaussian repulsion with the extrapolated action. Each is built once and restored
per test. The smooth case needs its own build: it checks that a smooth potential never
produces a coarse-dominated block, which a smaller core size would not show.
"""

import functools
import importlib
import math
import warnings

import numpy as np
import pytest
from numba import njit

import pigs
from helpers.harness import BACKENDS, SharedSimulation
from pigs.action.base import Action
from pigs.action.extrapolated import block_coarse_dominated as _numba_block_coarse_dominated
from pigs.moves.base import (
    COARSE_DOMINATED,
    NEGATIVE_WEIGHTS,
    STAGES,
    MoveStats,
    counter_width,
)

LN64 = math.log(64.0)

# --------------------------------------------------------------- the block criterion


def block_coarse_dominated(backend: str, v: np.ndarray, i: int, tau: float) -> bool:
    """The block criterion of either backend. C++: ``pigs._core.testing.block_coarse_dominated
    (v, i, tau) -> bool``, same arguments as the Numba function."""
    if backend == "numba":
        return _numba_block_coarse_dominated(v, i, tau)
    return importlib.import_module("pigs._core").testing.block_coarse_dominated(v, i, tau)


def block(y: float, tau: float, ends: float = 0.0) -> np.ndarray:
    """Slice energies of one block with ``tau (a - c) = y`` exactly up to rounding:
    ``V0 = V4 = ends``, ``V1 = V2 = V3 = s`` with ``a - c = 3 (s - ends)``."""
    s = ends + y / (3.0 * tau)
    return np.array([ends, s, s, s, ends])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("tau", [0.01, 0.0625, 0.5])
@pytest.mark.parametrize("ends", [0.0, 2.5, -1.0])
def test_criterion_at_its_boundary(backend, tau, ends):
    """Guess: a margin of 1e-9 in ``y`` is far above rounding (~1e-15 for these sizes)."""
    below = block(LN64 - 1e-9, tau, ends)
    above = block(LN64 + 1e-9, tau, ends)
    assert block_coarse_dominated(backend, below, 0, tau) is False
    assert block_coarse_dominated(backend, above, 0, tau) is True


@pytest.mark.parametrize("backend", BACKENDS)
def test_criterion_far_from_boundary(backend):
    assert not block_coarse_dominated(backend, np.zeros(5), 0, 0.1)
    assert not block_coarse_dominated(
        backend, block(-5.0, 0.1), 0, 0.1
    )  # y < 0: coarse term smaller
    assert block_coarse_dominated(backend, block(50.0, 0.1), 0, 0.1)
    assert block_coarse_dominated(backend, np.array([0.0, 1e19, 1e19, 1e19, 0.0]), 0, 0.01)


@pytest.mark.parametrize("backend", BACKENDS)
def test_criterion_uses_the_block_at_offset_i(backend):
    tau = 0.0625
    v = np.concatenate([np.zeros(4), block(LN64 + 0.5, tau)[:4], np.zeros(5)])
    # blocks at i = 0, 4, 8: only the middle one (slices 4..8) has a large interior
    v[8] = 0.0
    assert [block_coarse_dominated(backend, v, i, tau) for i in (0, 4, 8)] == [False, True, False]


@pytest.mark.parametrize("backend", BACKENDS)
def test_criterion_matches_the_defining_comparison(backend):
    """Random moderate blocks against ``1/45 e^{-tau c} > 64/45 e^{-tau a}`` (NumPy)."""
    rng = np.random.default_rng(5)
    tau = 0.2
    agree = 0
    for _ in range(500):
        v = rng.uniform(-3.0, 12.0, 5)
        a = (v[0] + v[4]) / 2 + v[1] + v[2] + v[3]
        c = 2 * (v[0] + v[4])
        y = tau * (a - c)
        if abs(y - LN64) < 1e-6:
            continue
        expected = math.exp(-tau * c) / 45 > 64 / 45 * math.exp(-tau * a)
        assert block_coarse_dominated(backend, v, 0, tau) is expected
        agree += 1
    assert agree > 400


# ------------------------------------------------------ MoveStats plumbing (no build)


def test_counter_column_sits_between_negative_weights_and_stages():
    assert NEGATIVE_WEIGHTS < COARSE_DOMINATED < STAGES
    assert counter_width(0) > COARSE_DOMINATED


def test_move_stats_property_and_dict_round_trip():
    stats = MoveStats("m", 2)
    assert stats.coarse_dominated == 0
    stats.counts[COARSE_DOMINATED] = 7
    assert stats.coarse_dominated == 7
    assert type(stats.coarse_dominated) is int
    d = stats.to_dict()
    assert d["coarse_dominated"] == 7 and type(d["coarse_dominated"]) is int
    back = MoveStats.from_dict(d)
    assert back.coarse_dominated == 7
    assert back.to_dict() == d
    big = 2**62 + 3
    stats.counts[COARSE_DOMINATED] = big
    assert MoveStats.from_dict(stats.to_dict()).coarse_dominated == big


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
    assert any(
        "Bisection" in str(w.message) and issubclass(w.category, RuntimeWarning) for w in record
    ), f"no warning names the move; moves are {moves}"
    stats = blocks[-1].move_stats
    assert all("coarse_dominated" in s for s in stats.values())
    total = sum(s["coarse_dominated"] for s in stats.values())
    assert total > 0
    for s in stats.values():
        assert 0 <= s["coarse_dominated"] <= s["accepts"]
    # the counter is the same number everywhere it is reported
    assert sim.move_stats == stats


def test_primitive_action_counts_zero_and_does_not_warn():
    sim = stiff_primitive().fresh(seed=7)
    blocks = run_quietly(sim)
    assert all(s["coarse_dominated"] == 0 for s in blocks[-1].move_stats.values())
    assert sum(s["accepts"] for s in blocks[-1].move_stats.values()) > 0


def test_soft_repulsion_counts_zero_and_does_not_warn():
    sim = soft().fresh(seed=7)
    blocks = run_quietly(sim)
    stats = blocks[-1].move_stats
    assert all("coarse_dominated" in s for s in stats.values())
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
