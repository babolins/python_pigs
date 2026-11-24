"""Actions with the energy cache, and against the test reference (Phase 5, team D).

A Phase 6 move proposes positions on a range of slices, gets the energy changes from the
cache kernels (``delta``), forms ``v_new`` and asks the action for the log weight ratio,
then ``commit``s. These tests do that by hand and compare the ratio with the action
evaluated from scratch on ``v_slice`` before and after, using the block definitions of
``tests/helpers/reference.py`` (so library and reference cannot drift apart).
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest

import pigs
from helpers.harness import energy_setup
from helpers.reference import EXTRAPOLATED, PRIMITIVE, ActionBlock
from pigs import ExtrapolatedAction, PrimitiveAction
from pigs.action.base import Action, ActionKernels
from pigs.boundary import OpenBoundary
from pigs.dof import LinearRotor, Translation
from pigs.path import TimeGrid
from pigs.potentials.kernels import EnergyKernels
from pigs.potentials.library import DipoleDipole, HarmonicTrap
from pigs.system import System

GRID = TimeGrid(1.0, 17)
M, TAU = GRID.n_slices, GRID.beta / (GRID.n_slices - 1)
N = 3
ACTIONS = {
    "primitive": (PrimitiveAction, PRIMITIVE),
    "extrapolated": (ExtrapolatedAction, EXTRAPOLATED),
}

SYSTEM = System(N, translation=Translation(3, 0.5, OpenBoundary()), rotation=LinearRotor(1.0))
POTENTIAL = HarmonicTrap(1.0) + DipoleDipole(1.0)


@cache
def action_kernels(name: str) -> ActionKernels:
    return ACTIONS[name][0]().build_kernels(GRID)


@cache
def energy_kernels() -> EnergyKernels:
    return energy_setup(SYSTEM, GRID, POTENTIAL, "particle").kernels


def action_log_weight(v: np.ndarray, block: ActionBlock, tau: float) -> float:
    """``sum_blocks ln sum_k c_k prod_j exp(-tau a_kj V_j)`` from the reference definition
    (moderate ``tau V`` only: plain float evaluation)."""
    total = 0.0
    for start in range(0, len(v) - 1, block.links):
        beads = v[start : start + block.links + 1]
        total += np.log(sum(c * np.exp(-tau * np.dot(a, beads)) for c, a in block.terms))
    return float(total)


def reference_delta(
    v_old: np.ndarray, v_new: np.ndarray, s0: int, s1: int, block: ActionBlock, tau: float
) -> float:
    """``ln W_new - ln W_old`` where the proposal is ``v_new`` on ``s0..s1``."""
    proposed = v_old.copy()
    proposed[s0 : s1 + 1] = v_new[s0 : s1 + 1]
    return action_log_weight(proposed, block, tau) - action_log_weight(v_old, block, tau)


# ----------------------------------------------------------------- with the energy cache

RANGES = {
    "interior slice": (6, 6),
    "block boundary slice": (8, 8),
    "first slice": (0, 0),
    "last slice": (M - 1, M - 1),
    "start of path": (0, 5),
    "end of path": (11, M - 1),
    "multi-block": (2, 13),
    "whole path": (0, M - 1),
}


@pytest.mark.parametrize("name", ACTIONS)
@pytest.mark.parametrize("label", RANGES)
def test_ratio_with_energy_cache_matches_action_difference(name, label):
    """log_ratio_full on cache-derived v_new equals the from-scratch action difference."""
    s0, s1 = RANGES[label]
    st = energy_setup(SYSTEM, GRID, POTENTIAL, "particle", kernels=energy_kernels(), seed=5)
    params = POTENTIAL.params
    rng = np.random.default_rng(100 + s0 + 31 * s1)
    particle = 1
    v_before = st.cache.v_slice.copy()

    v_new = np.full(M, np.nan)  # NaN outside s0..s1: the action must not read it
    proposals, pair_rows = {}, {}
    for s in range(s0, s1 + 1):
        xp = st.path.x[s, particle] + 0.3 * rng.standard_normal(3)  # open boundary: no wrap
        up = st.path.u[s, particle] + 0.3 * rng.standard_normal(3)
        up /= np.linalg.norm(up)  # projection onto the sphere, as a move does
        dv = st.kernels.delta(
            st.path.x[s], st.path.u[s], s, particle, xp, up, st.species, params,
            st.cache, st.pair_out, st.work,
        )  # fmt: skip
        proposals[s], pair_rows[s] = (xp, up, dv), st.pair_out.copy()  # one row per slice
        v_new[s] = st.cache.v_slice[s] + dv
    assert np.isfinite(v_new[s0 : s1 + 1]).all()

    ratio, ok = action_kernels(name).log_ratio_full(st.cache.v_slice, v_new, s0, s1)
    assert ok

    for s, (xp, up, dv) in proposals.items():
        st.pair_out[:] = pair_rows[s]
        st.kernels.commit(
            st.path.x[s], st.path.u[s], s, particle, xp, up, st.species, params,
            st.cache, dv, st.pair_out, st.work,
        )  # fmt: skip

    # Sanity of this test's move emulation: the cache is what a full recompute gives
    # (budget: float64 rounding of a few O(1) energies, 1e-10).
    assert st.kernels.recompute(st.path.x, st.path.u, st.species, params, st.cache) < 1e-10
    outside = np.ones(M, dtype=bool)
    outside[s0 : s1 + 1] = False
    np.testing.assert_array_equal(st.cache.v_slice[outside], v_before[outside])

    # Budget: the same O(1) sums in a different order, 1e-10 absolute.
    expected = action_log_weight(st.cache.v_slice, ACTIONS[name][1], TAU) - action_log_weight(
        v_before, ACTIONS[name][1], TAU
    )
    assert ratio == pytest.approx(expected, abs=1e-10)
    assert expected != 0.0  # the move really changed the energies


# ------------------------------------------------------------- agreement with the reference


@pytest.mark.parametrize("name", ACTIONS)
@pytest.mark.parametrize("n_slices", [9, 17, 33])
def test_log_ratio_full_agrees_with_reference_blocks(name, n_slices):
    """log_ratio_full equals the difference of the reference ActionBlock weights, random ranges."""
    grid = TimeGrid(1.0, n_slices)
    tau = grid.beta / (n_slices - 1)
    kernels = ACTIONS[name][0]().build_kernels(grid)
    block = ACTIONS[name][1]
    rng = np.random.default_rng(7 + n_slices)
    for _ in range(25):
        s0 = int(rng.integers(0, n_slices))
        s1 = int(rng.integers(s0, n_slices))
        v_old = rng.standard_normal(n_slices)  # |tau dV| small: every block weight > 0
        v_new = np.full(n_slices, np.nan)
        v_new[s0 : s1 + 1] = v_old[s0 : s1 + 1] + rng.standard_normal(s1 - s0 + 1)
        expected = reference_delta(v_old, v_new, s0, s1, block, tau)
        ratio, ok = kernels.log_ratio_full(v_old, v_new, s0, s1)
        # |tau V| <~ 1 here, so ln w is well conditioned: ~1e-12 absolute covers rounding.
        assert ok
        assert ratio == pytest.approx(expected, abs=1e-12)


def test_reference_blocks_are_the_documented_actions():
    """The reference blocks have the shapes the actions are specified with."""
    assert (PRIMITIVE.links, EXTRAPOLATED.links) == (1, 4)
    assert sum(c for c, _ in EXTRAPOLATED.terms) == pytest.approx(1.0, abs=1e-15)
    assert sum(c for c, _ in PRIMITIVE.terms) == 1.0


# ------------------------------------------------------------------------------ public API


def test_actions_are_exported():
    """pigs.PrimitiveAction and pigs.ExtrapolatedAction exist, are Actions and in __all__."""
    assert pigs.PrimitiveAction is PrimitiveAction
    assert pigs.ExtrapolatedAction is ExtrapolatedAction
    assert {"PrimitiveAction", "ExtrapolatedAction"} <= set(pigs.__all__)
    assert issubclass(PrimitiveAction, Action) and issubclass(ExtrapolatedAction, Action)
    assert isinstance(PrimitiveAction().build_kernels(GRID), ActionKernels)
