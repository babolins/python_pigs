"""SingleBead mechanics: what one attempt changes, counts and leaves alone (the statistics are
in test_moves_detailed_balance.py and test_single_bead_systems.py)."""

import functools
from typing import Literal

import numpy as np
import pytest
from numba import njit

import pigs
from helpers.harness import MoveSetup, move_setup, reset_path
from pigs.action import ExtrapolatedAction, PrimitiveAction
from pigs.moves.base import ACCEPTS, ATTEMPTS, NEGATIVE_WEIGHTS
from pigs.potentials.kernels import EnergyCache

M = 9


def make_rng(seed: int = 5) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64DXSM(seed))


def snapshot(setup: MoveSetup) -> dict[str, np.ndarray]:
    cache = setup.state.cache
    return {
        "x": setup.path.x.copy(),
        "u": setup.path.u.copy(),
        "v_slice": cache.v_slice.copy(),
        "e_particle": cache.e_particle.copy(),
        "pair": cache.pair.copy(),
    }


def attempt(setup: MoveSetup, rng: np.random.Generator, scale: float) -> None:
    setup.kernel(setup.state, setup.scratch, rng, scale, setup.counts)


def assert_identical(before: dict[str, np.ndarray], after: dict[str, np.ndarray]) -> None:
    for name, old in before.items():
        assert np.array_equal(old, after[name]), f"{name} changed"


def changed_beads(old: np.ndarray, new: np.ndarray) -> list[tuple[int, int]]:
    """(slice, particle) of every bead that differs between two ``(M, N, w)`` arrays."""
    differs = np.any(old != new, axis=2)
    return [(int(s), int(p)) for s, p in zip(*np.nonzero(differs), strict=True)]


def assert_cache_consistent(setup: MoveSetup, strategy: str) -> None:
    """The cache equals a from-scratch recomputation (only ``v_slice`` for "none")."""
    state = setup.state
    # Own arrays: a cache from ``allocate_cache(path)`` shares v_slice and e_particle with
    # the path, so recomputing into it would overwrite (repair) the cache under test.
    fresh = EnergyCache(*(np.zeros_like(a) for a in state.cache))
    setup.context.energy.recompute(state.x, state.u, state.species, state.potential_params, fresh)
    cache = state.cache
    np.testing.assert_allclose(cache.v_slice, fresh.v_slice, rtol=1e-9, atol=1e-10)
    if strategy != "none":
        np.testing.assert_allclose(cache.e_particle, fresh.e_particle, rtol=1e-9, atol=1e-10)
    if strategy == "pair":
        np.testing.assert_allclose(cache.pair, fresh.pair, rtol=1e-9, atol=1e-10)


@functools.cache
def _interacting_setup(dof: str, strategy: str) -> MoveSetup:
    """3 particles in 3D, trap + dipole-dipole, a one-body trial on the moved DOF."""
    translation = pigs.Translation(3, 0.5)
    system = pigs.System(3, translation=translation, rotation=pigs.LinearRotor(1.0))
    potential = pigs.HarmonicTrap(1.0) + pigs.DipoleDipole(1.0)
    trial = pigs.GaussianTrial(0.3) * pigs.FieldAlignedRotorTrial(0.5)
    return move_setup(
        system,
        pigs.TimeGrid(1.0, M),
        potential,
        trial,
        PrimitiveAction(),
        pigs.SingleBead(dof),
        strategy=strategy,  # type: ignore[arg-type]  # parametrised over valid strategies
    )


def interacting_setup(dof: str, strategy: str) -> MoveSetup:
    """The shared compiled setup (one per configuration) started from a fresh path."""
    return reset_path(_interacting_setup(dof, strategy))  # type: ignore[return-value]  # a MoveSetup in, a MoveSetup out


ACCEPT_CASES = [
    ("translation", "none"),
    ("translation", "pair"),
    ("rotation", "particle"),
]


@pytest.mark.parametrize(("dof", "strategy"), ACCEPT_CASES)
def test_accept_updates_one_bead_and_reject_changes_nothing(dof, strategy):
    setup = interacting_setup(dof, strategy)
    rng = make_rng()
    moved, other = ("x", "u") if dof == "translation" else ("u", "x")
    n_attempts = 400
    accepted = rejected = 0
    for k in range(n_attempts):
        before = snapshot(setup)
        accepts_before = int(setup.counts[ACCEPTS])
        attempt(setup, rng, 3.0)
        after = snapshot(setup)
        assert setup.counts[ATTEMPTS] == k + 1
        if setup.counts[ACCEPTS] == accepts_before + 1:
            accepted += 1
            assert len(changed_beads(before[moved], after[moved])) == 1
            assert np.array_equal(before[other], after[other])
            assert_cache_consistent(setup, strategy)
        else:
            assert setup.counts[ACCEPTS] == accepts_before
            rejected += 1
            assert_identical(before, after)
    assert accepted >= 20 and rejected >= 20, (accepted, rejected)
    assert setup.counts[ACCEPTS] == accepted


def negative_weight_setup(policy: Literal["reject", "raise"] = "reject") -> MoveSetup:
    system = pigs.System(1, translation=pigs.Translation(1, 0.5))
    action = ExtrapolatedAction(negative_policy=policy)

    def zeros(system, rng):
        return np.zeros((1, 1)), np.zeros((1, system.orientation_width))

    return move_setup(
        system,
        pigs.TimeGrid(4.0, M),
        pigs.HarmonicTrap(1.0),
        pigs.ConstantTrial(),
        action,
        pigs.SingleBead("translation"),
        initial=zeros,
    )


def test_negative_weights_are_counted_and_rejected():
    setup = negative_weight_setup()
    rng = make_rng(3)
    negatives = 0
    for _ in range(600):
        before = snapshot(setup)
        neg, acc = int(setup.counts[NEGATIVE_WEIGHTS]), int(setup.counts[ACCEPTS])
        attempt(setup, rng, 20.0)
        if setup.counts[NEGATIVE_WEIGHTS] > neg:
            negatives += 1
            assert setup.counts[NEGATIVE_WEIGHTS] == neg + 1
            assert setup.counts[ACCEPTS] == acc
            assert_identical(before, snapshot(setup))
    assert negatives > 0
    assert setup.counts[NEGATIVE_WEIGHTS] == negatives


def test_negative_weight_raises_with_raise_policy():
    setup = negative_weight_setup("raise")
    rng = make_rng(3)
    with pytest.raises(RuntimeError):
        for _ in range(5000):
            attempt(setup, rng, 20.0)
        pytest.fail("no negative weight in 5000 attempts")


def test_zero_kinetic_constant_particle_is_never_moved():
    system = pigs.System(2, translation=pigs.Translation(1, [0.5, 0.0]))
    setup = move_setup(
        system,
        pigs.TimeGrid(1.0, M),
        pigs.HarmonicTrap(1.0),
        pigs.ConstantTrial(),
        PrimitiveAction(),
        pigs.SingleBead("translation"),
    )
    rng = make_rng(8)
    start = setup.path.x.copy()
    for _ in range(500):
        attempt(setup, rng, 1.0)
    assert np.array_equal(setup.path.x[:, 1], start[:, 1])
    assert not np.array_equal(setup.path.x[:, 0], start[:, 0])


@njit(nogil=True)
def _short_range(dr, ui, uj, i, j, species_i, species_j, params):  # compiled kernel
    r_sq = 0.0
    for a in range(dr.shape[0]):
        r_sq += dr[a] * dr[a]
    return params[0] * np.exp(-r_sq) if r_sq < params[1] * params[1] else 0.0


def test_periodic_box_keeps_positions_wrapped_and_cache_consistent():
    length = 4.0
    system = pigs.System(4, translation=pigs.Translation(2, 0.5, pigs.PeriodicBox(length)))
    potential = pigs.Potential(
        pair=_short_range, params=np.array([2.0, length / 2]), cutoff=length / 2
    )
    setup = move_setup(
        system,
        pigs.TimeGrid(1.0, M),
        potential,
        pigs.ConstantTrial(),
        PrimitiveAction(),
        pigs.SingleBead("translation"),
    )
    rng = make_rng(2)
    for _ in range(1500):
        attempt(setup, rng, 6.0)
    x = setup.path.x
    # Acceptance at scale 6 is ~7% (measured: 1450 of 20000), so ~109 accepts are expected;
    # the bound only checks that moves happen (it was 100, at the expected value).
    assert setup.counts[ACCEPTS] > 30
    assert np.all(x >= 0.0) and np.all(x < length)
    assert_cache_consistent(setup, "particle")
