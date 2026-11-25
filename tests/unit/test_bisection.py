"""Bisection mechanics : construction, agreement with a Python oracle, what
an attempt changes and counts, and the free-particle limit in which every stage accepts.

The statistics of the move live in test_moves_detailed_balance.py. Here every attempt is
made from Python, one at a time, so the state before and after can be compared exactly.

The centrepiece is :func:`oracle_attempt`, a second, literal transcription of the
``Bisection`` docstring that calls the setup's own compiled kernels from Python. Each
compiled attempt is compared with it: same path, cache, counters and rng state.
"""

import copy
from functools import cache
from typing import Literal, NamedTuple

import numpy as np
import pytest

import pigs
from helpers.harness import MoveSetup, move_setup, reset_path
from helpers.shared_setups import M_B, ZERO_PATH, bisection_setup
from helpers.stats import assert_counts_match
from pigs.action import ExtrapolatedAction, PrimitiveAction
from pigs.moves.base import (
    ACCEPTS,
    ATTEMPTS,
    NEGATIVE_WEIGHTS,
    STAGES,
    MoveScratch,
    MoveState,
    allocate_scratch,
    random_index,
)
from pigs.potentials.kernels import EnergyCache, allocate_cache

M = 9
# guessed: widths from "mostly accepted" to "mostly rejected"; the oracle tests need a mix
# of acceptances and rejections at every stage, which is asserted.
SCALES = (1.0, 2.5, 5.0)
ATTEMPTS_PER_SCALE = 300
CONFIGS = ("translation", "rotation", "extrapolated")


def make_rng(seed: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64DXSM(seed))


def clone_rng(rng: np.random.Generator) -> np.random.Generator:
    twin = np.random.Generator(np.random.PCG64DXSM(0))
    twin.bit_generator.state = copy.deepcopy(rng.bit_generator.state)
    return twin


def attempt(setup: MoveSetup, rng: np.random.Generator, scale: float) -> None:
    setup.kernel(setup.state, setup.scratch, rng, scale, setup.counts)


# ------------------------------------------------------------------------ setups


def strategy_of(kind: str) -> Literal["pair", "particle"]:
    return "pair" if kind == "extrapolated" else "particle"


@cache
def interacting(kind: str) -> MoveSetup:
    """3 particles in 3D (translation lam = [0.5, 0.5, 0], rotation B = 1), trap +
    dipole-dipole, one-body trials, M = 9. ``kind`` is one of CONFIGS:
    translation L = 2, rotation L = 2, and extrapolated translation L = 3 (M - 1 = 2**L,
    so every attempt moves both path ends) with the ``"pair"`` cache strategy (the others
    use ``"particle"``; the primitive x pair combination is not built here)."""
    system = pigs.System(
        3,
        translation=pigs.Translation(3, [0.5, 0.5, 0.0]),
        rotation=pigs.LinearRotor(1.0),
    )
    extrapolated = kind == "extrapolated"
    move = pigs.Bisection(
        "rotation" if kind == "rotation" else "translation", 3 if extrapolated else 2
    )
    return move_setup(
        system,
        pigs.TimeGrid(1.0, M),
        pigs.HarmonicTrap(1.0) + pigs.DipoleDipole(1.0),
        pigs.GaussianTrial(0.3) * pigs.FieldAlignedRotorTrial(0.5),
        ExtrapolatedAction() if extrapolated else PrimitiveAction(),
        move,
        strategy=strategy_of(kind),
    )


def fresh(kind: str, seed: int) -> MoveSetup:
    setup = reset_path(interacting(kind), seed=seed)
    assert isinstance(setup, MoveSetup)
    return setup


def n_stages_of(setup: MoveSetup) -> int:
    assert isinstance(setup.move, pigs.Bisection)
    return setup.move.levels


def n_links(setup: MoveSetup) -> int:
    assert isinstance(setup.move, pigs.Bisection)
    return 2**setup.move.levels


# ---------------------------------------------------------------------- construction


def test_levels_validated_like_a_count():
    with pytest.raises(ValueError, match="levels"):
        pigs.Bisection("translation", 0)
    with pytest.raises(TypeError, match="levels"):
        pigs.Bisection("translation", 2.5)  # type: ignore[arg-type]  # the point of the test
    assert pigs.Bisection("rotation", 1).levels == 1


@pytest.mark.parametrize("levels", [1, 2, 3])
def test_n_stages_counts_stage_zero(levels):
    assert pigs.Bisection("translation", levels).n_stages == levels + 1


def test_default_name_and_dof_check():
    assert pigs.Bisection("translation").name == "Bisection(translation)"
    assert pigs.Bisection("rotation", 2, name="b").name == "b"
    with pytest.raises(ValueError, match="dof"):
        pigs.Bisection("spin")


@pytest.mark.parametrize(("levels", "n_slices"), [(2, 5), (3, 9), (4, 17)])
def test_validate_passes_at_equality_and_fails_below(levels, n_slices):
    move = pigs.Bisection("translation", levels)
    move.validate(pigs.TimeGrid(1.0, n_slices))  # n_slices - 1 == 2**levels
    with pytest.raises(ValueError, match="n_slices"):
        move.validate(pigs.TimeGrid(1.0, n_slices - 2))


@pytest.mark.parametrize(("levels", "n_particles", "n_slices"), [(1, 2, 5), (3, 4, 17), (2, 1, 9)])
def test_steps_hint(levels, n_particles, n_slices):
    hint = pigs.Bisection("rotation", levels).steps_hint(n_particles, pigs.TimeGrid(1.0, n_slices))
    assert hint == pytest.approx(n_particles * n_slices / (2**levels - 1))


# --------------------------------------------------------------------------- oracle


class Attempt(NamedTuple):
    """What one oracle attempt did, for the coverage assertions."""

    p: int
    s0: int
    stage0_ran: bool
    rejected_at: int | None  # stage of the rejection, None if accepted
    negative_weight: bool


def copy_state(state: MoveState) -> MoveState:
    c = state.cache
    return state._replace(
        x=state.x.copy(),
        u=state.u.copy(),
        cache=EnergyCache(c.v_slice.copy(), c.e_particle.copy(), c.pair.copy()),
    )


def oracle_attempt(
    setup: MoveSetup,
    state: MoveState,
    scratch: MoveScratch,
    rng: np.random.Generator,
    scale: float,
    counts: np.ndarray,
) -> Attempt:
    """One bisection attempt, transcribed from the ``Bisection`` docstring (steps 1-4).

    Works on ``state`` / ``scratch`` / ``counts``, the oracle's own copies. The notation is
    the docstring's: ``c`` is the coordinate array of the DOF, ``y`` the proposed path of
    particle ``p`` (row ``s`` for slice ``s``), ``K`` the near density."""
    ctx = setup.context
    dof, energy, action, trial = ctx.dof, ctx.energy, ctx.action, ctx.trial
    assert isinstance(setup.move, pigs.Bisection)
    levels = setup.move.levels
    n_stages = levels + 1
    n_slices, n_particles = state.x.shape[:2]
    n, last = 2**levels, n_slices - 1
    translation = ctx.dof_index == 0
    c = state.x if translation else state.u
    y = scratch.x_path if translation else scratch.u_path
    cache = state.cache
    v_slice, v_new = cache.v_slice, scratch.v_new

    def count(stage: int, accepted: bool = False) -> None:
        counts[STAGES + (n_stages if accepted else 0) + stage] += 1

    def new_slice_energy(s: int, p: int) -> None:
        """dv[s], pair_rows[s] and v_new[s] for particle p moved to y[s]."""
        xp, up = (y[s], state.u[s, p]) if translation else (state.x[s, p], y[s])
        dv = energy.delta(
            state.x[s], state.u[s], s, p, xp, up, state.species, state.potential_params,
            cache, scratch.pair_out, scratch.work,
        )  # fmt: skip
        scratch.dv[s] = dv
        scratch.pair_rows[s] = scratch.pair_out
        v_new[s] = v_slice[s] + dv

    def trial_ratio(s: int, p: int) -> float:
        xp, up = (y[s], state.u[s, p]) if translation else (state.x[s, p], y[s])
        return trial.log_ratio(
            state.x[s], state.u[s], p, xp, up, state.species, state.trial_params, scratch.work
        )  # fmt: skip

    # 1. the draws p, s0 and the unchanged ends
    counts[ATTEMPTS] += 1
    p = random_index(rng, n_particles)
    s0 = random_index(rng, n_slices - n)
    s1 = s0 + n
    old = c[:, p]
    y[s0] = old[s0]
    y[s1] = old[s1]
    # (s0 moves iff s0 == 0, s1 moves iff s1 == last; written out in step 2.)
    moved_ends = ([s0] if s0 == 0 else []) + ([s1] if s1 == last else [])

    # 2. stage 0: the path ends of the segment
    prev = 0.0
    stage0_ran = bool(moved_ends)
    if stage0_ran:
        count(0)
        sig0 = scale * dof.link_sigma(p, levels)
        if s0 == 0:
            dof.sample_near(old[s1], sig0, rng, y[0])
        if s1 == last:
            dof.sample_near(y[s0], sig0, rng, y[last])

        log_a = dof.log_link(y[s0], y[s1], p, levels) - dof.log_link(old[s0], old[s1], p, levels)
        if s0 == 0:
            log_a += dof.log_near_density(old[0], y[s1], sig0)
            log_a -= dof.log_near_density(y[0], old[s1], sig0)
        if s1 == last:
            log_a += dof.log_near_density(old[last], old[s0], sig0)
            log_a -= dof.log_near_density(y[last], y[s0], sig0)
        v_new[s0], v_new[s1] = v_slice[s0], v_slice[s1]
        for s in moved_ends:
            log_a += trial_ratio(s, p)
            new_slice_energy(s, p)
        prev = action.log_ratio_coarse(v_slice, v_new, s0, s1, levels)
        log_a += prev
        if not np.log(rng.random()) < log_a:
            return Attempt(p, s0, True, 0, False)
        count(0, accepted=True)
    else:
        v_new[s0], v_new[s1] = v_slice[s0], v_slice[s1]

    # 3. stages 1..L: midpoints of segments of 2h links, h = 2**(L - l)
    for stage in range(1, levels + 1):
        count(stage)
        k = levels - stage
        h = 2**k
        sig = scale * dof.bridge_sigma(p, k)
        mids = range(s0 + h, s1, 2 * h)
        for s in mids:
            dof.sample_bridge(y[s - h], y[s + h], sig, rng, y[s])

        def free_part(z: np.ndarray, s: int, h: int = h, k: int = k) -> float:
            return (
                dof.log_link(z[s - h], z[s], p, k)
                + dof.log_link(z[s], z[s + h], p, k)
                - dof.log_link(z[s - h], z[s + h], p, k + 1)
            )

        log_a = 0.0
        for s in mids:
            log_a += free_part(y, s) - free_part(old, s)
            log_a += dof.log_bridge_density(old[s], old[s - h], old[s + h], sig)
            log_a -= dof.log_bridge_density(y[s], y[s - h], y[s + h], sig)
            new_slice_energy(s, p)
        if stage < levels:
            cur = action.log_ratio_coarse(v_slice, v_new, s0, s1, k)
            log_a += cur - prev
            prev = cur
        else:
            dlogw, ok = action.log_ratio_full(v_slice, v_new, s0, s1)
            if not ok:
                counts[NEGATIVE_WEIGHTS] += 1
                return Attempt(p, s0, stage0_ran, stage, True)
            log_a += dlogw - prev
        if not np.log(rng.random()) < log_a:
            return Attempt(p, s0, stage0_ran, stage, False)
        count(stage, accepted=True)

    # 4. every stage accepted: commit each moved slice with its own dv and pair row
    for s in [*moved_ends, *range(s0 + 1, s1)]:
        xp, up = (y[s], state.u[s, p]) if translation else (state.x[s, p], y[s])
        energy.commit(
            state.x[s], state.u[s], s, p, xp, up, state.species, state.potential_params,
            cache, scratch.dv[s], scratch.pair_rows[s], scratch.work,
        )  # fmt: skip
    counts[ACCEPTS] += 1
    return Attempt(p, s0, stage0_ran, None, False)


def assert_matches_oracle(
    setup: MoveSetup, state: MoveState, rng: np.random.Generator, o_rng: np.random.Generator
) -> None:
    """The setup's path, cache, counters and rng equal the oracle's (``state`` and
    ``o_rng`` are the oracle's copies, ``rng`` is the compiled move's)."""
    mine = setup.state
    np.testing.assert_allclose(mine.x, state.x, rtol=1e-12, atol=1e-13, err_msg="x")
    np.testing.assert_allclose(mine.u, state.u, rtol=1e-12, atol=1e-13, err_msg="u")
    for name in ("v_slice", "e_particle", "pair"):
        np.testing.assert_allclose(
            getattr(mine.cache, name), getattr(state.cache, name),
            rtol=1e-10, atol=1e-12, err_msg=name,
        )  # fmt: skip
    assert rng.bit_generator.state == o_rng.bit_generator.state, "rng streams diverged"


@pytest.mark.parametrize("kind", CONFIGS)
def test_compiled_attempts_agree_with_the_oracle(kind):
    setup = fresh(kind, seed=3)
    levels = n_stages_of(setup)
    state = copy_state(setup.state)
    scratch = allocate_scratch(setup.path.system, setup.path.grid)
    o_counts = np.zeros_like(setup.counts)
    records: list[Attempt] = []
    for i, scale in enumerate(SCALES):
        rng = make_rng(100 + i)
        o_rng = clone_rng(rng)
        for _ in range(ATTEMPTS_PER_SCALE):
            attempt(setup, rng, scale)
            records.append(oracle_attempt(setup, state, scratch, o_rng, scale, o_counts))
            assert_matches_oracle(setup, state, rng, o_rng)
            assert np.array_equal(setup.counts, o_counts)

    # The comparison must not be vacuous.
    s0s = {r.s0 for r in records}
    n = 2**levels
    last_s0 = M - 1 - n
    assert 0 in s0s and last_s0 in s0s, f"path ends not both covered: {sorted(s0s)}"
    if last_s0 >= 2:
        assert s0s & set(range(1, last_s0)), "no interior segment"
    rejected = {r.rejected_at for r in records if r.rejected_at is not None}
    assert rejected == set(range(levels + 1)), f"stages with a rejection: {sorted(rejected)}"
    accepted = sum(r.rejected_at is None for r in records)
    assert accepted >= 20, accepted  # guessed: the path evolves through many acceptances
    if last_s0 == 0:  # M - 1 == 2**L: both ends move in every attempt
        assert all(r.stage0_ran for r in records)
    else:
        assert {r.stage0_ran for r in records} == {True, False}


# ---------------------------------------------------------------------- mechanics


def snapshot(setup: MoveSetup) -> dict[str, np.ndarray]:
    cache = setup.state.cache
    return {
        "x": setup.path.x.copy(),
        "u": setup.path.u.copy(),
        "v_slice": cache.v_slice.copy(),
        "e_particle": cache.e_particle.copy(),
        "pair": cache.pair.copy(),
    }


def assert_cache_consistent(setup: MoveSetup, strategy: str) -> None:
    """The cache equals a from-scratch recomputation."""
    fresh_cache = allocate_cache(setup.path, strategy)  # type: ignore[arg-type]  # a CacheStrategy
    state = setup.state
    setup.context.energy.recompute(
        state.x, state.u, state.species, state.potential_params, fresh_cache
    )
    cache = state.cache
    np.testing.assert_allclose(cache.v_slice, fresh_cache.v_slice, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(cache.e_particle, fresh_cache.e_particle, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(cache.pair, fresh_cache.pair, rtol=1e-9, atol=1e-10)


class Peeked(NamedTuple):
    p: int
    s0: int
    before: dict[str, np.ndarray]
    after: dict[str, np.ndarray]
    accepted: bool


def run_peeking(setup: MoveSetup, kind: str, seed: int):
    """Yield one :class:`Peeked` per attempt, over all SCALES. ``p`` and ``s0`` are read
    from a copy of the rng before the attempt: they are its first two draws (step 1)."""
    n = n_links(setup)
    n_particles = setup.path.x.shape[1]
    for i, scale in enumerate(SCALES):
        rng = make_rng(seed + i)
        for _ in range(ATTEMPTS_PER_SCALE):
            twin = clone_rng(rng)
            p = random_index(twin, n_particles)
            s0 = random_index(twin, M - n)
            before = snapshot(setup)
            accepts = int(setup.counts[ACCEPTS])
            attempt(setup, rng, scale)
            yield Peeked(p, s0, before, snapshot(setup), setup.counts[ACCEPTS] == accepts + 1)


@pytest.mark.parametrize("kind", CONFIGS)
def test_reject_changes_nothing_accept_changes_the_moved_beads_only(kind):
    setup = fresh(kind, seed=4)
    translation = kind != "rotation"
    moved, other = ("x", "u") if translation else ("u", "x")
    n = n_links(setup)
    frozen_x = setup.path.x[:, 2].copy()
    n_accepted = n_rejected = n_frozen = 0
    for k, a in enumerate(run_peeking(setup, kind, seed=200), start=1):
        if not a.accepted:
            n_rejected += 1
            for name, old in a.before.items():
                assert np.array_equal(old, a.after[name]), f"attempt {k}: {name} changed"
            continue
        n_accepted += 1
        s1 = a.s0 + n
        slices = (
            set(range(a.s0 + 1, s1))
            | ({a.s0} if a.s0 == 0 else set())
            | ({s1} if s1 == M - 1 else set())
        )
        differs = np.any(a.before[moved] != a.after[moved], axis=2)
        changed = {(int(s), int(p)) for s, p in zip(*np.nonzero(differs), strict=True)}
        if translation and a.p == 2:  # lam = 0: infinitely heavy, never moves
            n_frozen += 1
            assert not changed
        else:
            assert changed == {(s, a.p) for s in slices}, f"attempt {k}: p={a.p}, s0={a.s0}"
        assert np.array_equal(a.before[other], a.after[other])
        untouched = [s for s in range(M) if s not in slices]
        assert np.array_equal(a.before["v_slice"][untouched], a.after["v_slice"][untouched])
        if k % 20 == 0:
            assert_cache_consistent(setup, strategy_of(kind))
    assert n_accepted >= 20 and n_rejected >= 20, (n_accepted, n_rejected)  # guessed
    if translation:
        assert n_frozen >= 1, "the lam = 0 particle was never selected and accepted"
        assert np.array_equal(setup.path.x[:, 2], frozen_x)
    assert_cache_consistent(setup, strategy_of(kind))


@pytest.mark.parametrize("kind", CONFIGS)
def test_counter_invariants(kind):
    setup = fresh(kind, seed=5)
    levels = n_stages_of(setup)
    n_stages = levels + 1
    expected_stage0 = 0
    n = n_links(setup)
    for a in run_peeking(setup, kind, seed=300):
        expected_stage0 += a.s0 == 0 or a.s0 + n == M - 1
    counts = setup.counts
    attempts, accepts = int(counts[ATTEMPTS]), int(counts[ACCEPTS])
    la = counts[STAGES : STAGES + n_stages]
    lacc = counts[STAGES + n_stages : STAGES + 2 * n_stages]
    assert attempts == len(SCALES) * ATTEMPTS_PER_SCALE
    assert la[0] == expected_stage0  # stage 0 counts only the attempts that ran it
    assert la[1] == attempts - (la[0] - lacc[0])
    for stage in range(1, levels):
        assert la[stage + 1] == lacc[stage]
    assert accepts == lacc[levels]
    assert np.all(lacc <= la)
    # a negative weight is an unaccepted attempt at stage L
    assert 0 <= counts[NEGATIVE_WEIGHTS] <= la[levels] - lacc[levels]
    if kind != "extrapolated":
        assert counts[NEGATIVE_WEIGHTS] == 0
    assert accepts > 0


# ---------------------------------------------------------------- free particle


def inferred_s0(before: np.ndarray, after: np.ndarray, n: int) -> int:
    """Start of the segment of an accepted attempt, from the beads that changed: the
    interior ``s0 + 1 .. s1 - 1``, plus slice 0 if ``s0 == 0`` and slice ``M - 1`` if
    ``s1 == M - 1``."""
    changed = np.nonzero(np.any(before != after, axis=(1, 2)))[0]
    last = before.shape[0] - 1
    if changed[0] == 0:
        return 0
    if changed[-1] == last:
        return last - n
    return int(changed[0]) - 1


@pytest.mark.parametrize(("levels", "n_attempts"), [(3, 3000), (1, 1500)])
def test_free_particle_accepts_every_stage(levels, n_attempts):
    """V = 0 and exact free proposals: every stage of every attempt is accepted, stage 0
    included, and runs exactly when the segment touches a path end. Runs on the
    oscillator build shared with the detailed-balance tests (M = 17) with the trap
    constant and the trial alpha set to 0: V = 0 and a trial ratio of exactly 1."""
    shared, _ = bisection_setup(levels)
    setup = reset_path(
        shared,
        ZERO_PATH,
        seed=6,
        trial_params=pigs.GaussianTrial(0.0).params,
        potential_params=pigs.HarmonicTrap(0.0).params,
    )
    assert isinstance(setup, MoveSetup)
    n = 2**levels
    n_starts = M_B - n
    rng = make_rng(7)
    starts = np.zeros(n_starts, dtype=int)
    counts = setup.counts
    for _ in range(n_attempts):
        before = setup.path.x.copy()
        row = counts.copy()
        attempt(setup, rng, 1.0)
        s0 = inferred_s0(before, setup.path.x, n)
        starts[s0] += 1
        ran0 = s0 == 0 or s0 == n_starts - 1
        step = counts - row
        assert step[ATTEMPTS] == 1 and step[ACCEPTS] == 1 and step[NEGATIVE_WEIGHTS] == 0
        la, lacc = step[STAGES : STAGES + levels + 1], step[STAGES + levels + 1 :]
        assert la[0] == lacc[0] == ran0, f"s0={s0}"
        assert np.all(la[1:] == 1) and np.all(lacc[1:] == 1)
    assert_counts_match(starts, np.full(n_starts, 1 / n_starts))
    assert_cache_consistent(setup, "particle")


# ------------------------------------------------------------------ pair strategy


def test_pair_strategy_cache_stays_consistent():
    setup = fresh("extrapolated", seed=8)
    n_accepted = 0
    for a in run_peeking(setup, "extrapolated", seed=400):
        if a.accepted:
            n_accepted += 1
            assert_cache_consistent(setup, "pair")
    assert n_accepted >= 20  # guessed
