"""RigidMove (Phase 7, step 7.3): one transformation applied to every bead of a particle.

Mechanics are tested attempt by attempt against a Python oracle that follows the docstring
of ``RigidMove`` literally (same compiled kernels, same draws, same order). Statistics are
exact references for RigidMove *alone* from a constant worldline, which it keeps constant
bit for bit, plus one integration test with SingleBead.

Constant worldline. Let ``x`` be the common value of all ``M`` slices. Every free link is
then exp(0) = 1, and the primitive action (trapezoid rule, ``M - 1`` steps of ``tau``)
gives ``exp(-tau (M - 1) V(x)) = exp(-beta V(x))``. The trial function enters at both ends,
``Psi_T(x)^2``. So the weight of a constant worldline is ``exp(-beta V(x)) Psi_T(x)^2``
with respect to the invariant measure (Lebesgue for positions, the uniform measure on the
sphere for orientations), and RigidMove, whose proposal is symmetric, must sample it.

Statistical conventions as in tests/unit/test_moves_detailed_balance.py: fixed seeds,
alpha = 1e-4, binning errors for correlated chains. The standard errors quoted in
docstrings come from a NumPy Metropolis chain for the same target with the same step
widths (written before the kernel existed); the implementer should confirm them.
"""

import math
from functools import cache
from typing import NamedTuple, cast

import numpy as np
import pytest
from numba import njit
from scipy import stats

import pigs
from helpers.harness import (
    MoveSetup,
    link_values,
    make_path,
    move_sampler,
    move_setup,
    random_configuration,
    reset_path,
    schedule_sampler,
    schedule_setup,
)
from helpers.reference import GaussianPath
from helpers.stats import DEFAULT_ALPHA, assert_hist_matches, assert_mean_close
from pigs.moves.base import (
    ACCEPTS,
    ATTEMPTS,
    NEGATIVE_WEIGHTS,
    MoveState,
    allocate_scratch,
    random_index,
)
from pigs.path import TimeGrid
from pigs.potentials.kernels import EnergyCache, allocate_cache
from pigs.system import System

M = 9
BETA = 2.0
LAM = 0.5
ROW, COL = np.triu_indices(M)


def make_rng(seed: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64DXSM(seed))


def fresh(setup: MoveSetup, *args, **kwargs) -> MoveSetup:
    """``reset_path`` for a MoveSetup (the harness types its result as a union)."""
    return cast(MoveSetup, reset_path(setup, *args, **kwargs))


# --------------------------------------------------------------------- 1. the class


def test_class_attributes():
    move = pigs.RigidMove("rotation")
    assert move.n_stages == 0
    assert move.name == "RigidMove(rotation)"
    assert pigs.RigidMove("translation").name == "RigidMove(translation)"
    assert pigs.RigidMove("translation", name="shift").name == "shift"


@pytest.mark.parametrize("n_slices", [3, 5, 9, 17, 129])
def test_steps_hint_is_number_of_particles_and_any_grid_is_valid(n_slices):
    """One attempt proposes all M beads of one particle, so N attempts cover every bead."""
    grid = TimeGrid(1.0, n_slices)
    move = pigs.RigidMove("translation")
    move.validate(grid)  # no grid constraint: must not raise
    for n_particles in (1, 3, 10):
        assert move.steps_hint(n_particles, grid) == n_particles


# ------------------------------------------------------ 2. oracle and mechanics

BOX = 4.0
CUTOFF = 1.5


@njit(nogil=True)
def cosine_lattice(x, u, p, species_p, params):
    """``params = [A, L, C, rc]``: ``-A sum_a cos(2 pi x_a / L)``, periodic in the box."""
    s = 0.0
    for a in range(x.shape[0]):
        s -= params[0] * math.cos(2.0 * math.pi * x[a] / params[1])
    return s


@njit(nogil=True)
def soft_core(dr, ui, uj, i, j, species_i, species_j, params):
    """``C (1 - r / rc)^2`` for ``r < rc``, else 0; ``params = [A, L, C, rc]``."""
    r2 = 0.0
    for a in range(dr.shape[0]):
        r2 += dr[a] * dr[a]
    r = math.sqrt(r2)
    if r >= params[3]:
        return 0.0
    w = 1.0 - r / params[3]
    return params[2] * w * w


def rough_path(system: System, rng: np.random.Generator):
    """A full path with different positions and orientations in every slice, so that every
    link is non-trivial. A particle with ``lam = 0`` keeps one position in all slices (its
    link is a delta). Under a periodic box the particles start next to the box edge."""
    translation = system.translation
    assert translation is not None
    n, d = system.n_particles, system.ndim
    x0, _ = random_configuration(system, rng)
    walk = np.cumsum(0.3 * rng.standard_normal((M, n, d)), axis=0)
    walk[:, translation.lam_array(n) == 0.0] = 0.0
    if np.any(np.isfinite(translation.boundary.box_lengths(d))):
        x0[:, 0] = np.where(np.arange(n) % 2 == 0, 0.1, BOX - 0.1)
    w = system.orientation_width
    u = rng.standard_normal((M, n, w))
    if w:
        u /= np.linalg.norm(u, axis=-1, keepdims=True)
    return x0 + walk, u


@cache
def _interacting(dof: str) -> MoveSetup:
    """3 particles in 3D (the last has ``lam = 0``), trap + dipole-dipole, trial on both
    DOFs; translation and rotation are two builds."""
    system = pigs.System(
        3, translation=pigs.Translation(3, [0.5, 0.5, 0.0]), rotation=pigs.LinearRotor(1.0)
    )
    return move_setup(
        system,
        TimeGrid(1.0, M),
        pigs.HarmonicTrap(1.0) + pigs.DipoleDipole(1.0),
        pigs.GaussianTrial(0.3) * pigs.FieldAlignedRotorTrial(0.5),
        pigs.PrimitiveAction(),
        pigs.RigidMove(dof),
        initial=rough_path,
    )


@cache
def _periodic() -> MoveSetup:
    """2 particles in a periodic 2D box (one-body lattice potential, short-range soft-core
    pair term, no trial), cache strategy "pair"."""
    system = pigs.System(2, translation=pigs.Translation(2, LAM, boundary=pigs.PeriodicBox(BOX)))
    potential = pigs.Potential(
        one_body=cosine_lattice,
        pair=soft_core,
        params=np.array([1.5, BOX, 4.0, CUTOFF]),
        cutoff=CUTOFF,
        name="lattice + soft core",
    )
    trial = pigs.ConstantTrial()
    potential.validate(system)
    trial.validate(system)
    return move_setup(
        system,
        TimeGrid(1.0, M),
        potential,
        trial,
        pigs.PrimitiveAction(),
        pigs.RigidMove("translation"),
        strategy="pair",
        initial=rough_path,
    )


@cache
def _periodic_single() -> MoveSetup:
    """The same compiled kernel on a one-particle system (no pair terms): the kernel only
    sees arrays, so building the state by hand costs no new compilation."""
    setup = _periodic()
    system = pigs.System(1, translation=pigs.Translation(2, LAM, boundary=pigs.PeriodicBox(BOX)))
    path = make_path(system, setup.path.grid, rough_path, seed=3)
    cache_ = allocate_cache(path, "pair")
    species = system.species_array()
    old = setup.state
    setup.context.energy.recompute(path.x, path.u, species, old.potential_params, cache_)
    state = MoveState(path.x, path.u, species, cache_, old.potential_params, old.trial_params)
    return setup._replace(
        path=path,
        state=state,
        scratch=allocate_scratch(system, setup.path.grid),
        counts=np.zeros_like(setup.counts),
    )


def copy_state(state: MoveState) -> MoveState:
    return state._replace(
        x=state.x.copy(), u=state.u.copy(), cache=EnergyCache(*(a.copy() for a in state.cache))
    )


def snapshot(state: MoveState) -> dict[str, np.ndarray]:
    return {
        "x": state.x.copy(),
        "u": state.u.copy(),
        "v_slice": state.cache.v_slice.copy(),
        "e_particle": state.cache.e_particle.copy(),
        "pair": state.cache.pair.copy(),
    }


def oracle_attempt(
    setup: MoveSetup,
    state: MoveState,
    scratch,
    counts: np.ndarray,
    rng: np.random.Generator,
    scale: float,
) -> None:
    """One attempt, written from the docstring of ``RigidMove`` (steps 1 to 5), calling the
    setup's compiled kernels from Python."""
    context = setup.context
    dof, energy, action, trial = context.dof, context.energy, context.action, context.trial
    translating = context.dof_index == 0
    x, u, cache = state.x, state.u, state.cache
    m, n = x.shape[0], x.shape[1]
    # 1.
    counts[ATTEMPTS] += 1
    p = random_index(rng, n)
    transform = scratch.x_transform if translating else scratch.u_transform
    dof.sample_rigid(scale, rng, transform)
    # 2.
    coords, proposal = (x, scratch.x_path) if translating else (u, scratch.u_path)
    for s in range(m):
        dof.apply_rigid(transform, coords[s, p], proposal[s])
        xp, up = (proposal[s], u[s, p]) if translating else (x[s, p], proposal[s])
        scratch.dv[s] = energy.delta(
            x[s], u[s], s, p, xp, up, state.species, state.potential_params,
            cache, scratch.pair_rows[s], scratch.work,
        )  # fmt: skip
        scratch.v_new[s] = cache.v_slice[s] + scratch.dv[s]
    # 3.
    dlogw, ok = action.log_ratio_full(cache.v_slice, scratch.v_new, 0, m - 1)
    if not ok:
        counts[NEGATIVE_WEIGHTS] += 1
        return
    # 4.
    log_a = dlogw
    for s in (0, m - 1):
        xp, up = (proposal[s], u[s, p]) if translating else (x[s, p], proposal[s])
        log_a += trial.log_ratio(
            x[s], u[s], p, xp, up, state.species, state.trial_params, scratch.work
        )  # fmt: skip
    # 5.
    if np.log(rng.random()) < log_a:
        for s in range(m):
            xp, up = (proposal[s], u[s, p]) if translating else (x[s, p], proposal[s])
            energy.commit(
                x[s], u[s], s, p, xp, up, state.species, state.potential_params,
                cache, scratch.dv[s], scratch.pair_rows[s], scratch.work,
            )  # fmt: skip
        counts[ACCEPTS] += 1


def changed_beads(old: np.ndarray, new: np.ndarray) -> set[tuple[int, int]]:
    """(slice, particle) of every bead that differs between two ``(M, N, w)`` arrays."""
    differs = np.any(old != new, axis=2)
    return {(int(s), int(p)) for s, p in zip(*np.nonzero(differs), strict=True)}


def assert_cache_matches_recompute(setup: MoveSetup) -> None:
    state = setup.state
    strategy = "pair" if state.cache.pair.size else "particle"
    fresh_cache = allocate_cache(setup.path, strategy)
    setup.context.energy.recompute(
        state.x, state.u, state.species, state.potential_params, fresh_cache
    )
    for name in ("v_slice", "e_particle", "pair"):
        np.testing.assert_allclose(
            getattr(state.cache, name), getattr(fresh_cache, name), rtol=1e-9, atol=1e-10,
            err_msg=name,
        )  # fmt: skip


class Report(NamedTuple):
    accepted: int
    rejected: int
    particles: set[int]  # particles moved by an accepted attempt
    wrapped: int  # accepted attempts in which a bead crossed the box boundary


def run_against_oracle(
    setup: MoveSetup, scale: float, n_attempts: int, seed: int, box: float | None = None
) -> Report:
    """Run the compiled kernel and the oracle side by side for ``n_attempts`` attempts
    (separate copies of the state, equal rng streams) and check, after every attempt:

    - the coordinates, the cache arrays, the counters and the rng state agree;
    - a rejected attempt changed nothing, bit for bit;
    - an accepted attempt changed every bead of one particle and nothing else, left every
      ``log_link`` of that particle unchanged, left the cache equal to a recompute, kept
      orientations unit length and (periodic) positions inside ``[0, box)``.
    """
    translating = setup.context.dof_index == 0
    moved, other = ("x", "u") if translating else ("u", "x")
    state = setup.state
    o_state = copy_state(state)
    o_scratch = allocate_scratch(setup.path.system, setup.path.grid)
    o_counts = np.zeros_like(setup.counts)
    rng, o_rng = make_rng(seed), make_rng(seed)
    links = link_values(setup.context.dof)
    m = state.x.shape[0]
    accepted = rejected = wrapped = 0
    particles: set[int] = set()
    for k in range(n_attempts):
        before = snapshot(state)
        accepts_before = int(setup.counts[ACCEPTS])
        setup.kernel(state, setup.scratch, rng, scale, setup.counts)
        oracle_attempt(setup, o_state, o_scratch, o_counts, o_rng, scale)
        after = snapshot(state)

        np.testing.assert_allclose(state.x, o_state.x, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(state.u, o_state.u, rtol=1e-12, atol=1e-14)
        for name in ("v_slice", "e_particle", "pair"):
            np.testing.assert_allclose(
                getattr(state.cache, name), getattr(o_state.cache, name),
                rtol=1e-10, atol=1e-12, err_msg=f"attempt {k}: cache {name}",
            )  # fmt: skip
        assert np.array_equal(setup.counts, o_counts), f"attempt {k}: counters"
        assert rng.bit_generator.state == o_rng.bit_generator.state, f"attempt {k}: rng state"
        assert setup.counts[ATTEMPTS] == k + 1

        if setup.counts[ACCEPTS] == accepts_before:
            rejected += 1
            for name, old in before.items():
                assert np.array_equal(old, after[name]), f"attempt {k}: rejection changed {name}"
            continue
        accepted += 1
        beads = changed_beads(before[moved], after[moved])
        ps = {p for _, p in beads}
        assert len(ps) == 1, f"attempt {k}: particles changed: {sorted(ps)}"
        (p,) = ps
        particles.add(p)
        assert beads == {(s, p) for s in range(m)}, f"attempt {k}: not every bead of p moved"
        assert np.array_equal(before[other], after[other])
        old_c, new_c = before[moved][:, p], after[moved][:, p]
        np.testing.assert_allclose(  # every link (s, s + 1), level 0
            links(np.ascontiguousarray(new_c[:-1]), np.ascontiguousarray(new_c[1:]), p, 0),
            links(np.ascontiguousarray(old_c[:-1]), np.ascontiguousarray(old_c[1:]), p, 0),
            rtol=1e-9, atol=1e-12, err_msg=f"attempt {k}: log_link changed",
        )  # fmt: skip
        assert_cache_matches_recompute(setup)
        if not translating:
            np.testing.assert_allclose(np.linalg.norm(after["u"], axis=-1), 1.0, atol=1e-12)
        if box is not None:
            assert np.all(after["x"] >= 0.0) and np.all(after["x"] < box)
            if np.any(np.abs(new_c - old_c) > 0.5 * box):
                wrapped += 1
    return Report(accepted, rejected, particles, wrapped)


def test_translation_matches_oracle():
    """The compiled translation attempt equals the oracle attempt for attempt (state,
    cache, counters, rng state), including the particle with ``lam = 0``, which only rigid
    moves can move; rejection is bit for bit and acceptance moves one whole worldline."""
    setup = fresh(_interacting("translation"), rough_path, seed=1)
    report = run_against_oracle(setup, scale=1.0, n_attempts=400, seed=11)
    # guessed: acceptance at scale 1 is between 10 % and 90 %; the thresholds are far from it.
    assert report.accepted >= 20 and report.rejected >= 20, report
    assert report.particles == {0, 1, 2}, report


def test_rotation_matches_oracle():
    """As for translation, for rotations (a large scale, so that rejections occur and
    rotations by angles near pi are included): orientations stay unit length, every
    ``log_link`` of the rotated particle is unchanged."""
    setup = fresh(_interacting("rotation"), rough_path, seed=2)
    report = run_against_oracle(setup, scale=3.0, n_attempts=400, seed=12)
    # guessed: with scale 3 the trial ratio at the ends rejects a good fraction.
    assert report.accepted >= 20 and report.rejected >= 20, report
    assert report.particles == {0, 1, 2}, report


@pytest.mark.parametrize("single", [False, True], ids=["N=2", "N=1"])
def test_periodic_translation_matches_oracle_and_wraps(single):
    """In a periodic box a rigid shift keeps positions in ``[0, L)``, leaves every
    minimum-image link unchanged (compared through ``log_link``, so a bead pair across the
    boundary stays a short link) and keeps the pair cache consistent. N = 1 has no pair
    terms. The paths start next to the box edge, so shifts cross it."""
    setup = _periodic_single() if single else _periodic()
    setup = fresh(setup, rough_path, seed=4)
    report = run_against_oracle(setup, scale=1.5, n_attempts=400, seed=13, box=BOX)
    # guessed: with scale 1.5 in a box of 4 and particles at the edge, most accepted shifts wrap.
    assert report.accepted >= 20 and report.rejected >= 20, report
    assert report.wrapped >= 5, report
    assert report.particles == set(range(1 if single else 2)), report


# ------------------------------------------------ 3. alone, from a constant worldline

K_TRAP = 1.0
ALPHA = 0.3


def zeros_start(system, rng):
    return np.zeros((1, system.ndim)), np.zeros((1, system.orientation_width))


@cache
def _oscillator():
    """1D oscillator, ``tau = beta / 8 = 0.25``, ``lam = 0.5`` (``lam tau = 0.125``)."""
    system = pigs.System(1, translation=pigs.Translation(1, LAM))
    setup = move_setup(
        system,
        TimeGrid(BETA, M),
        pigs.HarmonicTrap(K_TRAP),
        pigs.GaussianTrial(ALPHA),
        pigs.PrimitiveAction(),
        pigs.RigidMove("translation"),
        initial=zeros_start,
    )
    return setup, move_sampler(setup)


@pytest.mark.parametrize(
    ("k", "alpha", "scale", "seed"),
    [(1.0, 0.3, 1.0, 21), (2.0, 0.6, 0.8, 22)],
)
def test_worldline_position_is_gaussian(k, alpha, scale, seed):
    """From a constant worldline RigidMove keeps it constant (bit for bit) and its position
    is Gaussian with variance ``1 / (beta k + 4 alpha)``.

    Derivation: the weight of the constant worldline is
    ``exp(-beta k x^2 / 2) Psi_T(x)^2 = exp(-(beta k + 4 alpha) x^2 / 2)`` with
    ``Psi_T = exp(-alpha x^2)`` (the primitive action's trapezoid over M - 1 steps gives
    ``beta V``; the links vanish). We test ``<x>``, ``<x^2>`` and ``<x^4> = 3 var^2``.

    Effect sizes in standard errors of ``<x^2>`` (a NumPy Metropolis chain of the same
    target and width, 3e5 attempts, gives se = 0.00167 for (1.0, 0.3, 1.0) and 0.00081 for
    (2.0, 0.6, 0.8); acceptance ~0.5): the trial ratio missing at one end (precision
    ``beta k + 2 alpha`` instead of ``beta k + 4 alpha``) moves the variance from 0.3125
    to 0.3846 (43 se) and from 0.15625 to 0.1923 (44 se); missing at both ends, 0.5 (112 se)
    for the first case. A trial ratio taken at one end and applied twice moves the variance
    by about the same amount in the other direction."""
    setup, run = _oscillator()
    setup = fresh(
        setup,
        zeros_start,
        seed=seed,
        trial_params=pigs.GaussianTrial(alpha).params,
        potential_params=np.array([k]),
    )
    rng = make_rng(seed)
    run(rng, scale, 2_000, 1, setup.state)
    x = run(rng, scale, 300_000, 1, setup.state)[:, :, 0, 0]
    assert np.array_equal(x, np.repeat(x[:, :1], M, axis=1)), "worldline is not constant"
    s = x[:, 0]
    var = 1.0 / (BETA * k + 4.0 * alpha)
    assert_mean_close(np.stack([s, s**2, s**4], axis=1), [0.0, var, 3.0 * var**2], DEFAULT_ALPHA)
    assert 0.2 < setup.counts[ACCEPTS] / setup.counts[ATTEMPTS] < 0.9  # guessed: ~0.5


@pytest.mark.parametrize("scale", [0.2, 0.7])
def test_scale_is_an_absolute_width(scale):
    """With ``k = 0`` and ``alpha = 0`` every move is accepted, so the shift of each move
    is the draw itself: normal with standard deviation exactly ``scale``, the same for every
    slice. (``lam tau = 0.125``, so ``sqrt(lam tau) = 0.354`` and ``sqrt(2 lam tau) =
    0.5`` differ from 1.)

    Effect sizes (n = 2e4 independent shifts; the histogram has 41 cells): a width
    ``scale * sqrt(lam tau)`` or ``scale * sqrt(2 lam tau)`` (a scale tied to tau as in
    the legacy code) differs from the right one by a factor 2.8 or 2 in the standard
    deviation; a width ``scale^2`` by a factor 3.5 (scale 0.2) or 1.4 (scale 0.7). Any of
    them gives a chi-square of order 1e4 for 40 degrees of freedom; the variance alone
    would be 30 se (the least visible case, ``scale^2`` at scale 0.7: 0.49 vs 0.7)."""
    setup, run = _oscillator()
    setup = fresh(
        setup,
        zeros_start,
        seed=31,
        trial_params=pigs.GaussianTrial(0.0).params,
        potential_params=np.array([0.0]),
    )
    n = 20_000
    x = run(make_rng(31), scale, n, 1, setup.state)[:, :, 0, 0]
    assert setup.counts[ACCEPTS] == setup.counts[ATTEMPTS] == n
    shifts = np.diff(np.concatenate([np.zeros((1, M)), x]), axis=0)
    assert np.array_equal(shifts, np.repeat(shifts[:, :1], M, axis=1)), "slices shifted differently"
    edges = scale * np.linspace(-4.0, 4.0, 41)
    assert_hist_matches(shifts[:, 0], stats.norm(0.0, scale), edges, DEFAULT_ALPHA / 2)


# ------------------------------------------------------------------- 4. the rotor

E_FIELD = 1.0
A_TRIAL = 0.5
KAPPA = BETA * E_FIELD + 2.0 * A_TRIAL


@cache
def _rotor():
    """One free-standing rotor in a field with a field-aligned trial."""
    system = pigs.System(1, rotation=pigs.LinearRotor(1.0))

    def pole(system, rng):
        return np.zeros((1, system.ndim)), np.array([[0.0, 0.0, 1.0]])

    setup = move_setup(
        system,
        TimeGrid(BETA, M),
        pigs.ExternalField(E_FIELD),
        pigs.FieldAlignedRotorTrial(A_TRIAL),
        pigs.PrimitiveAction(),
        pigs.RigidMove("rotation"),
        initial=pole,
    )
    return setup, move_sampler(setup), pole


def cos_cdf(c):
    """CDF of ``cos theta`` with density ``kappa e^(kappa c) / (2 sinh kappa)`` on [-1, 1],
    written so that it is exactly 0 at -1 and exactly 1 at +1."""
    c = np.asarray(c, dtype=float)
    return (np.exp(KAPPA * (c - 1.0)) - np.exp(-2.0 * KAPPA)) / (1.0 - np.exp(-2.0 * KAPPA))


def test_rotor_worldline_cos_theta_distribution():
    """From a constant worldline the rotor stays constant (bit for bit, unit length) and
    ``cos theta`` (polar angle from the field axis) has density
    ``kappa e^(kappa c) / (2 sinh kappa)`` on [-1, 1], ``kappa = beta E + 2 a = 3``.

    Derivation: the weight of the constant worldline is ``exp(beta E cos theta) *
    exp(2 a cos theta)`` (``V = -E cos theta``, ``ln Psi_T = a cos theta`` at both ends); the
    invariant measure on the sphere makes ``cos theta`` uniform on [-1, 1], so the density
    of ``c`` is proportional to ``exp(kappa c)``. Scale 3 gives rotations by angles up to
    pi.

    Effect sizes (20 bins of ``c``, 4e4 samples, chi-square with 20 degrees of freedom,
    5 % point 31; one sample per 20 attempts, which a NumPy chain of the same target
    shows to be uncorrelated): the trial ratio missing at one end (kappa = 2.5) gives a
    non-centrality of 1350, missing at both (kappa = 2) 7700, applied twice (kappa = 3.5)
    780. The same bugs shift ``<c>`` by -0.058, -0.134 and +0.044, i.e. 36, 84 and 28
    standard errors of 0.0016."""
    setup, run, pole = _rotor()
    setup = fresh(setup, pole, seed=41)
    rng = make_rng(41)
    run(rng, 3.0, 200, 10, setup.state)
    u = run(rng, 3.0, 40_000, 20, setup.state)[:, :, 0, :]  # measured: 20 attempts decorrelate
    assert np.array_equal(u, np.repeat(u[:, :1], M, axis=1)), "worldline is not constant"
    np.testing.assert_allclose(np.linalg.norm(u, axis=-1), 1.0, atol=1e-9)
    assert_hist_matches(u[:, 0, 2], cos_cdf, np.linspace(-1.0, 1.0, 21), DEFAULT_ALPHA)


def test_rotor_worldline_moments_at_small_scale():
    """At a small scale (0.5) the chain is still exact: ``<c> = coth(kappa) - 1/kappa =
    0.6716`` and ``<c^2> = 1 + 2/kappa^2 - 2 coth(kappa) / kappa = 0.5522``, and by symmetry
    about the field axis ``<u_x> = <u_y> = 0``.

    Effect sizes: the trial ratio missing at one end shifts ``<c>`` by -0.058 and ``<c^2>``
    by -0.043; with a NumPy chain at scale 3 the standard error of ``<c>`` is 0.0016 per
    4e4 independent samples, here 1e5 correlated samples (measured: tau_int about 2.5
    samples of 5 attempts, se 0.0022), so about 26 standard errors. A rotation axis
    restricted to a plane would break the ``u_x``, ``u_y`` symmetry (``<u_x>`` stays 0 only
    when the axis is uniform) and shows in ``<c^2>``."""
    setup, run, pole = _rotor()
    setup = fresh(setup, pole, seed=42)
    rng = make_rng(42)
    run(rng, 0.5, 200, 10, setup.state)
    u = run(rng, 0.5, 100_000, 5, setup.state)[:, 0, 0, :]
    coth = 1.0 / math.tanh(KAPPA)
    mean_c = coth - 1.0 / KAPPA
    mean_c2 = 1.0 + 2.0 / KAPPA**2 - 2.0 * coth / KAPPA
    cols = np.stack([u[:, 2], u[:, 2] ** 2, u[:, 0], u[:, 1]], axis=1)
    assert_mean_close(cols, [mean_c, mean_c2, 0.0, 0.0], DEFAULT_ALPHA)


# ------------------------------------------------------ 5. with SingleBead


def test_rigid_with_single_bead_reproduces_gaussian_path():
    """{RigidMove, SingleBead} (weights 1:2, the oscillator of the SingleBead tests with a
    non-optimal trial, alpha = 0.3) reproduces every bead mean, variance and pair
    covariance of ``GaussianPath``. SingleBead alone is exact (tests/unit/
    test_moves_detailed_balance.py), so a rigid move that does not leave the path
    distribution invariant is exposed by the mixture.

    Effect size: not available in closed form (a mixture of a correct and a wrong kernel
    has no simple stationary distribution). Measured with a prototype kernel written for
    this review (not committed): with the trial ratio at slice M - 1 dropped from the rigid
    move, this test fails at alpha = 1e-4, but by how many standard errors was not
    recorded; the single-kernel effects are in ``test_worldline_position_is_gaussian``."""
    system = pigs.System(1, translation=pigs.Translation(1, LAM))
    schedule = pigs.MoveSchedule(
        [
            (pigs.RigidMove("translation", scale=0.6), 1.0),
            (pigs.SingleBead("translation"), 2.0),
        ]
    )
    setup = schedule_setup(
        system,
        TimeGrid(BETA, M),
        pigs.HarmonicTrap(K_TRAP),
        pigs.GaussianTrial(ALPHA),
        pigs.PrimitiveAction(),
        schedule,
        initial=zeros_start,
    )
    run = schedule_sampler(setup, "translation")
    rng = make_rng(51)
    run(rng, 3_000, 9)
    x = run(rng, 100_000, 9)[:, :, 0, 0]  # guessed: 100000 samples, tau_int ~ 30 samples
    cov = GaussianPath(BETA, M, lam=LAM, k=K_TRAP, trial_alpha=ALPHA).covariance[:, 0, :, 0]
    assert_mean_close(x, 0.0, DEFAULT_ALPHA / 2)
    assert_mean_close(x[:, ROW] * x[:, COL], cov[ROW, COL], DEFAULT_ALPHA / 2)
    assert np.all(setup.counts[:, ATTEMPTS] > 0)
