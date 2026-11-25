"""Tests for pigs.potentials.kernels: energy kernels, cache strategies, commit and drift.

Every test that exercises the kernels runs on two backends through the ``backend`` fixture:
the Numba ``EnergyKernels`` and the C++ ``Energy`` cache (``pigs._core.testing.Energy``)
built from the Numba-exported plugin (``pigs._plugins.energy_plugin``), behind the same call
signatures (``tests/helpers/harness.CppEnergyKernels``; see its docstring for the binding
API). The C++ backend ignores the ``params``/``work``/``cache`` arguments. Tests of the
plugins themselves are in ``test_energy_plugins.py``.

The tests are deterministic (fixed seeds, exact agreement with a brute-force reference).
The reference potential is written twice: as ``@njit`` functions for the kernels and as
plain NumPy below, so a mistake in the kernels cannot hide in a shared helper. It depends
on the species, on the indices ``i`` and ``j`` (to check they are passed correctly) and,
when present, on the orientations.
"""

import math

import numpy as np
import pytest
from numba import njit

from helpers.harness import BACKENDS, CppEnergyKernels, energy_setup, no_new_compilation
from pigs.boundary import OpenBoundary, PeriodicBox
from pigs.dof import LinearRotor, Translation
from pigs.path import TimeGrid
from pigs.potentials.base import CustomPotential, Potential
from pigs.potentials.kernels import (
    CacheStrategy,
    allocate_cache,
    drift_exceeds,
    make_energy_kernels,
)
from pigs.system import System

STRATEGIES: list[CacheStrategy] = ["none", "particle", "pair"]
GRID = TimeGrid(1.0, 5)


@pytest.fixture(params=BACKENDS)
def backend(request: pytest.FixtureRequest) -> str:
    return request.param


# ------------------------------------------------------------- the potential under test


@njit(nogil=True)
def one_body(x, u, p, species_p, params):  # compiled test kernel
    k, _, h = params
    e = 0.01 * p
    for a in range(x.shape[0]):
        e += 0.5 * k[species_p] * x[a] * x[a]
    if u.shape[0] > 0:
        e -= h[species_p] * u[2]
    return e


@njit(nogil=True)
def pair(dr, ui, uj, i, j, species_i, species_j, params):  # compiled test kernel
    _, g, _ = params
    r_sq = 0.0
    for a in range(dr.shape[0]):
        r_sq += dr[a] * dr[a]
    e = g[species_i, species_j] * math.exp(-r_sq) + 0.05 * (i + j)
    if ui.shape[0] > 0:
        e += 0.3 * (ui[0] * uj[0] + ui[1] * uj[1] + ui[2] * uj[2]) * math.exp(-0.5 * r_sq)
    return e


def make_params(scale: float = 1.0) -> tuple:
    """Species-dependent parameters ``(k (2,), g (2, 2) symmetric, h (2,))``."""
    k = scale * np.array([1.0, 2.5])
    g = scale * np.array([[0.7, -0.4], [-0.4, 1.3]])
    h = scale * np.array([0.5, -0.8])
    return k, g, h


def ref_one(x, u, p, species_p, params):
    k, _, h = params
    e = 0.01 * p + 0.5 * k[species_p] * np.sum(x**2)
    return e - h[species_p] * u[2] if u.size else e


def ref_pair(dr, ui, uj, i, j, species_i, species_j, params, cutoff):
    _, g, _ = params
    r_sq = dr @ dr
    if r_sq > cutoff**2:
        return 0.0
    e = g[species_i, species_j] * math.exp(-r_sq) + 0.05 * (i + j)
    return e + 0.3 * (ui @ uj) * math.exp(-0.5 * r_sq) if ui.size else e


def ref_slice(system, x_s, u_s, params, cutoff=math.inf, *, one=True, pair_=True):
    """Brute-force ``(V_one (N,), pair (N, N), species)`` of one slice."""
    n = system.n_particles
    species = system.species_array()
    boundary = system.translation.boundary if system.translation else OpenBoundary()
    v_one = np.zeros(n)
    pairs = np.zeros((n, n))
    for i in range(n):
        if one:
            v_one[i] = ref_one(x_s[i], u_s[i], i, species[i], params)
        for j in range(i):
            if pair_:
                dr = boundary.displacement(x_s[i], x_s[j]) if system.ndim else x_s[i]
                v = ref_pair(dr, u_s[i], u_s[j], i, j, species[i], species[j], params, cutoff)
                pairs[i, j] = pairs[j, i] = v
    return v_one, pairs


def ref_particle(system, x_s, u_s, p, xp, up, params, cutoff=math.inf):
    """Brute-force ``(energy, partner terms (N,))`` of particle ``p`` placed at ``(xp, up)``."""
    x2, u2 = x_s.copy(), u_s.copy()
    x2[p], u2[p] = xp, up
    v_one, pairs = ref_slice(system, x2, u2, params, cutoff)
    return v_one[p] + pairs[p].sum(), pairs[p]


# -------------------------------------------------------------------------- systems


def make_system(kind: str, n: int) -> System:
    species = np.arange(n) % 2
    if kind == "open":
        return System(n, Translation(3, 0.5, OpenBoundary()), LinearRotor(1.0), species=species)
    if kind == "periodic":
        box = PeriodicBox([4.0, 5.0])
        return System(n, Translation(2, 0.5, box), LinearRotor(1.0), species=species)
    if kind == "no-rotation":
        return System(n, Translation(2, 0.5, PeriodicBox([4.0, 5.0])), species=species)
    assert kind == "no-translation"
    return System(n, rotation=LinearRotor(1.0), species=species)


KINDS = ["open", "periodic", "no-rotation", "no-translation"]


def random_moves(system: System, rng: np.random.Generator, count: int):
    """``count`` random single-particle proposals ``(xs (K, d), us (K, 3 or 0))``."""
    d = system.ndim
    xs = rng.standard_normal((count, d))
    if system.translation is not None and isinstance(system.translation.boundary, PeriodicBox):
        lengths = system.translation.boundary.box_lengths(d)
        xs = rng.uniform(0.0, 1.0, (count, d)) * lengths
    us = rng.standard_normal((count, system.orientation_width))
    if system.orientation_width:
        us /= np.linalg.norm(us, axis=1, keepdims=True)
    return xs, us


_COMPILED: dict = {}


_REPLAYS: dict = {}


def replay_for(kernels):
    """The replay loop of ``kernels``, compiled once per kernel set."""
    if id(kernels) not in _REPLAYS:
        _REPLAYS[id(kernels)] = kernels, make_replay(kernels)  # keeps kernels (the id) alive
    return _REPLAYS[id(kernels)][1]


def setup(
    kind,
    n,
    strategy: CacheStrategy = "particle",
    *,
    cutoff=math.inf,
    seed=0,
    backend="numba",
):
    """``(system, potential, EnergySetup)`` for the reference potential. The kernels are
    stateless (all mutable state lives in the returned ``EnergySetup``), so they are compiled
    once per ``(kind, strategy, cutoff)`` (the C++ plugin once per ``(kind, cutoff)``, as it
    does not depend on the strategy), which keeps the suite fast."""
    system = make_system(kind, n)
    key = backend, kind, "-" if backend == "cpp" else strategy, cutoff
    if key not in _COMPILED:
        potential = Potential(one_body, pair, make_params(), cutoff=cutoff)
        st = energy_setup(system, GRID, potential, strategy, backend=backend)
        _COMPILED[key] = potential, st.kernels
    potential, kernels = _COMPILED[key]
    return (
        system,
        potential,
        energy_setup(system, GRID, potential, strategy, seed=seed, kernels=kernels),
    )


# ----------------------------------------------------------------- energies


@pytest.mark.parametrize("cutoff", [math.inf, 1.5])
@pytest.mark.parametrize("n", [1, 2, 5])
@pytest.mark.parametrize("kind", KINDS)
def test_particle_energy_matches_brute_force(kind, n, cutoff, backend):
    """particle_energy equals the brute-force one-body plus pair sum; pair_out[j] holds each
    partner's term and pair_out[p] is left untouched. Covers open and periodic boundaries,
    species-dependent params, N = 1 (no pairs), N = 2, an absent translation or rotation
    (zero-width x or u) and pairs beyond a cutoff."""
    system, potential, st = setup(kind, n, cutoff=cutoff, backend=backend)
    params = potential.params
    x_before, u_before = st.path.x.copy(), st.path.u.copy()
    rng = np.random.default_rng(1)
    xs, us = random_moves(system, rng, 20)
    for k in range(20):
        s, p = rng.integers(GRID.n_slices), rng.integers(n)
        x_s, u_s = st.path.x[s], st.path.u[s]
        pair_out = np.full(n, np.nan)
        e = st.kernels.particle_energy(
            x_s, u_s, p, xs[k], us[k], st.species, params, pair_out, st.work
        )
        e_ref, terms = ref_particle(system, x_s, u_s, p, xs[k], us[k], params, cutoff)
        assert e == pytest.approx(e_ref, abs=1e-12)
        assert np.isnan(pair_out[p])
        others = np.arange(n) != p
        np.testing.assert_allclose(pair_out[others], terms[others], atol=1e-12)
    np.testing.assert_array_equal(st.path.x, x_before)  # the path is not modified
    np.testing.assert_array_equal(st.path.u, u_before)


@pytest.mark.parametrize("cutoff", [math.inf, 1.5])
@pytest.mark.parametrize("n", [1, 2, 5])
@pytest.mark.parametrize("kind", KINDS)
def test_slice_energy_matches_brute_force(kind, n, cutoff, backend):
    """slice_energy counts each pair once and fills e_out with the per-particle energies, so
    sum(e_out) = V_one + 2 V_pair."""
    system, potential, st = setup(kind, n, cutoff=cutoff, backend=backend)
    params = potential.params
    for s in range(GRID.n_slices):
        x_s, u_s = st.path.x[s], st.path.u[s]
        e_out = np.full(n, np.nan)
        v = st.kernels.slice_energy(x_s, u_s, st.species, params, e_out, st.work)
        v_one, pairs = ref_slice(system, x_s, u_s, params, cutoff)
        assert v == pytest.approx(v_one.sum() + pairs.sum() / 2, abs=1e-12)
        np.testing.assert_allclose(e_out, v_one + pairs.sum(axis=1), atol=1e-12)
        assert e_out.sum() == pytest.approx(v_one.sum() + pairs.sum(), abs=1e-12)


def test_pair_beyond_cutoff_contributes_nothing(backend):
    """Two particles farther apart than the cutoff do not interact; closer ones do."""
    system = System(2, Translation(1, 0.5, OpenBoundary()), species=[0, 0])
    potential = Potential(pair=pair, params=make_params(), cutoff=1.0)
    st = energy_setup(system, GRID, potential, backend=backend)
    x_s, u_s = np.array([[0.0], [0.5]]), np.zeros((2, 0))
    pair_out = np.full(2, np.nan)
    args = (x_s, u_s, 0, x_s[0], u_s[0], st.species, potential.params, pair_out, st.work)
    assert st.kernels.particle_energy(*args) == pytest.approx(
        pair(np.array([-0.5]), u_s[0], u_s[1], 0, 1, 0, 0, make_params())
    )
    x_s[1, 0] = 1.5
    assert st.kernels.particle_energy(*args) == 0.0
    assert pair_out[1] == 0.0


@pytest.mark.parametrize("kind", ["open", "periodic"])
@pytest.mark.parametrize("which", ["one_body", "pair", "neither"])
def test_potentials_without_a_term(kind, which, backend):
    """One-body-only, pair-only and empty potentials: V matches the reference."""
    system = make_system(kind, 4)
    params = make_params()
    potential = Potential(
        one_body if which == "one_body" else None,
        pair if which == "pair" else None,
        params,
    )
    st = energy_setup(system, GRID, potential, backend=backend)
    for s in range(GRID.n_slices):
        v_one, pairs = ref_slice(
            system,
            st.path.x[s],
            st.path.u[s],
            params,
            one=which == "one_body",
            pair_=which == "pair",
        )
        assert st.cache.v_slice[s] == pytest.approx(v_one.sum() + pairs.sum() / 2, abs=1e-12)


# ------------------------------------------------------- strategies and commit


def make_replay(kernels):
    """A compiled loop over proposals: ``delta`` each, ``commit`` those flagged accepted."""
    delta, commit = kernels.delta, kernels.commit

    @njit(nogil=True)
    def replay(
        st_x, st_u, species, params, cache, pair_out, work, ss, ps, xs, us, accept, dvs
    ):  # compiled test loop
        for k in range(ss.shape[0]):
            s, p = ss[k], ps[k]
            dv = delta(st_x[s], st_u[s], s, p, xs[k], us[k], species, params, cache, pair_out, work)
            dvs[k] = dv
            if accept[k]:
                commit(
                    st_x[s], st_u[s], s, p, xs[k], us[k], species, params, cache, dv, pair_out, work
                )

    return replay


def run_moves(system, st, params, count, *, accept_prob, seed):
    """Replay ``count`` random proposals; return the ΔV of each."""
    rng = np.random.default_rng(seed)
    n = system.n_particles
    ss = rng.integers(GRID.n_slices, size=count)
    ps = rng.integers(n, size=count)
    xs, us = random_moves(system, rng, count)
    if system.translation is not None:
        xs = system.translation.boundary.wrapped(xs)
    accept = rng.uniform(size=count) < accept_prob
    dvs = np.empty(count)
    if isinstance(st.kernels, CppEnergyKernels):  # a Python loop over the C++ calls
        for k in range(count):
            s, p = ss[k], ps[k]
            x_s, u_s = st.path.x[s], st.path.u[s]
            args = (x_s, u_s, s, p, xs[k], us[k], st.species)
            dvs[k] = st.kernels.delta(*args, params, st.cache, st.pair_out, st.work)
            if accept[k]:
                st.kernels.commit(*args, params, st.cache, dvs[k], st.pair_out, st.work)
        return dvs
    replay = replay_for(st.kernels)
    replay(
        st.path.x, st.path.u, st.species, params, st.cache, st.pair_out, st.work,
        ss, ps, xs, us, accept, dvs,
    )  # fmt: skip
    return dvs


def assert_cache_matches_brute_force(system, st, params, cutoff):
    for s in range(GRID.n_slices):
        v_one, pairs = ref_slice(system, st.path.x[s], st.path.u[s], params, cutoff)
        assert st.cache.v_slice[s] == pytest.approx(v_one.sum() + pairs.sum() / 2, abs=1e-9)
        if st.cache.e_particle.any():  # "none" leaves it at its initial zeros
            np.testing.assert_allclose(st.cache.e_particle[s], v_one + pairs.sum(axis=1), atol=1e-9)
        if st.cache.pair.size:
            np.testing.assert_allclose(st.cache.pair[s], pairs, atol=1e-9)


@pytest.mark.parametrize("kind", ["periodic", "open"])
def test_cache_strategies_agree(kind, backend):
    """After 10^4 random accepted and rejected single-particle updates, "none", "particle" and
    "pair" give identical ΔV sequences (to 1e-12) and identical caches and paths, and all
    match a brute-force evaluation of the final path."""
    cutoff = 1.5
    results = {}
    for strategy in STRATEGIES:
        system, potential, st = setup(kind, 6, strategy, cutoff=cutoff, seed=3, backend=backend)
        dvs = run_moves(system, st, potential.params, 10_000, accept_prob=0.5, seed=4)
        results[strategy] = (dvs, st)
        assert_cache_matches_brute_force(system, st, potential.params, cutoff)
    dv_none, st_none = results["none"]
    assert np.abs(dv_none).max() > 0.1  # the moves are not trivial
    for strategy in ("particle", "pair"):
        dvs, st = results[strategy]
        np.testing.assert_allclose(dvs, dv_none, atol=1e-12, rtol=0)
        np.testing.assert_allclose(st.cache.v_slice, st_none.cache.v_slice, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(st.path.x, st_none.path.x)
        np.testing.assert_array_equal(st.path.u, st_none.path.u)
    np.testing.assert_allclose(
        results["pair"][1].cache.e_particle,
        results["particle"][1].cache.e_particle,
        atol=1e-12,
        rtol=0,
    )
    assert not st_none.cache.e_particle.any()  # "none" never writes e_particle
    pair_cache = results["pair"][1].cache.pair
    np.testing.assert_array_equal(pair_cache, pair_cache.transpose(0, 2, 1))
    assert not np.diagonal(pair_cache, axis1=1, axis2=2).any()


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_commit_keeps_cache_consistent(strategy, backend):
    """After 10^5 commits, recompute() reports a drift below 1e-10."""
    system, potential, st = setup("periodic", 8, strategy, seed=5, backend=backend)
    run_moves(system, st, potential.params, 100_000, accept_prob=1.0, seed=6)
    drift = st.kernels.recompute(st.path.x, st.path.u, st.species, potential.params, st.cache)
    assert drift < 1e-10


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_recompute_detects_and_repairs_corruption(strategy, backend):
    """Positive control: a perturbed cache entry is reported as drift and fixed."""
    _, potential, st = setup("open", 4, strategy, backend=backend)
    st.cache.v_slice[2] += 1e-3
    drift = st.kernels.recompute(st.path.x, st.path.u, st.species, potential.params, st.cache)
    assert drift == pytest.approx(1e-3, rel=1e-6)
    again = st.kernels.recompute(st.path.x, st.path.u, st.species, potential.params, st.cache)
    assert again == 0.0
    if strategy != "none":
        st.cache.e_particle[1, 3] -= 2e-3
        drift = st.kernels.recompute(st.path.x, st.path.u, st.species, potential.params, st.cache)
        assert drift == pytest.approx(2e-3, rel=1e-6)
    if strategy == "pair":
        st.cache.pair[0, 1, 2] += 4e-3
        drift = st.kernels.recompute(st.path.x, st.path.u, st.species, potential.params, st.cache)
        assert drift == pytest.approx(4e-3, rel=1e-6)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_delta_changes_neither_cache_nor_path(strategy, backend):
    system, potential, st = setup("periodic", 4, strategy, backend=backend)
    x0, u0 = st.path.x.copy(), st.path.u.copy()
    caches = [a.copy() for a in st.cache]
    xs, us = random_moves(system, np.random.default_rng(0), 1)
    st.kernels.delta(
        st.path.x[1], st.path.u[1], 1, 2, xs[0], us[0], st.species, potential.params,
        st.cache, st.pair_out, st.work,
    )  # fmt: skip
    np.testing.assert_array_equal(st.path.x, x0)
    np.testing.assert_array_equal(st.path.u, u0)
    for after, before in zip(st.cache, caches, strict=True):
        np.testing.assert_array_equal(after, before)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_commit_with_aliased_proposal(strategy, backend):
    """commit accepts xp, up that alias x_s[p], u_s[p] (a move written in place)."""
    system, potential, st = setup("periodic", 3, strategy, backend=backend)
    x_s, u_s = st.path.x[0], st.path.u[0]
    x_s[1], u_s[1] = random_moves(system, np.random.default_rng(1), 1)[0][0], u_s[0]
    x_before = x_s.copy()
    st.kernels.commit(
        x_s, u_s, 0, 1, x_s[1], u_s[1], st.species, potential.params, st.cache, 0.0,
        st.pair_out, st.work,
    )  # fmt: skip
    np.testing.assert_array_equal(x_s, x_before)


def test_drift_tolerance_handles_zero_energy():
    """drift_exceeds uses absolute plus relative tolerance, so V = 0 does not give NaN."""
    assert not drift_exceeds(0.0, 0.0)
    assert not drift_exceeds(0.0, 1e-12)
    assert drift_exceeds(0.0, 1e-9)
    assert drift_exceeds(1.0, 1.0 + 1e-6)
    assert not drift_exceeds(1.0, 1.0 + 1e-9)
    assert not drift_exceeds(1e6, 1e6 + 1e-3)  # relative: 1e-9
    assert drift_exceeds(1.0, math.nan)
    assert drift_exceeds(1.0, 1.1, rtol=1e-2) is True
    assert drift_exceeds(1.0, 1.1, rtol=0.2) is False


# ------------------------------------------------------------------------- cost check


@njit(nogil=True)
def counting_pair(dr, ui, uj, i, j, species_i, species_j, params):  # compiled test kernel
    params[0] += 1.0  # params is a runtime array, so the kernel may write to it
    return 0.5 * dr[0] * dr[0]


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_pair_call_counts(strategy, backend):
    """With "particle", a proposal costs N - 1 pair calls and an accepted one 2(N - 1); "pair"
    pays N - 1 either way and "none" 2(N - 1) either way."""
    counter = np.zeros(1)
    potential = Potential(pair=counting_pair, params=counter)
    kernels = None
    for n in (1, 2, 5, 17):
        delta_calls, commit_calls = {  # (calls in delta, extra calls in commit)
            "none": (2 * (n - 1), 0),
            "particle": (n - 1, n - 1),
            "pair": (n - 1, 0),
        }[strategy]
        system = System(n, Translation(1, 0.5, OpenBoundary()))
        st = energy_setup(system, GRID, potential, strategy, kernels=kernels, backend=backend)
        kernels = st.kernels
        counter[0] = 0.0
        x_s, u_s = st.path.x[2], st.path.u[2]
        xp, up = np.array([0.3]), np.empty(0)
        args = (x_s, u_s, 2, 0, xp, up, st.species, counter, st.cache)
        dv = st.kernels.delta(*args, st.pair_out, st.work)
        assert counter[0] == delta_calls, n
        st.kernels.commit(*args, dv, st.pair_out, st.work)
        assert counter[0] == delta_calls + commit_calls, n
        counter[0] = 0.0
        st.kernels.slice_energy(x_s, u_s, st.species, counter, st.pair_out, st.work)
        assert counter[0] == n * (n - 1) // 2


# ------------------------------------------------------------------ allocation and size


def test_pair_cache_refuses_to_exceed_memory_limit():
    system = make_system("open", 10)
    path = energy_setup(system, GRID, Potential()).path
    size = GRID.n_slices * 10 * 10 * 8
    cache = allocate_cache(path, "pair", max_pair_cache_bytes=size)  # exactly at the limit
    assert cache.pair.shape == (GRID.n_slices, 10, 10)
    with pytest.raises(ValueError, match=rf"{size} bytes.*max_pair_cache_bytes={size - 1}"):
        allocate_cache(path, "pair", max_pair_cache_bytes=size - 1)


@pytest.mark.parametrize("strategy", ["none", "particle"])
def test_other_strategies_ignore_the_pair_limit(strategy):
    path = energy_setup(make_system("open", 4), GRID, Potential()).path
    cache = allocate_cache(path, strategy, max_pair_cache_bytes=0)
    assert cache.pair.shape == (0, 0, 0)
    assert cache.v_slice is path.v_slice
    assert cache.e_particle is path.e_particle


def test_unknown_strategy_is_rejected():
    system = make_system("open", 2)
    path = energy_setup(system, GRID, Potential()).path
    with pytest.raises(ValueError, match="strategy"):
        allocate_cache(path, "everything")  # type: ignore[arg-type]  # the point of the test
    with pytest.raises(ValueError, match="strategy"):
        make_energy_kernels(Potential(), OpenBoundary().build_kernels(1), "all")  # type: ignore[arg-type]  # as above


# ------------------------------------------------------------- custom potentials, params


@njit(nogil=True)
def custom_particle_energy(x_s, u_s, p, xp, up, species, params, pair_out):  # compiled test kernel
    e = one_body(xp, up, p, species[p], params)
    for j in range(x_s.shape[0]):
        if j != p:
            v = pair(xp - x_s[j], up, u_s[j], p, j, species[p], species[j], params)
            pair_out[j] = v
            e += v
    return e


@njit(nogil=True)
def custom_slice_energy(x_s, u_s, species, params, e_out):  # compiled test kernel
    n = x_s.shape[0]
    total = 0.0
    for p in range(n):
        e_out[p] = one_body(x_s[p], u_s[p], p, species[p], params)
        total += e_out[p]
    for i in range(n):
        for j in range(i):
            v = pair(x_s[i] - x_s[j], u_s[i], u_s[j], i, j, species[i], species[j], params)
            e_out[i] += v
            e_out[j] += v
            total += v
    return total


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_custom_potential_runs_through_every_strategy(strategy, backend):
    """A CustomPotential equal to the Potential gives the same ΔV sequence and cache."""
    system, reference, st_ref = setup("open", 5, strategy, seed=7, backend=backend)
    params = reference.params
    custom = CustomPotential(custom_particle_energy, custom_slice_energy, params)
    runs = []
    for st in (energy_setup(system, GRID, custom, strategy, seed=7, backend=backend), st_ref):
        dvs = run_moves(system, st, params, 2_000, accept_prob=0.5, seed=8)
        runs.append((dvs, st))
    np.testing.assert_allclose(runs[0][0], runs[1][0], atol=1e-12, rtol=0)
    for a, b in zip(runs[0][1].cache, runs[1][1].cache, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)
    assert_cache_matches_brute_force(system, runs[0][1], params, math.inf)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_changing_params_does_not_recompile(strategy):
    """params is a runtime argument: new values (same types) reuse the compiled kernels.
    (Numba backend only; the C++ plugins read their params live: test_energy_plugins.py.)"""
    system, potential, st = setup("periodic", 4, strategy)
    xs, us = random_moves(system, np.random.default_rng(2), 1)

    def call(params):
        st.kernels.recompute(st.path.x, st.path.u, st.species, params, st.cache)
        e = st.kernels.particle_energy(
            st.path.x[1], st.path.u[1], 0, xs[0], us[0], st.species, params, st.pair_out, st.work
        )
        dv = st.kernels.delta(
            st.path.x[1], st.path.u[1], 1, 0, xs[0], us[0], st.species, params,
            st.cache, st.pair_out, st.work,
        )  # fmt: skip
        st.kernels.commit(
            st.path.x[1], st.path.u[1], 1, 0, xs[0], us[0], st.species,
            params, st.cache, dv, st.pair_out, st.work,
        )  # fmt: skip
        return e

    first = call(potential.params)
    with no_new_compilation(*st.kernels, potential.one_body, potential.pair):
        second = call(make_params(2.0))
    expected, _ = ref_particle(
        system, st.path.x[1], st.path.u[1], 0, xs[0], us[0], make_params(2.0)
    )
    assert second == pytest.approx(expected, abs=1e-12)
    assert second != pytest.approx(first)


# ------------------------------------------------------------ sums, many-body potentials


@njit(nogil=True)
def trap(x, u, p, species_p, params):  # compiled test kernel: harmonic trap, no pair
    e = 0.0
    for a in range(x.shape[0]):
        e += 0.5 * params[0] * x[a] * x[a]
    return e


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_sum_of_potentials_matches_the_combined_potential(strategy, backend):
    """``pair-only + one-body-only`` equals the reference potential with both terms: same
    ΔV sequence and caches."""
    system = make_system("periodic", 5)
    params = make_params()
    pair_only = Potential(pair=pair, params=params)
    one_only = Potential(one_body=one_body, params=params)
    both = pair_only + one_only
    runs = []
    for pot in (both, Potential(one_body, pair, params)):
        st = energy_setup(system, GRID, pot, strategy, seed=11, backend=backend)
        runs.append((run_moves(system, st, pot.params, 1_000, accept_prob=0.5, seed=12), st))
    np.testing.assert_allclose(runs[0][0], runs[1][0], atol=1e-12, rtol=0)
    for a, b in zip(runs[0][1].cache, runs[1][1].cache, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)
    assert_cache_matches_brute_force(system, runs[0][1], params, math.inf)


def three_body_particle_energy(x_s, u_s, p, xp, up, species, params, pair_out):  # compiled below
    # many-body: the energy of p depends on the product of its distances to all others, so
    # pair_out[j] is NOT the change of j's energy (the strategies need "none")
    e = 0.0
    for j in range(x_s.shape[0]):
        if j != p:
            e += params[0] * math.exp(-np.sum((xp - x_s[j]) ** 2))
            pair_out[j] = 0.0
    return e + params[0] * math.exp(-np.sum(xp**2) * x_s.shape[0])


def three_body_slice_energy(x_s, u_s, species, params, e_out):  # compiled below
    n = x_s.shape[0]
    total = 0.0
    for p in range(n):
        e_out[p] = params[0] * math.exp(-np.sum(x_s[p] ** 2) * n)
        total += e_out[p]
    for i in range(n):
        for j in range(i):
            v = params[0] * math.exp(-np.sum((x_s[i] - x_s[j]) ** 2))
            e_out[i] += v
            e_out[j] += v
            total += v
    return total


def many_body_potential() -> CustomPotential:
    potential = CustomPotential(
        njit(nogil=True)(three_body_particle_energy),
        njit(nogil=True)(three_body_slice_energy),
        np.array([0.7]),
    )
    potential.pairwise = False
    return potential


def test_many_body_custom_potential_with_strategy_none(backend):
    """A many-body CustomPotential works with "none": its ΔV equals the difference of the
    brute-force slice energies. (Numba: no flag, every strategy is accepted.)"""
    system = System(4, Translation(2, 0.5, OpenBoundary()))
    potential = many_body_potential()
    st = energy_setup(system, GRID, potential, "none", backend=backend)
    rng = np.random.default_rng(0)
    xs, us = random_moves(system, rng, 10)
    for k in range(10):
        s, p = int(rng.integers(GRID.n_slices)), int(rng.integers(4))
        dv = st.kernels.delta(
            st.path.x[s], st.path.u[s], s, p, xs[k], us[k], st.species, potential.params,
            st.cache, st.pair_out, st.work,
        )  # fmt: skip
        e_out = np.empty(4)
        v0 = st.kernels.slice_energy(
            st.path.x[s], st.path.u[s], st.species, potential.params, e_out, st.work
        )
        x2 = st.path.x[s].copy()
        x2[p] = xs[k]
        v1 = st.kernels.slice_energy(x2, st.path.u[s], st.species, potential.params, e_out, st.work)
        assert dv == pytest.approx(v1 - v0, abs=1e-12)


@pytest.mark.parametrize("strategy", ["particle", "pair"])
def test_many_body_custom_potential_rejects_pair_caches(strategy):
    """The ABI's ``pairwise = 0`` (a CustomPotential with ``pairwise = False``) makes the C++
    Energy raise ValueError for "particle" and "pair"."""
    system = System(4, Translation(2, 0.5, OpenBoundary()))
    with pytest.raises(ValueError, match=r"pairwise|many-body|none"):
        energy_setup(system, GRID, many_body_potential(), strategy, backend="cpp")
