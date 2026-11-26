"""The C++ energy cache (``pigs._core.testing.Energy``) over a Numba-exported plugin: energies
against a brute-force reference, strategy agreement, commit, drift repair, cost.

The reference potential is written twice: as ``@njit`` functions (exported through
``pigs._plugins.energy_plugin``) and as plain NumPy below. It depends on the species, on the
indices ``i`` and ``j`` (to check they are passed correctly) and, when present, on the
orientations. Plugin mechanics are in ``test_energy_plugins.py``. All tests are deterministic.
"""

import math

import numpy as np
import pytest
from numba import njit

from helpers.harness import energy_setup
from pigs.boundary import OpenBoundary, PeriodicBox
from pigs.dof import LinearRotor, Translation
from pigs.path import TimeGrid
from pigs.potentials.base import CustomPotential, Potential
from pigs.potentials.kernels import CacheStrategy, allocate_cache
from pigs.system import System

STRATEGIES: list[CacheStrategy] = ["none", "particle", "pair"]
GRID = TimeGrid(1.0, 5)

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


def setup(kind, n, strategy: CacheStrategy = "particle", *, cutoff=math.inf, seed=0):
    """``(system, potential, EnergySetup)`` for the reference potential; the plugin is
    compiled once per ``(kind, cutoff)``."""
    system = make_system(kind, n)
    key = kind, cutoff
    if key not in _COMPILED:
        potential = Potential(one_body, pair, make_params(), cutoff=cutoff)
        _COMPILED[key] = potential, energy_setup(system, GRID, potential, strategy).kernels
    potential, kernels = _COMPILED[key]
    return (
        system,
        potential,
        energy_setup(system, GRID, potential, strategy, seed=seed, kernels=kernels),
    )


def run_moves(system, st, count, *, accept_prob, seed):
    """Replay ``count`` random proposals (``delta``, then ``commit`` if accepted); return ΔV."""
    rng = np.random.default_rng(seed)
    n = system.n_particles
    ss = rng.integers(GRID.n_slices, size=count)
    ps = rng.integers(n, size=count)
    xs, us = random_moves(system, rng, count)
    if system.translation is not None:
        xs = system.translation.boundary.wrapped(xs)
    accept = rng.uniform(size=count) < accept_prob
    dvs = np.empty(count)
    for k in range(count):
        s, p = ss[k], ps[k]
        args = (st.path.x[s], st.path.u[s], s, p, xs[k], us[k], st.species)
        dvs[k] = st.kernels.delta(*args, None, st.cache, st.pair_out, st.work)
        if accept[k]:
            st.kernels.commit(*args, None, st.cache, dvs[k], st.pair_out, st.work)
    return dvs


def assert_cache_matches_brute_force(system, st, params, cutoff):
    for s in range(GRID.n_slices):
        v_one, pairs = ref_slice(system, st.path.x[s], st.path.u[s], params, cutoff)
        assert st.cache.v_slice[s] == pytest.approx(v_one.sum() + pairs.sum() / 2, abs=1e-9)
        if st.cache.e_particle.any():  # "none" leaves it at its initial zeros
            np.testing.assert_allclose(st.cache.e_particle[s], v_one + pairs.sum(axis=1), atol=1e-9)
        if st.cache.pair.size:
            np.testing.assert_allclose(st.cache.pair[s], pairs, atol=1e-9)


# ----------------------------------------------------------------- energies

# distinct paths: open + rotation, periodic with a cutoff, no rotation, no translation, N = 1
CASES = [("open", 5, math.inf), ("periodic", 5, 1.5), ("no-rotation", 2, math.inf)]
CASES += [("no-translation", 3, math.inf), ("periodic", 1, math.inf)]


@pytest.mark.parametrize(("kind", "n", "cutoff"), CASES)
def test_particle_and_slice_energy_match_brute_force(kind, n, cutoff):
    """particle_energy and slice_energy equal the brute-force sums (pairs beyond the cutoff
    contribute exactly nothing); pair_out[j] holds each partner's term and pair_out[p] is left
    untouched; slice_energy counts each pair once; the path is not modified."""
    system, potential, st = setup(kind, n, cutoff=cutoff)
    params = potential.params
    x_before, u_before = st.path.x.copy(), st.path.u.copy()
    rng = np.random.default_rng(1)
    xs, us = random_moves(system, rng, 20)
    for k in range(20):
        s, p = rng.integers(GRID.n_slices), rng.integers(n)
        x_s, u_s = st.path.x[s], st.path.u[s]
        pair_out = np.full(n, np.nan)
        e = st.kernels.particle_energy(x_s, u_s, p, xs[k], us[k], st.species, None, pair_out, None)
        e_ref, terms = ref_particle(system, x_s, u_s, p, xs[k], us[k], params, cutoff)
        assert e == pytest.approx(e_ref, abs=1e-12)
        assert np.isnan(pair_out[p])
        others = np.arange(n) != p
        np.testing.assert_allclose(pair_out[others], terms[others], atol=1e-12)
    for s in range(GRID.n_slices):
        e_out = np.full(n, np.nan)
        v = st.kernels.slice_energy(st.path.x[s], st.path.u[s], st.species, None, e_out, None)
        v_one, pairs = ref_slice(system, st.path.x[s], st.path.u[s], params, cutoff)
        assert v == pytest.approx(v_one.sum() + pairs.sum() / 2, abs=1e-12)
        np.testing.assert_allclose(e_out, v_one + pairs.sum(axis=1), atol=1e-12)
    np.testing.assert_array_equal(st.path.x, x_before)
    np.testing.assert_array_equal(st.path.u, u_before)


# ------------------------------------------------------- strategies and commit


@pytest.mark.parametrize("kind", ["periodic", "open"])
def test_cache_strategies_agree_and_commit_keeps_the_cache_consistent(kind):
    """After thousands of random accepted and rejected updates, "none", "particle" and "pair"
    give identical ΔV sequences (to 1e-12) and identical caches and paths, all match a
    brute-force evaluation of the final path, and recompute() reports negligible drift."""
    cutoff = 1.5
    results = {}
    for strategy in STRATEGIES:
        system, potential, st = setup(kind, 6, strategy, cutoff=cutoff, seed=3)
        dvs = run_moves(system, st, 3_000, accept_prob=0.5, seed=4)
        results[strategy] = (dvs, st)
        assert_cache_matches_brute_force(system, st, potential.params, cutoff)
        drift = st.kernels.recompute(st.path.x, st.path.u, st.species, None, st.cache)
        assert drift < 1e-10
    dv_none, st_none = results["none"]
    assert np.abs(dv_none).max() > 0.1  # the moves are not trivial
    for strategy in ("particle", "pair"):
        dvs, st = results[strategy]
        np.testing.assert_allclose(dvs, dv_none, atol=1e-12, rtol=0)
        np.testing.assert_allclose(st.cache.v_slice, st_none.cache.v_slice, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(st.path.x, st_none.path.x)
        np.testing.assert_array_equal(st.path.u, st_none.path.u)
    assert not st_none.cache.e_particle.any()  # "none" never writes e_particle
    pair_cache = results["pair"][1].cache.pair
    np.testing.assert_array_equal(pair_cache, pair_cache.transpose(0, 2, 1))


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_recompute_detects_and_repairs_corruption(strategy):
    """Positive control: a perturbed cache entry is reported as drift and fixed."""
    _, _, st = setup("open", 4, strategy)

    def drift():
        return st.kernels.recompute(st.path.x, st.path.u, st.species, None, st.cache)

    st.cache.v_slice[2] += 1e-3
    assert drift() == pytest.approx(1e-3, rel=1e-6)
    assert drift() == 0.0
    if strategy != "none":
        st.cache.e_particle[1, 3] -= 2e-3
        assert drift() == pytest.approx(2e-3, rel=1e-6)
    if strategy == "pair":
        st.cache.pair[0, 1, 2] += 4e-3
        assert drift() == pytest.approx(4e-3, rel=1e-6)


# ------------------------------------------------------------------ allocation


def test_pair_cache_refuses_to_exceed_memory_limit_and_unknown_strategy_is_rejected():
    path = energy_setup(make_system("open", 10), GRID, Potential()).path
    size = GRID.n_slices * 10 * 10 * 8
    cache = allocate_cache(path, "pair", max_pair_cache_bytes=size)  # exactly at the limit
    assert cache.pair.shape == (GRID.n_slices, 10, 10)
    with pytest.raises(ValueError, match=rf"{size} bytes.*max_pair_cache_bytes={size - 1}"):
        allocate_cache(path, "pair", max_pair_cache_bytes=size - 1)
    with pytest.raises(ValueError, match="strategy"):
        allocate_cache(path, "everything")  # type: ignore[arg-type]  # the point of the test


# ------------------------------------------------------------ custom, sums, many-body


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


def assert_same_runs(system, potentials, strategy, params):
    """The potentials give the same ΔV sequence and caches, matching the brute force."""
    runs = []
    for pot in potentials:
        st = energy_setup(system, GRID, pot, strategy, seed=7)
        runs.append((run_moves(system, st, 1_000, accept_prob=0.5, seed=8), st))
    np.testing.assert_allclose(runs[0][0], runs[1][0], atol=1e-12, rtol=0)
    for a, b in zip(runs[0][1].cache, runs[1][1].cache, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)
    assert_cache_matches_brute_force(system, runs[0][1], params, math.inf)


@pytest.mark.parametrize("strategy", ["none", "pair"])
def test_custom_potential_equals_the_potential_it_reimplements(strategy):
    system = make_system("open", 5)
    params = make_params()
    custom = CustomPotential(custom_particle_energy, custom_slice_energy, params)
    assert_same_runs(system, [custom, Potential(one_body, pair, params)], strategy, params)


def test_sum_of_potentials_matches_the_combined_potential():
    """``pair-only + one-body-only`` equals the reference potential with both terms."""
    params = make_params()
    both = Potential(pair=pair, params=params) + Potential(one_body=one_body, params=params)
    assert_same_runs(
        make_system("periodic", 5), [both, Potential(one_body, pair, params)], "particle", params
    )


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


def test_many_body_custom_potential_with_strategy_none():
    """A many-body CustomPotential works with "none": its ΔV equals the difference of the
    slice energies."""
    system = System(4, Translation(2, 0.5, OpenBoundary()))
    st = energy_setup(system, GRID, many_body_potential(), "none")
    rng = np.random.default_rng(0)
    xs, us = random_moves(system, rng, 10)
    for k in range(10):
        s, p = int(rng.integers(GRID.n_slices)), int(rng.integers(4))
        dv = st.kernels.delta(
            st.path.x[s], st.path.u[s], s, p, xs[k], us[k], st.species, None,
            st.cache, st.pair_out, st.work,
        )  # fmt: skip
        e_out = np.empty(4)
        v0 = st.kernels.slice_energy(st.path.x[s], st.path.u[s], st.species, None, e_out, None)
        x2 = st.path.x[s].copy()
        x2[p] = xs[k]
        v1 = st.kernels.slice_energy(x2, st.path.u[s], st.species, None, e_out, None)
        assert dv == pytest.approx(v1 - v0, abs=1e-12)


@pytest.mark.parametrize("strategy", ["particle", "pair"])
def test_many_body_custom_potential_rejects_pair_caches(strategy):
    """``pairwise = False`` makes the C++ Energy raise ValueError for "particle" and "pair"."""
    system = System(4, Translation(2, 0.5, OpenBoundary()))
    with pytest.raises(ValueError, match=r"pairwise|many-body|none"):
        energy_setup(system, GRID, many_body_potential(), strategy)
