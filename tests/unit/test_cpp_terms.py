"""Terms written in C++ (``from_cpp``, compiled at run time), mixing them with Numba and
built-in terms, the compiler and its cache, and one end-to-end simulation.

Each C++ module is compiled once per module of tests (fixtures), in a temporary cache
directory (``tests/conftest.py``). The references are the same physics written with ``@njit``,
or closed forms.
"""

import os
import subprocess
import sys
import textwrap
from typing import Any

import numpy as np
import pytest
from numba import njit

import pigs
from helpers.harness import CppEnergyKernels, cpp_trial, energy_plugins, energy_setup
from pigs import (
    CompileError,
    CustomPotential,
    GaussianTrial,
    Potential,
    TrialWavefunction,
)
from pigs.boundary import PeriodicBox
from pigs.dof import LinearRotor, Translation
from pigs.path import TimeGrid
from pigs.system import System

N = 11  # 10 partners per particle: SIMD batches plus a scalar tail
BOX = 5.0
GRID = TimeGrid(1.0, 5)
SYSTEM = System(
    N, Translation(2, 0.5, PeriodicBox(BOX)), LinearRotor(1.0), species=np.arange(N) % 2
)
EPS, SIGMA, RC = 1.3, 0.9, 2.2

# ---------------------------------------------------------------------------- sources

LJ_BATCHED = """
struct LJBatched {
    double eps, sigma;
    template <class V>
    V pair(const pigs::Pair<V>& q) const {
        const V s2 = sigma * sigma / q.r2, s6 = s2 * s2 * s2;
        return 4.0 * eps * (s6 * s6 - s6);
    }
};
PIGS_POTENTIAL(LJBatched, eps, sigma)
"""

LJ_SCALAR = """
struct LJScalar {
    double eps, sigma;
    double pair(const pigs::Pair<double>& q) const {
        const double s2 = sigma * sigma / q.r2, s6 = s2 * s2 * s2;
        return 4.0 * eps * (s6 * s6 - s6);
    }
};
PIGS_POTENTIAL(LJScalar, eps, sigma)
"""

SPECIES_TABLE = """
struct SpeciesTable {
    pigs::Array table;  // (n_species, n_species)
    double pair(const pigs::Pair<double>& q) const { return table(q.si, q.sj) / q.r2; }
};
PIGS_POTENTIAL(SpeciesTable, table)
"""

# V = k/2 (sum_i x_i0)^2: a many-body term, so only the "none" cache strategy applies.
MEAN_FIELD = """
struct MeanField {
    double k;
    double particle_energy(const pigs::Slice& s, int64_t p, const double* xp, const double* up,
                           double* pair_out) const {
        double sum = xp[0];
        for (int64_t i = 0; i < s.n; ++i) if (i != p) sum += s.x[i * s.d];
        return 0.5 * k * sum * sum;
    }
    double slice_energy(const pigs::Slice& s, double* e_out) const {
        double sum = 0.0;
        for (int64_t i = 0; i < s.n; ++i) sum += s.x[i * s.d];
        for (int64_t i = 0; i < s.n; ++i) e_out[i] = 0.5 * k * sum * sum / s.n;
        return 0.5 * k * sum * sum;
    }
};
PIGS_CUSTOM_POTENTIAL(MeanField, k)
"""

# ln phi = -a sum_k x_k^4 for each particle, -c |dr|^4 for each pair; ``dim`` is the number of
# spatial dimensions (the pair derivatives write ``dim`` gradient components).
QUARTIC_TRIAL = """
struct QuarticJastrow {
    double a, c, dim;
    double one_body(const pigs::Bead& b) const {
        double s = 0.0;
        for (int k = 0; k < b.d; ++k) s += b.x[k] * b.x[k] * b.x[k] * b.x[k];
        return -a * s;
    }
    pigs::Laplacians one_body_derivs(const pigs::Bead& b, double* grad_x, double* grad_u) const {
        double lap = 0.0;
        for (int k = 0; k < b.d; ++k) {
            grad_x[k] += -4.0 * a * b.x[k] * b.x[k] * b.x[k];
            lap += -12.0 * a * b.x[k] * b.x[k];
        }
        return {lap, 0.0};
    }
    double pair(const pigs::Pair<double>& q) const { return -c * q.r2 * q.r2; }
    pigs::PairLaplacians pair_derivs(const pigs::Pair<double>& q, double* grad_dr,
                                     double* grad_ui, double* grad_uj) const {
        for (int k = 0; k < (int)dim; ++k) grad_dr[k] += -4.0 * c * q.r2 * q.dr[k];
        return {-4.0 * c * (dim + 2.0) * q.r2, 0.0, 0.0};
    }
};
PIGS_TRIAL(QuarticJastrow, a, c, dim)
"""

TRAP = """
struct Trap {
    double k;
    double one_body(const pigs::Bead& b) const {
        double s = 0.0;
        for (int a = 0; a < b.d; ++a) s += b.x[a] * b.x[a];
        return 0.5 * k * s;
    }
};
PIGS_POTENTIAL(Trap, k)
"""

# ------------------------------------------------------------------ njit references


@njit(nogil=True)
def lj_njit(dr, ui, uj, i, j, si, sj, params):
    r2 = 0.0
    for a in range(dr.shape[0]):
        r2 += dr[a] * dr[a]
    s2 = params[1] * params[1] / r2
    s6 = s2 * s2 * s2
    return 4.0 * params[0] * (s6 * s6 - s6)


@njit(nogil=True)
def table_njit(dr, ui, uj, i, j, si, sj, params):
    r2 = 0.0
    for a in range(dr.shape[0]):
        r2 += dr[a] * dr[a]
    return params[si, sj] / r2


@njit(nogil=True)
def mean_particle(x_s, u_s, p, xp, up, species, params, pair_out):
    total = xp[0]
    for i in range(x_s.shape[0]):
        if i != p:
            total += x_s[i, 0]
    return 0.5 * params[0] * total * total


@njit(nogil=True)
def mean_slice(x_s, u_s, species, params, e_out):
    total = 0.0
    for i in range(x_s.shape[0]):
        total += x_s[i, 0]
    for i in range(x_s.shape[0]):
        e_out[i] = 0.5 * params[0] * total * total / x_s.shape[0]
    return 0.5 * params[0] * total * total


@njit(nogil=True)
def quartic(x, u, p, species_p, params):
    s = 0.0
    for k in range(x.shape[0]):
        s += x[k] ** 4
    return -params[0] * s


@njit(nogil=True)
def quartic_derivs(x, u, p, species_p, params, grad_x, grad_u):
    lap = 0.0
    for k in range(x.shape[0]):
        grad_x[k] += -4.0 * params[0] * x[k] ** 3
        lap += -12.0 * params[0] * x[k] ** 2
    return lap, 0.0


@njit(nogil=True)
def quartic_pair(dr, ui, uj, i, j, si, sj, params):
    r2 = 0.0
    for k in range(dr.shape[0]):
        r2 += dr[k] * dr[k]
    return -params[1] * r2 * r2


@njit(nogil=True)
def quartic_pair_derivs(dr, ui, uj, i, j, si, sj, params, g_dr, g_ui, g_uj):
    r2 = 0.0
    for k in range(dr.shape[0]):
        r2 += dr[k] * dr[k]
    for k in range(dr.shape[0]):
        g_dr[k] += -4.0 * params[1] * r2 * dr[k]
    return -4.0 * params[1] * (dr.shape[0] + 2.0) * r2, 0.0, 0.0


# ---------------------------------------------------------------------------- helpers


def kernels_of(potential: Any, strategy: str = "pair") -> CppEnergyKernels:
    return CppEnergyKernels(energy_plugins(potential, SYSTEM), strategy)  # type: ignore[arg-type]  # str is a CacheStrategy


def slice_energy(setup: Any) -> float:
    e_out = np.empty(N)
    return setup.kernels.slice_energy(
        setup.path.x[0], setup.path.u[0], setup.species, None, e_out, None
    )


def assert_same_moves(setups: list, n_moves: int = 120, seed: int = 5) -> None:
    """Run the same random moves on every setup (committing half): all ΔV agree with the
    first setup's, and so do the final caches; every cache survives a recompute."""
    rng = np.random.default_rng(seed)
    for _ in range(n_moves):
        s, p = int(rng.integers(GRID.n_slices)), int(rng.integers(N))
        xp, up = rng.uniform(0.0, BOX, 2), rng.standard_normal(3)
        up /= np.linalg.norm(up)
        accept = rng.uniform() < 0.5
        dvs = []
        for st in setups:
            args = (st.path.x[s], st.path.u[s], s, p, xp, up, st.species)
            dvs.append(st.kernels.delta(*args, None, st.cache, st.pair_out, st.work))
            if accept:
                st.kernels.commit(*args, None, st.cache, dvs[-1], st.pair_out, st.work)
        np.testing.assert_allclose(dvs[1:], dvs[0], rtol=1e-12, atol=1e-12)
    # Random proposals overlap particles, so the caches hold sums of terms up to ~1e14: their
    # rounding error scales with the energy, not with each entry.
    scale = max(1.0, float(np.abs(setups[0].cache.v_slice).max()))
    for st in setups:
        for a, b in zip(setups[0].cache, st.cache, strict=True):
            np.testing.assert_allclose(b, a, rtol=1e-12, atol=1e-12 * scale)
        assert st.kernels.recompute(st.path.x, st.path.u, st.species, None, st.cache) < 1e-9 * scale


@pytest.fixture(scope="module")
def lj_batched():
    pot = Potential.from_cpp(LJ_BATCHED, {"eps": EPS, "sigma": SIGMA}, cutoff=RC)
    return pot, kernels_of(pot)


@pytest.fixture(scope="module")
def species_table():
    table = np.array([[1.0, 2.0], [2.0, 3.0]])
    pot = Potential.from_cpp(SPECIES_TABLE, {"table": table}, cutoff=1.5)
    return pot, kernels_of(pot), table


# ------------------------------------------------------------------ potentials: C++ vs njit


def test_lennard_jones_batched_and_scalar_match_njit(lj_batched):
    """The same physics as ``@njit``, with a cutoff in a periodic box: ΔV, commits, caches
    and drift agree to 1e-12, for the SIMD-batched and the scalar form of the C++ term."""
    scalar = Potential.from_cpp(LJ_SCALAR, {"eps": EPS, "sigma": SIGMA}, cutoff=RC)
    reference = Potential(pair=lj_njit, params=np.array([EPS, SIGMA]), cutoff=RC)
    setups = [
        energy_setup(SYSTEM, GRID, pot, "pair", seed=3, kernels=k)
        for pot, k in ((reference, None), (lj_batched[0], lj_batched[1]), (scalar, None))
    ]
    assert_same_moves(setups)


def test_params_are_live_and_checked(lj_batched):
    pot, kernels = lj_batched
    setup = energy_setup(SYSTEM, GRID, pot, "none", kernels=kernels)
    first = slice_energy(setup)
    assert first != 0.0
    pot.params["eps"] = 2.0 * EPS  # LJ is linear in eps: read live, no rebuild
    assert slice_energy(setup) == pytest.approx(2.0 * first, rel=1e-12)
    pot.params = {"eps": EPS, "sigma": SIGMA}
    assert slice_energy(setup) == pytest.approx(first, rel=1e-12)
    with pytest.raises(ValueError):
        pot.params = {"eps": EPS}
    with pytest.raises(ValueError):
        pot.params = {"eps": [1.0, 2.0], "sigma": SIGMA}


def test_species_table_through_pigs_array_matches_njit(species_table):
    pot, kernels, table = species_table
    reference = Potential(pair=table_njit, params=table, cutoff=1.5)
    setups = [
        energy_setup(SYSTEM, GRID, pot, "particle", seed=4, kernels=kernels),
        energy_setup(SYSTEM, GRID, reference, "particle", seed=4),
    ]
    assert_same_moves(setups[::-1])


def test_fused_module_of_two_user_terms_equals_the_sum_of_each(lj_batched, species_table):
    """Two C++ terms of one potential run in one fused pair loop, each with its own cutoff."""
    (lj, lj_kernels), (table, table_kernels, _) = lj_batched, species_table[:3]
    fused = energy_setup(SYSTEM, GRID, lj + table, "none", seed=2)
    parts = [
        energy_setup(SYSTEM, GRID, pot, "none", seed=2, kernels=k)
        for pot, k in ((lj, lj_kernels), (table, table_kernels))
    ]
    assert slice_energy(fused) == pytest.approx(sum(map(slice_energy, parts)), rel=1e-12)


def test_custom_potential_from_cpp_many_body_matches_njit():
    pot = CustomPotential.from_cpp(MEAN_FIELD, {"k": 0.7}, pairwise=False)
    reference = CustomPotential(mean_particle, mean_slice, params=np.array([0.7]), pairwise=False)
    setups = [energy_setup(SYSTEM, GRID, p, "none", seed=6) for p in (reference, pot)]
    assert_same_moves(setups)


# ----------------------------------------------------------------------------- mixing


def test_potential_mixing_numba_builtin_and_user_terms_sums_the_parts(rng, lj_batched):
    """One potential of an njit trap, a built-in coupling tensor and a user C++ pair term."""
    s = rng.standard_normal((N, N, 3, 3))
    s = (s + s.transpose(1, 0, 3, 2)) / 2
    trap = Potential(one_body=quartic_trap, params=np.array([0.3]))
    tensor = pigs.CouplingTensor(s)
    lj, lj_kernels = lj_batched
    whole = energy_setup(SYSTEM, GRID, trap + tensor + lj, "none", seed=8)
    parts = [
        energy_setup(SYSTEM, GRID, pot, "none", seed=8, kernels=k)
        for pot, k in ((trap, None), (tensor, None), (lj, lj_kernels))
    ]
    assert all(slice_energy(p) != 0.0 for p in parts)
    assert slice_energy(whole) == pytest.approx(sum(map(slice_energy, parts)), rel=1e-12)
    assert (
        whole.kernels.recompute(whole.path.x, whole.path.u, whole.species, None, whole.cache) < 1e-9
    )


@njit(nogil=True)
def quartic_trap(x, u, p, species_p, params):
    return params[0] * (x[0] ** 4 + x[1] ** 4)


# ------------------------------------------------------------------------------ trials

OPEN2 = System(3, Translation(2, 0.5))
TRIAL_PARAMS = {"a": 0.35, "c": 0.2, "dim": 2.0}


def quartic_trial_njit() -> TrialWavefunction:
    return TrialWavefunction(
        quartic, quartic_derivs, quartic_pair, quartic_pair_derivs, params=np.array([0.35, 0.2])
    )


def configuration(rng):
    return rng.standard_normal((3, 2)), np.zeros((3, 0)), np.zeros(3, dtype=np.int64)


def test_trial_from_cpp_matches_njit(rng):
    """log_ratio (one-body plus pair parts) and kinetic_local of the C++ term and of the
    Numba term of the same physics agree to 1e-12."""
    user = cpp_trial(TrialWavefunction.from_cpp(QUARTIC_TRIAL, TRIAL_PARAMS), OPEN2)
    reference = cpp_trial(quartic_trial_njit(), OPEN2)
    x, u, species = configuration(rng)
    lam, b = np.array([0.5, 0.4, 0.3]), np.zeros(3)
    for p in range(3):
        xp = rng.standard_normal(2)
        args = (x, u, p, xp, np.zeros(0), species)
        assert user.log_ratio(*args) == pytest.approx(reference.log_ratio(*args), rel=1e-12)
    got, want = (
        user.kinetic_local(x, u, lam, b, species),
        reference.kinetic_local(x, u, lam, b, species),
    )
    assert got == pytest.approx(want, rel=1e-12)


def test_trial_product_of_numba_and_builtin_terms_follows_the_product_rule(rng):
    """ln Psi = F_njit + F_builtin: kinetic_local from the summed gradients and Laplacians,
    ``-sum_i lam_i (L_i + |G_i|^2)``, written out here for quartic + Gaussian terms."""
    a, c, alpha, lam = 0.35, 0.2, 0.15, np.array([0.5, 0.4, 0.3])
    product = cpp_trial(quartic_trial_njit() * GaussianTrial(alpha), OPEN2)
    x, u, species = configuration(rng)
    expected = 0.0
    for i in range(3):
        dr = x[i] - np.delete(x, i, axis=0)
        r2 = np.sum(dr**2, axis=1)
        grad = -4 * a * x[i] ** 3 - 2 * alpha * x[i] - 4 * c * (r2[:, None] * dr).sum(axis=0)
        lap = -12 * a * x[i] @ x[i] - 2 * alpha * 2 - 4 * c * 4 * r2.sum()
        expected -= lam[i] * (lap + grad @ grad)
    got = product.kinetic_local(x, u, lam, np.zeros(3), species)
    assert got == pytest.approx(expected, rel=1e-12)
    xp = rng.standard_normal(2)
    old = x[1]
    f = lambda y: -a * np.sum(y**4) - alpha * y @ y  # noqa: E731  # one-body part of ln Psi
    pair = lambda y: -c * sum(np.sum((y - x[j]) ** 2) ** 2 for j in (0, 2))  # noqa: E731
    want = f(xp) - f(old) + pair(xp) - pair(old)
    assert product.log_ratio(x, u, 1, xp, np.zeros(0), species) == pytest.approx(want, rel=1e-12)


# ------------------------------------------------------------------- compiler and cache


def test_compile_error_carries_the_compiler_message():
    bad = Potential.from_cpp(TRAP.replace("0.5 * k * s", "0.5 * k * undeclared_name"), {"k": 1.0})
    with pytest.raises(CompileError, match="undeclared_name"):
        energy_plugins(bad, SYSTEM)


def test_params_must_match_the_struct_fields():
    wrong = Potential.from_cpp(TRAP, {"spring": 1.0})
    with pytest.raises(ValueError, match=r"spring.*\bk\b|\bk\b.*spring"):
        energy_plugins(wrong, SYSTEM)


def test_second_build_hits_the_cache_without_running_the_compiler(tmp_path):
    """Two fresh processes build the same term in one cache directory: the compiler (a logging
    wrapper) is invoked to compile (``-shared``) only once."""
    log = tmp_path / "log"
    wrapper = tmp_path / "cxx"
    wrapper.write_text(f'#!/bin/sh\necho "$@" >> {log}\nexec "${{CXX:-c++}}" "$@"\n')
    wrapper.chmod(0o755)
    script = textwrap.dedent(
        f"""
        import numpy as np, pigs
        from pigs.testing import check_potential
        pot = pigs.Potential.from_cpp({TRAP!r}, {{"k": 1.0}})
        system = pigs.System(2, pigs.Translation(1, 1.0))
        check_potential(pot, system, np.random.default_rng(0), n_trials=2)
        """
    )
    env = {**os.environ, "PIGS_CXX": str(wrapper), "PIGS_CACHE_DIR": str(tmp_path / "cache")}
    for _ in range(2):
        subprocess.run([sys.executable, "-c", script], env=env, check=True, cwd=tmp_path)
    assert sum(" -shared" in line for line in log.read_text().splitlines()) == 1


# ---------------------------------------------------------------------------- end to end


def test_simulation_with_a_user_cpp_trap_reproduces_the_builtin_trap():
    """Same seed, same physics: the C++ user trap and ``HarmonicTrap`` give the same chain, so
    the user term inherits the built-in's validation against the exact oscillator."""
    paths = []
    for trap in (Potential.from_cpp(TRAP, {"k": 1.0}), pigs.HarmonicTrap(1.0)):
        sim = pigs.Simulation(
            pigs.System(3, translation=pigs.Translation(2, 0.5)),
            trap,
            GaussianTrial(0.4),
            TimeGrid(2.0, 9),
            action=pigs.PrimitiveAction(),
            rng=11,
        )
        for _ in sim.run(2, 100):
            pass
        paths.append(sim.path.x.copy())
    np.testing.assert_allclose(paths[0], paths[1], rtol=1e-9, atol=1e-12)
