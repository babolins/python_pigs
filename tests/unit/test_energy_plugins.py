"""Tests for the Numba-exported energy plugins (``pigs._plugins.energy_plugin``) and the C++
``Energy`` cache that consumes them (``pigs._core.testing.Energy``), phase B2.

Binding API fixed by these tests (the implementer provides exactly this):

``energy_plugin(potential, boundary_kernels) -> plugin``
    ``plugin`` is a Python object with
    - ``plugin.cfuncs``: dict with keys ``"particle_energy"`` and ``"slice_energy"`` of the
      ``numba.cfunc`` objects (so ``inspect_llvm()`` is available; same shape as the trial plugin);
    - ``plugin.pairwise``: bool, ``getattr(potential, "pairwise", True)`` (a CustomPotential
      with an instance attribute ``pairwise = False`` is many-body: the ABI's ``pairwise = 0``);
    - everything it needs kept alive (cfuncs, the ``double*`` table, the parameter arrays,
      the potential's kernels): it stays callable after the ``Potential`` is deleted.
    The parameters are read from the ``double*`` table at call time: in-place changes of the
    potential's parameter arrays are seen by the next call, no rebuild.

``pigs._core.testing.Energy(plugins: list, strategy: str, v_slice, e_particle, pair)``
    ``plugins`` are the objects ``energy_plugin`` returns (several are summed); the three
    cache arrays are float64 NumPy arrays that are shared, not copied (``pair`` has shape
    ``(0, 0, 0)`` unless ``strategy == "pair"``). ``ValueError`` for an unknown strategy and
    for "particle"/"pair" with a plugin that is not ``pairwise``. Methods (the Numba
    ``EnergyKernels`` arguments minus ``params``, ``cache`` and ``work``):
    ``particle_energy(x_s, u_s, p, xp, up, species, pair_out) -> float``,
    ``slice_energy(x_s, u_s, species, e_out) -> float``,
    ``delta(x_s, u_s, s, p, xp, up, species, pair_out) -> float``,
    ``commit(x_s, u_s, s, p, xp, up, species, dv, pair_out) -> None`` (writes ``xp``, ``up``
    into ``x_s[p]``, ``u_s[p]`` last), ``recompute(x, u, species) -> float`` (the drift).

The same assertions as ``test_energy_kernels.py`` run through ``CppEnergyKernels`` (harness).
"""

import gc
import re
from typing import Any

import numpy as np
import pytest
from numba import njit

from helpers.harness import CppEnergyKernels, energy_setup
from pigs.boundary import PeriodicBox
from pigs.dof import LinearRotor, Translation
from pigs.path import TimeGrid
from pigs.potentials.base import Potential
from pigs.potentials.kernels import make_energy_kernels
from pigs.system import System

GRID = TimeGrid(1.0, 5)
BOX = PeriodicBox([4.0, 5.0])
N = 5


def energy_plugin(potential: Any) -> Any:
    from pigs._plugins import energy_plugin as build

    return build(potential, BOX.build_kernels(2))


@njit(nogil=True)
def soft(dr, ui, uj, i, j, si, sj, params):  # compiled test kernel: a float division
    r2 = 0.0
    for a in range(dr.shape[0]):
        r2 += dr[a] * dr[a]
    return params[0] / (1.0 + params[1] * r2) ** 3


@njit(nogil=True)
def trap(x, u, p, species_p, params):  # compiled test kernel: harmonic trap
    e = 0.0
    for a in range(x.shape[0]):
        e += 0.5 * params[0] * x[a] * x[a]
    return e


def make_system() -> System:
    return System(N, Translation(2, 0.5, BOX), LinearRotor(1.0), species=np.arange(N) % 2)


def pair_potential() -> Potential:
    return Potential(pair=soft, params=np.array([1.3, 0.8]))


def trap_potential() -> Potential:
    return Potential(one_body=trap, params=np.array([0.6]))


@pytest.fixture(scope="module")
def pair_pot() -> Potential:
    return pair_potential()


@pytest.fixture(scope="module")
def trap_pot() -> Potential:
    return trap_potential()


@pytest.fixture(scope="module")
def pair_plugin(pair_pot: Potential) -> Any:
    return energy_plugin(pair_pot)


@pytest.fixture(scope="module")
def trap_plugin(trap_pot: Potential) -> Any:
    return energy_plugin(trap_pot)


# ------------------------------------------------------- agreement with the Numba kernels


@pytest.mark.parametrize("strategy", ["none", "particle", "pair"])
def test_two_plugins_summed_in_cpp_match_numba_kernels_of_the_sum(
    strategy, pair_pot, trap_pot, pair_plugin, trap_plugin
):
    """Two potentials exported separately and summed by the C++ Energy give the same ΔV,
    commits, caches, path and drift (to 1e-12 relative) as the Numba kernels of ``A + B``."""
    system, total = make_system(), pair_pot + trap_pot
    boundary_kernels = BOX.build_kernels(2)
    numba = energy_setup(
        system,
        GRID,
        total,
        strategy,
        seed=3,
        kernels=make_energy_kernels(total, boundary_kernels, strategy),
    )
    cpp = energy_setup(
        system,
        GRID,
        total,
        strategy,
        seed=3,
        kernels=CppEnergyKernels([pair_plugin, trap_plugin], strategy),
    )
    for a, b in zip(numba.cache, cpp.cache, strict=True):  # the filled caches agree already
        np.testing.assert_allclose(b, a, rtol=1e-12, atol=1e-13)
    rng = np.random.default_rng(5)
    for _ in range(300):
        s, p = int(rng.integers(GRID.n_slices)), int(rng.integers(N))
        xp = rng.uniform(0.0, 1.0, 2) * [4.0, 5.0]
        up = rng.standard_normal(3)
        up /= np.linalg.norm(up)
        dvs = []
        for st in (numba, cpp):
            args = (st.path.x[s], st.path.u[s], s, p, xp, up, st.species)
            dvs.append(st.kernels.delta(*args, total.params, st.cache, st.pair_out, st.work))
        np.testing.assert_allclose(dvs[1], dvs[0], rtol=1e-12, atol=1e-13)
        if rng.uniform() < 0.5:
            for st, dv in zip((numba, cpp), dvs, strict=True):
                args = (st.path.x[s], st.path.u[s], s, p, xp, up, st.species)
                st.kernels.commit(*args, total.params, st.cache, dv, st.pair_out, st.work)
    np.testing.assert_array_equal(cpp.path.x, numba.path.x)
    np.testing.assert_array_equal(cpp.path.u, numba.path.u)
    for a, b in zip(numba.cache, cpp.cache, strict=True):
        np.testing.assert_allclose(b, a, rtol=1e-12, atol=1e-12)
    drifts = [
        st.kernels.recompute(st.path.x, st.path.u, st.species, total.params, st.cache)
        for st in (numba, cpp)
    ]
    assert drifts[1] < 1e-10
    assert drifts[0] < 1e-10


def test_pair_out_rows_of_summed_plugins_are_accumulated(
    pair_pot, trap_pot, pair_plugin, trap_plugin
):
    """With one pair plugin and one one-body plugin, pair_out holds the pair terms of the
    pair plugin (the one-body plugin leaves it untouched)."""
    system, total = make_system(), pair_pot + trap_pot
    st = energy_setup(
        system, GRID, total, "none", kernels=CppEnergyKernels([trap_plugin, pair_plugin], "none")
    )
    ref = energy_setup(
        system,
        GRID,
        pair_pot,
        "none",
        kernels=make_energy_kernels(pair_pot, BOX.build_kernels(2), "none"),
    )
    xp, up = np.array([1.0, 2.0]), np.array([0.0, 0.0, 1.0])
    out, out_ref = np.full(N, np.nan), np.full(N, np.nan)
    st.kernels.particle_energy(st.path.x[0], st.path.u[0], 2, xp, up, st.species, None, out, None)
    ref.kernels.particle_energy(
        ref.path.x[0], ref.path.u[0], 2, xp, up, ref.species, pair_pot.params, out_ref, ref.work
    )
    assert np.isnan(out[2])
    np.testing.assert_allclose(out[[0, 1, 3, 4]], out_ref[[0, 1, 3, 4]], rtol=1e-12)


# ----------------------------------------------------------------- live params, lifetime


def test_params_are_read_live_without_rebuilding(pair_pot, pair_plugin):
    """A pair term is linear in params[0]: doubling it in place doubles the next C++ result.
    The plugin is not rebuilt. (The shared potential is restored afterwards.)"""
    system = make_system()
    st = energy_setup(
        system, GRID, pair_pot, "none", kernels=CppEnergyKernels([pair_plugin], "none")
    )
    e_out = np.empty(N)
    x_s, u_s = st.path.x[0], st.path.u[0]
    first = st.kernels.slice_energy(x_s, u_s, st.species, None, e_out, None)
    original = pair_pot.params.copy()
    try:
        pair_pot.params[0] *= 2.0
        second = st.kernels.slice_energy(x_s, u_s, st.species, None, e_out, None)
        pair_pot.params[0] = original[0] * 3.0
        third = st.kernels.slice_energy(x_s, u_s, st.species, None, e_out, None)
    finally:
        pair_pot.params[:] = original
    assert first != 0.0
    assert second == pytest.approx(2.0 * first, rel=1e-12)
    assert third == pytest.approx(3.0 * first, rel=1e-12)
    assert st.kernels.slice_energy(x_s, u_s, st.species, None, e_out, None) == pytest.approx(
        first, rel=1e-12
    )


def test_plugin_keeps_everything_alive_after_the_potential_is_deleted():
    """The plugin object owns the cfuncs, the pointer table and the parameter arrays."""
    system = make_system()
    potential = pair_potential()
    plugin = energy_plugin(potential)
    st = energy_setup(system, GRID, potential, "none", kernels=CppEnergyKernels([plugin], "none"))
    x_s, u_s, e_out = st.path.x[1], st.path.u[1], np.empty(N)
    before = st.kernels.slice_energy(x_s, u_s, st.species, None, e_out, None)
    del potential, st
    gc.collect()
    junk = [np.random.default_rng(k).standard_normal(10_000) for k in range(50)]  # reuse memory
    cache = energy_setup(
        system, GRID, pair_potential(), "none", kernels=CppEnergyKernels([plugin], "none")
    )
    after = cache.kernels.slice_energy(x_s, u_s, cache.species, None, e_out, None)
    assert after == pytest.approx(before, rel=1e-12)
    assert len(junk) == 50


# -------------------------------------------------------------------------------- guard


def _calls_left(llvm: str, *names: str) -> list[str]:
    calls = re.findall(r'call [^\n]*@"?(_ZN[^\n(]*)\(', llvm)
    return [c for c in calls if any(n in c for n in names)]


def test_cfunc_ir_inlines_the_user_functions_without_reference_counting():
    """Trap + dividing pair: no call to the user functions and no NRT_incref in the optimised
    IR of either cfunc (the per-bead kernels must be inlined, as in test_error_model.py)."""
    potential = Potential(trap, soft, params=np.array([1.3, 0.8]))
    plugin = energy_plugin(potential)
    assert set(plugin.cfuncs) == {"particle_energy", "slice_energy"}
    for cfunc in plugin.cfuncs.values():
        ir = cfunc.inspect_llvm()
        assert "define" in ir
        assert not _calls_left(ir, "soft", "trap"), "user function not inlined into the cfunc"
        assert "call void @NRT_incref" not in ir
        assert "call void @NRT_decref" not in ir


# ------------------------------------------------------------------------ plugin object


def test_plugin_pairwise_flag(pair_plugin):
    assert pair_plugin.pairwise is True
