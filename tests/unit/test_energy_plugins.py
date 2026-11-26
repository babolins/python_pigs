"""Numba-exported energy plugins (``pigs._plugins.energy_plugin``): summing plugins in the C++
``Energy`` cache, live parameters, lifetime, and one IR guard of the cfuncs.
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
from pigs.system import System

GRID = TimeGrid(1.0, 5)
BOX = PeriodicBox([4.0, 5.0])
N = 5


def energy_plugin(potential: Any) -> Any:
    """The single (Numba) plugin of an ``@njit`` ``potential``."""
    from pigs._plugins import energy_plugin as build

    (plugin,) = build(potential, BOX.build_kernels(2))
    return plugin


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


@pytest.mark.parametrize("strategy", ["none", "pair"])
def test_two_plugins_summed_in_cpp_match_the_plugin_of_the_sum(strategy):
    """Two potentials exported separately and summed by the C++ Energy give the same ΔV,
    commits, caches, path and drift as the single plugin of ``A + B``."""
    system, pair_pot, trap_pot = make_system(), pair_potential(), trap_potential()
    plugins = [energy_plugin(pair_pot), energy_plugin(trap_pot)]
    whole = energy_setup(system, GRID, pair_pot + trap_pot, strategy, seed=3)
    summed = energy_setup(
        system,
        GRID,
        pair_pot + trap_pot,
        strategy,
        seed=3,
        kernels=CppEnergyKernels(plugins, strategy),
    )
    rng = np.random.default_rng(5)
    for _ in range(150):
        s, p = int(rng.integers(GRID.n_slices)), int(rng.integers(N))
        xp = rng.uniform(0.0, 1.0, 2) * [4.0, 5.0]
        up = rng.standard_normal(3)
        up /= np.linalg.norm(up)
        accept = rng.uniform() < 0.5
        dvs = []
        for st in (whole, summed):
            args = (st.path.x[s], st.path.u[s], s, p, xp, up, st.species)
            dvs.append(st.kernels.delta(*args, None, st.cache, st.pair_out, st.work))
            if accept:
                st.kernels.commit(*args, None, st.cache, dvs[-1], st.pair_out, st.work)
        np.testing.assert_allclose(dvs[1], dvs[0], rtol=1e-12, atol=1e-13)
    np.testing.assert_array_equal(summed.path.x, whole.path.x)
    for a, b in zip(whole.cache, summed.cache, strict=True):
        np.testing.assert_allclose(b, a, rtol=1e-12, atol=1e-12)
    for st in (whole, summed):
        assert st.kernels.recompute(st.path.x, st.path.u, st.species, None, st.cache) < 1e-10


def test_params_are_read_live_and_plugin_outlives_the_potential():
    """A pair term is linear in params[0]: changing it in place changes the next C++ result
    without rebuilding the plugin; the plugin keeps everything alive after the potential is
    deleted."""
    system, potential = make_system(), pair_potential()
    plugin = energy_plugin(potential)
    st = energy_setup(system, GRID, potential, "none", kernels=CppEnergyKernels([plugin], "none"))
    e_out = np.empty(N)
    x_s, u_s = st.path.x[0], st.path.u[0]

    def energy() -> float:
        return st.kernels.slice_energy(x_s, u_s, st.species, None, e_out, None)

    first = energy()
    assert first != 0.0
    potential.params[0] *= 2.0
    assert energy() == pytest.approx(2.0 * first, rel=1e-12)
    del potential
    gc.collect()
    assert energy() == pytest.approx(2.0 * first, rel=1e-12)


def test_cfunc_ir_inlines_the_user_functions_without_reference_counting():
    """Trap + dividing pair: no call to the user functions and no NRT_incref in the optimised
    IR of either cfunc (the per-bead kernels must be inlined)."""
    plugin = energy_plugin(Potential(trap, soft, params=np.array([1.3, 0.8])))
    for cfunc in plugin.cfuncs.values():
        ir = cfunc.inspect_llvm()
        calls = re.findall(r'call [^\n]*@"?(_ZN[^\n(]*)\(', ir)
        assert not [c for c in calls if "soft" in c or "trap" in c], "user function not inlined"
        assert "call void @NRT_incref" not in ir
