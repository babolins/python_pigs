"""The Numba-exported trial plugin and the C++ ``Trial`` that calls it (phase B2, team T).

Binding API under test (the behavioural parametrised tests are in test_trial_kernels.py)::

    plugin = pigs._plugins.trial_plugin(trial, boundary_kernels)
        plugin.cfuncs: dict[str, numba.core.ccallback.CFunc], keys "log_ratio" and
            "kinetic_local" (the ABI cfuncs; their optimised IR is inspected below)
        the plugin keeps its cfuncs, the ``double*`` param table and the param arrays alive
    t = pigs._core.testing.Trial(plugin)
    t.log_ratio(x_end, u_end, p, xp, up, species) -> float
    t.kinetic_local(x_end, u_end, lam, B, species) -> float

Params are read through the plugin's table at every call: an in-place change of a param array
of the ``TrialWavefunction`` is visible on the next call without rebuilding anything.
"""

import gc
import importlib
import re
import weakref
from typing import Any

import numpy as np
import pytest
from numba import njit

import pigs
from helpers.harness import random_configuration
from pigs.boundary import Boundary, OpenBoundary, PeriodicBox
from pigs.trial.kernels import make_trial_kernels

# ------------------------------------------------------------------------- the terms


@njit(nogil=True)
def _dot(a, b):  # compiled test helper
    s = 0.0
    for k in range(a.shape[0]):
        s += a[k] * b[k]
    return s


@njit(nogil=True)
def mcmillan(dr, ui, uj, i, j, si, sj, params):  # compiled test kernel: -(b^2 / r^2)^2.5
    return -((params[0] ** 2 / _dot(dr, dr)) ** 2.5)


@njit(nogil=True)
def mcmillan_flat(dr, ui, uj, i, j, si, sj, params):  # compiled test kernel: no division
    return -((params[0] ** 2 * _dot(dr, dr)) ** 2.5)


@njit(nogil=True)
def mcmillan_derivs(
    dr, ui, uj, i, j, si, sj, params, grad_dr, grad_ui, grad_uj
):  # compiled test kernel
    b5 = params[0] ** 5
    r_7 = _dot(dr, dr) ** -3.5
    for a in range(dr.shape[0]):
        grad_dr[a] += 5.0 * b5 * r_7 * dr[a]
    return -5.0 * (7.0 - dr.shape[0]) * b5 * r_7, 0.0, 0.0


def mcmillan_trial(pair: Any = mcmillan, cutoff: float = float("inf")) -> pigs.TrialWavefunction:
    return pigs.TrialWavefunction(
        pair=pair, pair_derivs=mcmillan_derivs, params=np.array([1.1]), cutoff=cutoff
    )


# ------------------------------------------------------------- the systems and trials

N = 4
LAM = np.array([0.5, 0.8, 0.6, 1.1])
B = np.array([1.0, 2.0, 1.5, 0.7])


def _open_trial() -> pigs.TrialWavefunction:
    """Gaussian * pair Gaussian * cut-off dividing pair * rotor alignment (4 terms)."""
    return (
        pigs.GaussianTrial(0.3)
        * pigs.PairGaussianTrial(0.1)
        * mcmillan_trial(cutoff=2.5)
        * pigs.FieldAlignedRotorTrial(0.7, [0.2, -0.3, 0.9])
    )


def _periodic_trial() -> pigs.TrialWavefunction:
    return pigs.PairGaussianTrial(0.05) * mcmillan_trial(cutoff=2.9)


CASES: dict[str, tuple[Any, Boundary, int, bool]] = {
    # name: (trial factory, boundary, d, with rotors)
    "open-rotors": (_open_trial, OpenBoundary(), 3, True),
    "periodic": (_periodic_trial, PeriodicBox([6.0, 7.0]), 2, False),
}


def _system(name: str) -> pigs.System:
    _, boundary, d, rotors = CASES[name]
    translation = pigs.Translation(d, LAM, boundary)
    rotation = pigs.LinearRotor(1.0 + 0.5 * np.arange(N)) if rotors else None
    return pigs.System(N, translation, rotation, species=np.arange(N) % 2)


class Built:
    """A trial with its Numba kernels and its C++ ``Trial`` (built once per case)."""

    def __init__(self, name: str) -> None:
        factory, boundary, d, _ = CASES[name]
        self.system = _system(name)
        self.trial = factory()
        bk = boundary.build_kernels(d)
        self.kernels = make_trial_kernels(self.trial, bk)
        self.plugin = importlib.import_module("pigs._plugins").trial_plugin(self.trial, bk)
        self.cpp = importlib.import_module("pigs._core").testing.Trial(self.plugin)
        self.species = self.system.species_array()
        self.d = d

    def numba_log_ratio(self, x, u, p, xp, up) -> float:
        work = np.empty(self.d)
        return self.kernels.log_ratio(x, u, p, xp, up, self.species, self.trial.params, work)

    def numba_kinetic(self, x, u) -> float:
        return self.kernels.kinetic_local(x, u, LAM, B, self.species, self.trial.params)

    def configs(self, seed: int, count: int):
        rng = np.random.default_rng(seed)
        for _ in range(count):
            x, u = random_configuration(self.system, rng)
            xn, un = random_configuration(self.system, rng)
            yield x, u, xn, un


_CACHE: dict[str, Built] = {}


@pytest.fixture(params=list(CASES))
def built(request: pytest.FixtureRequest) -> Built:
    if request.param not in _CACHE:
        _CACHE[request.param] = Built(request.param)
    return _CACHE[request.param]


def _check_agreement(b: Built, seed: int, count: int) -> None:
    for x, u, xn, un in b.configs(seed, count):
        for p in range(N):
            xp, up = xn[p].copy(), un[p].copy()
            want = b.numba_log_ratio(x, u, p, xp, up)
            got = b.cpp.log_ratio(x, u, p, xp, up, b.species)
            assert got == pytest.approx(want, rel=1e-12, abs=1e-300)
        want_k = b.numba_kinetic(x, u)
        got_k = b.cpp.kinetic_local(x, u, LAM, B, b.species)
        assert got_k == pytest.approx(want_k, rel=1e-12, abs=1e-300)


# ----------------------------------------------------------------------- agreement


def test_cpp_agrees_with_numba_on_random_configurations(built):
    """C++ and Numba agree to 1e-12 (relative) for every moved particle and for the kinetic
    sum, for a product of one-body, pair (with a cutoff), and rotor terms, open and
    periodic boundaries."""
    _check_agreement(built, seed=20, count=6)


def test_cutoff_is_exercised(built):
    """Some pairs of the random configurations are beyond the cutoff and some inside, so the
    agreement test covers both branches of the cutoff."""
    periodic = built.d == 2
    r = []
    for x, _, _, _ in built.configs(20, 6):
        dr = x[:, None, :] - x[None, :, :]
        if periodic:
            box = np.array([6.0, 7.0])
            dr -= box * np.round(dr / box)
        r.extend(np.linalg.norm(dr, axis=-1)[np.triu_indices(N, 1)])
    cutoff = 2.9 if periodic else 2.5
    assert min(r) < cutoff < max(r)


# -------------------------------------------------------------------------- live params


def test_in_place_param_change_is_seen_without_rebuilding(built):
    """Scaling the param arrays in place changes the C++ results on the next call, and
    they still equal the Numba results (which read the same arrays)."""
    x, u, xn, un = next(built.configs(21, 1))
    xp, up = xn[1].copy(), un[1].copy()
    before = built.cpp.log_ratio(x, u, 1, xp, up, built.species)
    kinetic_before = built.cpp.kinetic_local(x, u, LAM, B, built.species)
    params = built.trial.params
    saved = [a.copy() for a in params]
    try:
        for a in params:
            a *= 1.3
        after = built.cpp.log_ratio(x, u, 1, xp, up, built.species)
        assert abs(after - before) > 1e-6 * abs(before)
        assert after == pytest.approx(built.numba_log_ratio(x, u, 1, xp, up), rel=1e-12)
        kinetic_after = built.cpp.kinetic_local(x, u, LAM, B, built.species)
        assert abs(kinetic_after - kinetic_before) > 1e-6 * abs(kinetic_before)
        assert kinetic_after == pytest.approx(built.numba_kinetic(x, u), rel=1e-12)
    finally:
        for a, s in zip(params, saved, strict=True):
            a[...] = s
    assert built.cpp.log_ratio(x, u, 1, xp, up, built.species) == pytest.approx(before, rel=1e-12)


# ---------------------------------------------------------------------- lifetime


def test_plugin_keeps_cfuncs_and_params_alive_after_the_wavefunction_is_deleted():
    """After ``del trial`` (and a garbage collection) the C++ ``Trial`` still evaluates:
    the plugin owns the cfuncs and the param arrays that its tables point to."""
    trial = pigs.GaussianTrial(0.3) * mcmillan_trial()
    bk = OpenBoundary().build_kernels(3)
    plugin = importlib.import_module("pigs._plugins").trial_plugin(trial, bk)
    cpp = importlib.import_module("pigs._core").testing.Trial(plugin)
    system = pigs.System(3, pigs.Translation(3, 0.5))
    species = system.species_array()
    x, u = random_configuration(system, np.random.default_rng(22))
    xp, up = x[0] + 0.1, u[0].copy()
    want = cpp.log_ratio(x, u, 0, xp, up, species)
    watched = weakref.ref(trial.params[0])
    expected_alpha = float(trial.params[0][0])
    del trial
    gc.collect()
    assert watched() is not None, "the plugin must hold the param arrays"
    assert float(watched()[0]) == expected_alpha  # type: ignore[index]  # checked non-None above
    churn = [np.full(8, -7.0) for _ in range(2000)]  # would reuse freed memory
    assert cpp.log_ratio(x, u, 0, xp, up, species) == want
    assert len(churn) == 2000
    del plugin
    gc.collect()
    assert cpp.log_ratio(x, u, 0, xp, up, species) == want  # the Trial holds the plugin too


# ------------------------------------------------------------------------ guard: IR


def _function_body(llvm: str, name: str) -> str:
    """Body of the compiled (non-wrapper) function whose mangled name contains ``name``."""
    for m in re.finditer(r'^define [^\n]*@"?(_ZN[^\n(]*)\([^\n]*\{.*?^}', llvm, re.S | re.M):
        if name in m.group(1) and "cpython" not in m.group(1):
            return m.group(0)
    raise AssertionError(f"function {name} not found in the IR")


def _calls_left(body: str, *names: str) -> list[str]:
    calls = re.findall(r'call [^\n]*@"?(_ZN[^\n(]*)\(', body)
    return [c for c in calls if any(n in c for n in names)]


def _refcount_calls(body: str) -> int:
    return len(re.findall(r"call void @NRT_(?:incref|decref)\b", body))


def _log_ratio_cfunc_ir(pair: Any) -> str:
    trial = pigs.GaussianTrial(0.2) * mcmillan_trial(pair)
    plugin = importlib.import_module("pigs._plugins").trial_plugin(
        trial, OpenBoundary().build_kernels(3)
    )
    return _function_body(plugin.cfuncs["log_ratio"].inspect_llvm(), "log_ratio")


def test_log_ratio_cfunc_inlines_the_pair_chain_without_reference_counting():
    """In the cfunc's optimised IR the user's dividing pair function is not called and
    there is no NRT_incref (no more reference counting than for a division-free pair)."""
    ir = _log_ratio_cfunc_ir(mcmillan)
    reference = _log_ratio_cfunc_ir(mcmillan_flat)
    assert not _calls_left(ir, "mcmillan", "pigs", "_pair_term"), "pair chain not inlined"
    assert "NRT_incref" not in ir
    assert _refcount_calls(ir) <= _refcount_calls(reference)
