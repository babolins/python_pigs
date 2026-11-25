"""The NumPy error model of the library's compiled kernels.

Under Numba's default ("python") error model every float division in a user function has a
``ZeroDivisionError`` path. That path keeps the array arguments alive across the call, so
the incref/decref pair of every call survives optimisation and LLVM does not inline the
call chain (measured: 5-7x slower pair loops). The library therefore recompiles user
functions with ``error_model="numpy"`` (``pigs._errmodel.numpy_error_model``) and makes its
own wrappers ``forceinline``. These tests pin the helper, the observable change (division
by zero gives inf/nan instead of raising) and the compiled result (no calls, no per-pair
reference counting).

``pigs._errmodel`` is imported inside the tests so that a missing module fails only the
tests that need it.
"""

import math
import re
from functools import cache
from typing import Any

import numpy as np
import pytest
from numba import njit

import pigs
from helpers.harness import energy_setup, random_configuration
from pigs.boundary import OpenBoundary
from pigs.potentials.base import CustomPotential
from pigs.potentials.kernels import make_energy_kernels
from pigs.trial.kernels import make_trial_kernels


def numpy_error_model(f: Any) -> Any:
    from pigs._errmodel import numpy_error_model as helper

    return helper(f)


# ----------------------------------------------------------- the terms under test


def _dot(a, b):  # plain helper, inlined into the jitted functions below
    s = 0.0
    for k in range(a.shape[0]):
        s += a[k] * b[k]
    return s


_dot = njit(nogil=True)(_dot)  # compiled helper


@njit(nogil=True)
def rational(dr, ui, uj, i, j, si, sj, params):  # compiled test kernel: a float division
    r2 = _dot(dr, dr)
    return params[0] / (1.0 + params[1] * r2) ** 3


@njit(nogil=True)
def polynomial(dr, ui, uj, i, j, si, sj, params):  # compiled test kernel: same cost, no division
    q = 1.0 + params[1] * _dot(dr, dr)
    return params[0] * q * q * q


@njit(nogil=True)
def inverse_square(dr, ui, uj, i, j, si, sj, params):  # compiled test kernel: infinite at dr = 0
    return params[0] / _dot(dr, dr)


@njit(nogil=True, error_model="python")
def inverse_square_python(dr, ui, uj, i, j, si, sj, params):  # compiled test kernel
    return params[0] / _dot(dr, dr)


PARAMS = np.array([2.0, 1.0])


# ------------------------------------------------------------ numpy_error_model unit tests


def divide(a, b):
    return a / b


def test_sets_the_numpy_error_model():
    f = njit(divide)
    g = numpy_error_model(f)
    assert g is not f
    assert g.targetoptions["error_model"] == "numpy"
    assert g.py_func is f.py_func


def test_preserves_the_other_options():
    options = {
        "nogil": True,
        "forceinline": True,
        "inline": "always",
        "fastmath": True,
        "boundscheck": True,
    }
    g = numpy_error_model(njit(**options)(divide))
    for key, value in options.items():
        assert g.targetoptions[key] == value, key


def test_is_cached_per_dispatcher():
    f = njit(nogil=True)(divide)
    assert numpy_error_model(f) is numpy_error_model(f)
    assert numpy_error_model(njit(nogil=True)(divide)) is not numpy_error_model(f)


@pytest.mark.parametrize("model", ["python", "numpy"])
def test_returns_the_function_when_the_user_chose_an_error_model(model):
    f = njit(error_model=model)(divide)
    assert numpy_error_model(f) is f


def test_returns_the_function_when_parallel():
    f = njit(parallel=True)(divide)
    assert numpy_error_model(f) is f


@njit
def countdown(n):  # compiled test kernel: self-recursive through its global name
    if n <= 0:
        return 0
    return countdown(n - 1)


def _closure_recursive():
    @njit
    def count(n):
        if n <= 0:
            return 0
        return count(n - 1)

    return count


def test_returns_the_function_when_self_recursive():
    # Recompiling would fail ("cannot type recursion by global name"): by global and by closure.
    assert numpy_error_model(countdown) is countdown
    closure = _closure_recursive()
    assert numpy_error_model(closure) is closure


def test_recompiled_function_divides_without_raising():
    f = njit(nogil=True)(divide)
    with pytest.raises(ZeroDivisionError):
        f(1.0, 0.0)
    assert numpy_error_model(f)(1.0, 0.0) == math.inf
    assert math.isnan(numpy_error_model(f)(0.0, 0.0))


# ----------------------------------------------------------------- wrapper options


def _wrappers_of(obj: Any, names: tuple[str, ...]) -> list[tuple[str, Any]]:
    return [(name, getattr(obj, name)) for name in names]


def test_potential_wrappers_are_forceinline_not_ir_inlined():
    # LLVM-level forceinline helps; Numba-IR inline="always" made the periodic cutoff
    # case 2x slower (the cutoff branch defeats the refcount pruner). Both are pinned.
    potential = pigs.HarmonicTrap(1.0) + pigs.Potential(pair=rational, params=PARAMS)
    for name, wrapper in _wrappers_of(potential, ("one_body", "pair", "pair_split", "pair_params")):
        assert wrapper.targetoptions.get("forceinline"), name
        assert wrapper.targetoptions.get("inline") != "always", name


def test_trial_wrappers_are_forceinline_not_ir_inlined():
    trial = pigs.GaussianTrial(0.2) * _mcmillan_trial(mcmillan)
    names = ("one_body", "one_body_derivs", "pair", "pair_derivs")
    for name, wrapper in _wrappers_of(trial, names):
        assert wrapper.targetoptions.get("forceinline"), name
        assert wrapper.targetoptions.get("inline") != "always", name


# --------------------------------------------------- behaviour: potential energy kernels


@cache
def _energy(pair: Any) -> tuple[Any, Any]:
    """Library energy kernels (trap + pair, N = 4, open) and a setup for them."""
    system = pigs.System(4, translation=pigs.Translation(3, 0.5))
    potential = pigs.HarmonicTrap(1.0) + pigs.Potential(pair=pair, params=PARAMS)
    return potential, energy_setup(system, pigs.TimeGrid(1.0, 3), potential)


def _particle_energy_at_coincidence(kernels: Any, params: Any) -> float:
    x_s = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    u_s = np.tile([0.0, 0.0, 1.0], (3, 1))
    species = np.zeros(3, dtype=np.int64)
    # particle 0 placed on top of particle 1
    return kernels.particle_energy(
        x_s, u_s, 0, x_s[1].copy(), u_s[1].copy(), species, params, np.empty(3), np.empty(3)
    )


def test_division_by_zero_in_a_pair_term_gives_inf():
    potential = pigs.Potential(pair=inverse_square, params=PARAMS)
    kernels = make_energy_kernels(potential, OpenBoundary().build_kernels(3))
    assert _particle_energy_at_coincidence(kernels, potential.params) == math.inf


def test_user_chosen_python_error_model_still_raises():
    potential = pigs.Potential(pair=inverse_square_python, params=PARAMS)
    kernels = make_energy_kernels(potential, OpenBoundary().build_kernels(3))
    with pytest.raises(ZeroDivisionError):
        _particle_energy_at_coincidence(kernels, potential.params)


def test_custom_potential_kernels_use_the_numpy_error_model():
    @njit
    def particle_energy(x_s, u_s, p, xp, up, species, params, pair_out):  # compiled test kernel
        e = 0.0
        for j in range(x_s.shape[0]):
            if j != p:
                d = xp - x_s[j]
                pair_out[j] = 1.0 / np.sum(d * d)
                e += pair_out[j]
        return e

    @njit
    def slice_energy(x_s, u_s, species, params, e_out):  # compiled test kernel
        total = 0.0
        e_out[:] = 0.0
        for i in range(x_s.shape[0]):
            for j in range(i + 1, x_s.shape[0]):
                d = x_s[i] - x_s[j]
                v = 1.0 / np.sum(d * d)
                e_out[i] += v
                e_out[j] += v
                total += v
        return total

    custom = CustomPotential(particle_energy, slice_energy, params=PARAMS)
    kernels = make_energy_kernels(custom, OpenBoundary().build_kernels(3), "none")
    assert _particle_energy_at_coincidence(kernels, custom.params) == math.inf
    x_s = np.zeros((2, 3))
    u_s = np.tile([0.0, 0.0, 1.0], (2, 1))
    total = kernels.slice_energy(
        x_s, u_s, np.zeros(2, dtype=np.int64), custom.params, np.empty(2), np.empty(3)
    )
    assert total == math.inf


# ------------------------------------------------------------ behaviour: trial kernels


@njit(nogil=True)
def mcmillan(dr, ui, uj, i, j, si, sj, params):  # compiled test kernel: -(b^2 / r^2)^2.5
    return -((params[0] ** 2 / _dot(dr, dr)) ** 2.5)


@njit(nogil=True)
def mcmillan_flat(dr, ui, uj, i, j, si, sj, params):  # compiled test kernel: same cost, no division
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


def _mcmillan_trial(pair: Any) -> pigs.TrialWavefunction:
    return pigs.TrialWavefunction(pair=pair, pair_derivs=mcmillan_derivs, params=np.array([1.1]))


@cache
def _trial(pair: Any) -> tuple[Any, Any]:
    """Gaussian * (McMillan-style) trial and its kernels, compiled for one call signature."""
    trial = pigs.GaussianTrial(0.2) * _mcmillan_trial(pair)
    kernels = make_trial_kernels(trial, OpenBoundary().build_kernels(3))
    system = pigs.System(3, translation=pigs.Translation(3, 0.5))
    x, u = random_configuration(system, np.random.default_rng(0))
    _log_ratio(kernels, trial, x, u, x[0] + 0.1)  # compile
    return trial, kernels


def _log_ratio(kernels: Any, trial: Any, x: np.ndarray, u: np.ndarray, xp: np.ndarray) -> float:
    return kernels.log_ratio(
        x, u, 0, xp, u[0].copy(), np.zeros(x.shape[0], dtype=np.int64), trial.params, np.empty(3)
    )


def test_trial_pair_division_by_zero_gives_a_non_finite_log_ratio():
    trial, kernels = _trial(mcmillan)
    system = pigs.System(3, translation=pigs.Translation(3, 0.5))
    x, u = random_configuration(system, np.random.default_rng(1))
    x[1] = x[0]  # particles 0 and 1 coincide: the old pair term is -inf
    assert not math.isfinite(_log_ratio(kernels, trial, x, u, x[0] + 0.1))


# ----------------------------------------------------------- guards: the compiled loop


def _function_body(llvm: str, name: str) -> str:
    """Body of the (non-CPython-wrapper) function whose mangled name contains ``name``."""
    for match in re.finditer(r'^define [^\n]*@"?(_ZN[^\n(]*)\([^\n]*\{.*?^}', llvm, re.S | re.M):
        if name in match.group(1) and "cpython" not in match.group(1):
            return match.group(0)
    raise AssertionError(f"function {name} not found in the IR")


def _calls_left(body: str, *names: str) -> list[str]:
    """Calls in ``body`` to a function whose mangled name contains one of ``names``."""
    calls = re.findall(r'call [^\n]*@"?(_ZN[^\n(]*)\(', body)
    return [c for c in calls if any(n in c for n in names)]


def _refcount_calls(body: str) -> int:
    return len(re.findall(r"call void @NRT_(?:incref|decref)\b", body))


def _delta_loop_ir(pair: Any) -> str:
    """Optimised IR of a loop calling ``energy.delta`` (trap + ``pair``)."""
    potential, s = _energy(pair)
    delta, path = s.kernels.delta, s.path

    @njit
    def delta_probe(x, u, species, params, cache, pair_out, work, xp, up):
        total = 0.0
        for k in range(8):
            total += delta(x[1], u[1], 1, k % 4, xp, up, species, params, cache, pair_out, work)
        return total

    args = (path.x, path.u, s.species, potential.params, s.cache, s.pair_out, s.work)
    delta_probe(*args, path.x[1, 0] + 0.1, path.u[1, 0])
    return _function_body(delta_probe.inspect_llvm(delta_probe.signatures[0]), "delta_probe")


def test_energy_pair_chain_is_inlined_without_reference_counting():
    ir = _delta_loop_ir(rational)
    reference = _delta_loop_ir(polynomial)
    assert not _calls_left(ir, "pigs", "rational"), "pair chain not inlined into the loop"
    # a division in the user's pair adds no atomic reference counting over one without
    assert _refcount_calls(ir) <= _refcount_calls(reference)


def _log_ratio_ir(pair: Any) -> str:
    _, kernels = _trial(pair)
    log_ratio = kernels.log_ratio
    return _function_body(log_ratio.inspect_llvm(log_ratio.signatures[0]), "log_ratio")


def test_trial_pair_chain_is_inlined_without_reference_counting():
    ir = _log_ratio_ir(mcmillan)
    reference = _log_ratio_ir(mcmillan_flat)
    assert not _calls_left(ir, "pigs", "mcmillan"), "pair chain not inlined into log_ratio"
    assert _refcount_calls(ir) <= _refcount_calls(reference)
