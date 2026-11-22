"""Smoke tests for the Numba closure-factory pattern (ARCHITECTURE.md §5.1).

A factory runs once in Python and returns a new ``@njit`` kernel that closes over the
user's ``@njit`` functions; parameters are passed at run time, so changing them must not
recompile. IMPLEMENTATION_PLAN step 0.2.
"""

import re
from pathlib import Path

import numpy as np
import pytest
from numba import njit

from helpers.harness import no_new_compilation, signature_count


def make_total_energy(one_body, pair):
    """Toy version of the energy-kernel factories: sum of one-body and pair terms."""

    @njit(nogil=True)
    def total_energy(x, params):
        e = 0.0
        n = x.shape[0]
        for i in range(n):
            e += one_body(x[i], params)
            for j in range(i + 1, n):
                e += pair(x[i] - x[j], params)
        return e

    return total_energy


@njit
def harmonic(xi, params):
    return 0.5 * params[0] * np.sum(xi * xi)


@njit
def spring(dr, params):
    return 0.5 * params[1] * np.sum(dr * dr)


@njit
def quartic(xi, params):
    return params[0] * np.sum(xi**4)


@njit
def no_pair(dr, params):
    return 0.0


@njit
def tuple_one_body(xi, params):
    weights, scale = params
    return scale[0] * np.sum(weights * xi * xi)


@njit
def tuple_pair(dr, params):
    return 0.0


def reference_energy(x, k_trap, k_pair):
    e = 0.5 * k_trap * np.sum(x**2)
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            e += 0.5 * k_pair * np.sum((x[i] - x[j]) ** 2)
    return e


@pytest.fixture
def x(rng):
    return rng.standard_normal((5, 3))


def test_factory_kernel_calls_user_functions(x):
    kernel = make_total_energy(harmonic, spring)
    params = np.array([1.5, 0.25])
    assert kernel(x, params) == pytest.approx(reference_energy(x, 1.5, 0.25), rel=1e-14)


def test_changing_params_does_not_recompile(x):
    """Edge case: new parameter values change the result, with no new compilation."""
    kernel = make_total_energy(harmonic, spring)
    first = kernel(x, np.array([1.0, 0.5]))
    assert signature_count(kernel) == 1
    with no_new_compilation(kernel, harmonic, spring):
        second = kernel(x, np.array([2.0, 0.5]))
        third = kernel(x, np.array([2.0, 0.0]))
    assert second != first and third != second
    assert second == pytest.approx(reference_energy(x, 2.0, 0.5), rel=1e-14)
    assert third == pytest.approx(reference_energy(x, 2.0, 0.0), rel=1e-14)


def test_tuple_params_do_not_recompile(x):
    """``params`` may be a tuple of arrays (ARCHITECTURE.md §5.1)."""
    kernel = make_total_energy(tuple_one_body, tuple_pair)
    w = np.array([1.0, 2.0, 3.0])
    first = kernel(x, (w, np.array([1.0])))
    with no_new_compilation(kernel):
        second = kernel(x, (2 * w, np.array([0.5])))
    assert first == pytest.approx(np.sum(w * x**2), rel=1e-14)
    assert second == pytest.approx(first, rel=1e-14)  # 2w * 0.5 == w
    assert kernel(x, (w, np.array([2.0]))) == pytest.approx(2 * first, rel=1e-14)


def test_each_factory_call_specialises_independently(x):
    """Two kernels from one factory with different user functions don't interfere."""
    trap = make_total_energy(harmonic, no_pair)
    quart = make_total_energy(quartic, no_pair)
    params = np.array([1.0, 0.0])
    assert trap(x, params) == pytest.approx(0.5 * np.sum(x**2), rel=1e-14)
    assert quart(x, params) == pytest.approx(np.sum(x**4), rel=1e-14)
    assert trap is not quart


SRC = Path(__file__).resolve().parents[2] / "src" / "pigs"


def test_library_does_not_use_the_numba_disk_cache():
    """Numba's ``cache=True`` is invalidated only when the defining file changes, not when a
    function it calls from another module does, so it can run stale machine code
    (ARCHITECTURE.md §2). The library therefore never uses it."""
    offenders = [
        f"{path.relative_to(SRC)}:{n}"
        for path in sorted(SRC.rglob("*.py"))
        for n, line in enumerate(path.read_text().splitlines(), 1)
        if re.search(r"\bcache\s*=\s*True", line)
    ]
    assert not offenders, f"cache=True found at {offenders}"


def test_library_does_not_use_np_dot():
    """In compiled code ``np.dot`` goes through SciPy's BLAS, and SciPy is only a
    development dependency, so a kernel using it would fail to compile for users without
    SciPy. The library writes small loops instead (they also avoid BLAS call overhead on
    vectors of length 3)."""
    offenders = [
        f"{path.relative_to(SRC)}:{n}"
        for path in sorted(SRC.rglob("*.py"))
        for n, line in enumerate(path.read_text().splitlines(), 1)
        if re.search(r"\bnp\.dot\b", line)
    ]
    assert not offenders, f"np.dot found at {offenders}"
