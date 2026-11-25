"""Tests for the C++ RNG adapter (``cpp/rng.h``), through ``pigs._core.testing``.

Binding signatures (``rng`` is a ``numpy.random.Generator``; any bit generator exposing the
``bitgen_t`` capsule works):

* ``uniform_n(rng, n) -> ndarray[float64]``: ``n`` draws of ``Generator.random``.
* ``normal_n(rng, n) -> ndarray[float64]``: ``n`` draws of ``Generator.standard_normal``.
* ``index_n(rng, n_max, n) -> ndarray[int64]``: ``n`` draws of
  ``min(int(u * n_max), n_max - 1)`` with one uniform ``u`` each (``random_index``).

The C++ draws consume the generator's own state, so the Python generator continues the same
stream afterwards. All checks here are deterministic (equality with NumPy), no statistics.
"""

import importlib
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

SEED = 20261125
BIT_GENERATORS = [np.random.PCG64DXSM, np.random.Philox]


def core_function(name: str) -> Callable[..., Any]:
    """``pigs._core.testing.<name>`` (looked up when called, so a missing binding fails the
    test with AttributeError rather than at collection)."""
    return getattr(importlib.import_module("pigs._core").testing, name)


@pytest.fixture(params=BIT_GENERATORS, ids=lambda bg: bg.__name__)
def make_generator(request: pytest.FixtureRequest) -> Callable[[], np.random.Generator]:
    return lambda: np.random.Generator(request.param(SEED))


@pytest.mark.parametrize("n", [0, 1, 7, 1000])
def test_uniform_matches_numpy(make_generator, n):
    assert np.array_equal(
        core_function("uniform_n")(make_generator(), n), make_generator().random(n)
    )


@pytest.mark.parametrize("n", [0, 1, 7, 1000])
def test_normal_matches_numpy(make_generator, n):
    got = core_function("normal_n")(make_generator(), n)
    assert np.array_equal(got, make_generator().standard_normal(n))


@pytest.mark.parametrize("n_max", [1, 2, 3, 10, 1000, 2**40])
def test_index_is_floor_of_uniform(make_generator, n_max):
    """index_n(rng, n_max, n) == min(int(u * n_max), n_max - 1) for the same uniforms."""
    got = core_function("index_n")(make_generator(), n_max, 500)
    u = make_generator().random(500)
    expected = np.minimum((u * n_max).astype(np.int64), n_max - 1)
    np.testing.assert_array_equal(got, expected)
    assert np.all((got >= 0) & (got < n_max))


def test_cpp_draws_advance_the_python_generator(make_generator):
    """After C++ draws, the Python generator continues the same stream (uniform, normal and
    index draws interleaved with Python ones)."""
    g, ref = make_generator(), make_generator()
    a = core_function("uniform_n")(g, 7)
    np.testing.assert_array_equal(a, ref.random(7))
    np.testing.assert_array_equal(g.random(5), ref.random(5))
    b = core_function("normal_n")(g, 6)
    np.testing.assert_array_equal(b, ref.standard_normal(6))
    np.testing.assert_array_equal(g.standard_normal(4), ref.standard_normal(4))
    idx = core_function("index_n")(g, 17, 9)
    np.testing.assert_array_equal(idx, np.minimum((ref.random(9) * 17).astype(np.int64), 16))
    np.testing.assert_array_equal(g.random(3), ref.random(3))
    # Philox keeps arrays in its state dict, so compare element-wise (plain == is ambiguous).
    np.testing.assert_equal(g.bit_generator.state, ref.bit_generator.state)


def test_restoring_state_replays_the_cpp_draws(make_generator):
    g = make_generator()
    state = g.bit_generator.state
    first = core_function("uniform_n")(g, 10)
    g.bit_generator.state = state
    np.testing.assert_array_equal(core_function("uniform_n")(g, 10), first)
    g.bit_generator.state = state
    np.testing.assert_array_equal(g.random(10), first)  # ... and Python replays them too
    g.bit_generator.state = state
    normals = core_function("normal_n")(g, 10)
    g.bit_generator.state = state
    np.testing.assert_array_equal(core_function("normal_n")(g, 10), normals)
