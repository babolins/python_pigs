"""Thread-safety and independence of simulations."""

import pytest

pytestmark = pytest.mark.skip(reason="not implemented yet")


def test_threads_same_seed_identical():
    """Two simulations with the same seed in two threads give bit-identical results."""


def test_threads_different_replicas_differ():
    """Different replicas give different chains."""


def test_no_module_level_mutable_state():
    """Building one simulation does not change another simulation's propagator tables or
    statistics."""


def test_kernels_release_gil():
    """Two threads finish in clearly less than twice the single-thread time."""
