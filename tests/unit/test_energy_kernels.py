"""Tests for pigs.potentials.kernels."""

import pytest

pytestmark = pytest.mark.skip(reason="not implemented yet")


def test_particle_energy_matches_brute_force():
    """particle_energy equals the brute-force one-body plus pair sum."""


def test_cache_strategies_agree():
    """The none, particle and pair strategies give identical ΔV and caches after random accepted
    moves."""


def test_commit_keeps_cache_consistent():
    """After many commits, recompute() reports drift below tolerance."""


def test_drift_tolerance_handles_zero_energy():
    """drift_exceeds uses absolute plus relative tolerance, so V = 0 does not give NaN (legacy
    B8)."""
