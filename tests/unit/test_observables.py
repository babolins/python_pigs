"""Tests for pigs.observables."""

import pytest

pytestmark = pytest.mark.skip(reason="not implemented yet")


def test_mixed_energy_on_exact_trial():
    """With Psi_T equal to the exact ground state, E_mix equals E_0 on every sample (zero
    variance)."""


def test_pair_correlation_ideal_gas():
    """g(r) -> 1 for uniformly random positions in a periodic box."""


def test_radial_density_normalization():
    """The radial density integrates to N."""


def test_polarization_and_histogram():
    """Polarization and the cos(theta) histogram agree for fixed configurations."""


def test_user_python_observable():
    """A plain-Python Observable is accepted and averaged."""
