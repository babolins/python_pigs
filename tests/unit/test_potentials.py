"""Tests for pigs.potentials."""

import pytest

pytestmark = pytest.mark.skip(reason="not implemented yet")


def test_user_njit_potential_is_inlined():
    """A user-supplied njit pair function compiles into the energy kernel."""


def test_params_change_without_recompile():
    """Changing params changes the energies without triggering a new compilation."""


def test_composition_sums_terms():
    """(A + B) gives the energy of A plus the energy of B."""


def test_builtin_potentials_values():
    """HarmonicTrap, QuarticTrap, ExternalField, DipoleDipole and CouplingTensor match their
    formulas."""


def test_check_potential_detects_asymmetry():
    """pigs.testing.check_potential raises for a pair term that is not symmetric."""


def test_custom_potential_escape_hatch():
    """A CustomPotential with user kernels runs through the energy cache."""
