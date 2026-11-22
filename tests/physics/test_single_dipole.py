"""Physics regression: a linear rotor in a field, -u cos(theta) (reference: exact diagonalisation in
the Y_lm basis)."""

import pytest

pytestmark = [pytest.mark.slow, pytest.mark.skip(reason="not implemented yet")]


def test_ground_state_energy():
    """E_0 matches exact diagonalisation for several u / B."""


def test_orientation_distribution():
    """<cos theta> and the cos(theta) histogram match the exact ground state."""
