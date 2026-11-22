"""Physics regression: two coupled 1D oscillators (the legacy int_1d_harmonic_oscillators problem;
exact solution in normal modes)."""

import pytest

pytestmark = [pytest.mark.slow, pytest.mark.skip(reason="not implemented yet")]


def test_ground_state_energy():
    """E_0 = (1 + sqrt(1 + 2 gamma^2)) / 2 in the legacy units."""
