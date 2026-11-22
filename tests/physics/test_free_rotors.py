"""Physics regression: free rotors with Psi_T = 1 (exact E_0 = 0, isotropic orientation)."""

import pytest

pytestmark = [pytest.mark.slow, pytest.mark.skip(reason="not implemented yet")]


def test_energy_is_zero():
    """E_mix = 0, and the orientation histogram is flat."""
