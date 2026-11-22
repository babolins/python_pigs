"""Physics regression: harmonic oscillator (exact E_0 = d * omega / 2)."""

import pytest

pytestmark = [pytest.mark.slow, pytest.mark.skip(reason="not implemented yet")]


def test_ground_state_energy_3d():
    """A 3D isotropic oscillator with a Gaussian or exponential trial gives E_0 within error
    bars."""


def test_radial_density_matches_exact():
    """The centre-slice radial density matches |psi_0|^2."""
