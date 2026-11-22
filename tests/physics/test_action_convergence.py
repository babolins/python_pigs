"""Time-step convergence: the energy error scales as tau^2 (primitive) and tau^6 or better
(extrapolated)."""

import pytest

pytestmark = [pytest.mark.slow, pytest.mark.skip(reason="not implemented yet")]


def test_primitive_tau_squared():
    """The primitive action's energy error on a quartic oscillator scales as tau^2."""


def test_extrapolated_high_order():
    """The extrapolated action's energy error scales as tau^6 or better."""


def test_beta_convergence():
    """E(beta) converges exponentially to E_0 with gap E_1 - E_0."""
