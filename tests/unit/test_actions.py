"""Tests for pigs.action."""

import pytest

pytestmark = pytest.mark.skip(reason="not implemented yet")


def test_primitive_slice_weights():
    """Trapezoid weights are 1/2 at the ends and 1 elsewhere."""


def test_primitive_delta_matches_full_difference():
    """delta_coarse/delta_full equal S(new) - S(old) computed from scratch."""


def test_extrapolated_requires_multiple_of_8_links():
    """ExtrapolatedAction.validate rejects (M - 1) % 8 != 0."""


def test_extrapolated_reduces_to_exponent_for_constant_v():
    """For constant V, w = exp(-4 tau V) exactly (coefficients sum to 1)."""


def test_extrapolated_negative_weight_flag():
    """delta_full returns ok=False for a configuration with negative weight."""


def test_negative_current_weight_raises():
    """A negative weight for the current configuration raises with a diagnostic message (legacy
    B7)."""
