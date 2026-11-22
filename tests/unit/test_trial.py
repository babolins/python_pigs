"""Tests for pigs.trial."""

import pytest

pytestmark = pytest.mark.skip(reason="not implemented yet")


def test_constant_trial():
    """ConstantTrial gives a log ratio of 0 and a local kinetic energy of 0."""


def test_product_trial_log_ratio():
    """ProductTrial.log_ratio = f(new) - f(old) for the moved particle only."""


def test_builtin_kinetic_local_matches_finite_difference():
    """Gaussian, Exponential and FieldAlignedRotor pass pigs.testing.check_trial."""


def test_check_trial_detects_wrong_kinetic():
    """check_trial raises for an inconsistent kinetic_local."""
