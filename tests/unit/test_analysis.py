"""Tests for pigs.analysis."""

import pytest

pytestmark = pytest.mark.skip(reason="not implemented yet")


def test_binning_on_ar1_process():
    """binning_analysis recovers the known error of an AR(1) series."""


def test_autocorrelation_time_ar1():
    """integrated_autocorrelation_time matches (1 + phi) / (1 - phi) / 2 for AR(1)."""


def test_jackknife_linear_estimator():
    """For the mean, the jackknife error equals the standard error."""


def test_combine_replicas():
    """The inverse-variance combination is correct."""
