"""Detailed-balance tests: each move, alone, samples the known distribution."""

import pytest

pytestmark = pytest.mark.skip(reason="not implemented yet")


def test_single_bead_free_particle_bridge():
    """SingleBead on a free particle with fixed ends reproduces the Gaussian bead marginals."""


def test_bisection_free_particle_bridge():
    """Bisection (translation) on a free particle reproduces the exact bridge distribution."""


def test_bisection_free_rotor_bridge():
    """Bisection (rotation) on a free rotor reproduces rho-based bead marginals."""


def test_bisection_endpoint_with_trial():
    """Level-0 endpoint moves include the trial ratio: the end-bead marginal is correct for a
    harmonic trap."""


def test_rigid_move_in_external_field():
    """RigidMove alone samples the exact distribution of a classical (M = 1-like) worldline
    shift."""


def test_scale_does_not_change_distribution():
    """Different scale values give the same distribution, only different acceptance."""


def test_counters_are_int64():
    """MoveStats counters are int64 and level counters have length levels + 1 (legacy B4)."""
