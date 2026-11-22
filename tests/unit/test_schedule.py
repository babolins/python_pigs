"""Tests for pigs.moves.MoveSchedule."""

import pytest

pytestmark = pytest.mark.skip(reason="not implemented yet")


def test_selection_frequencies_match_weights():
    """Move selection frequencies match the normalised weights."""


def test_default_steps_per_sweep():
    """The default steps_per_sweep proposes every (particle, DOF, bead) about once."""


def test_validate_rejects_missing_dof():
    """A move on an absent DOF raises at validation."""


def test_frozen_dof_is_not_moved():
    """A DOF with no moves in the schedule keeps its coordinates unchanged."""
