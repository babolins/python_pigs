"""Tests for pigs.accumulators."""

import pytest

pytestmark = pytest.mark.skip(reason="not implemented yet")


def test_block_means():
    """Block means equal numpy means of the added samples."""


def test_reset():
    """reset starts a new block."""


def test_state_roundtrip():
    """get_state/set_state in the middle of a block preserves the means."""
