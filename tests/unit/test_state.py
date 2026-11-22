"""Tests for checkpoint and restart (pigs.state, Simulation.get_state)."""

import pytest

pytestmark = pytest.mark.skip(reason="not implemented yet")


def test_state_is_plain_data():
    """get_state contains only arrays, scalars, strings and dicts (it can be pickled and saved with
    np.savez)."""


def test_restart_continues_identical_chain():
    """Running n sweeps equals running k sweeps, then get_state, set_state on a new Simulation, then
    n - k sweeps."""


def test_rng_state_roundtrip_all_bit_generators():
    """The RNG state round-trips for PCG64DXSM, Philox, SFC64 and MT19937."""


def test_incompatible_state_version_raises():
    """A state with a different STATE_VERSION is rejected."""
