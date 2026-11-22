"""Plain-data simulation state for checkpoint and restart.

The state is a nested dict containing only NumPy arrays, Python scalars, strings and the
RNG's ``bit_generator.state`` dict, so any serialiser (pickle, npz, JSON plus arrays,
HDF5, ...) can store it. The library writes no files itself.
"""

from __future__ import annotations

from typing import Any

#: Bumped whenever the state layout changes.
STATE_VERSION = 1


def validate_state(state: dict[str, Any]) -> None:
    """Raise ``ValueError`` if ``state`` is malformed or has an incompatible version."""
    raise NotImplementedError


def rng_state(rng: Any) -> dict[str, Any]:
    """Snapshot a ``Generator``'s bit-generator state (works for every NumPy
    BitGenerator)."""
    raise NotImplementedError


def restore_rng_state(rng: Any, state: dict[str, Any]) -> None:
    """Restore a bit-generator state; the bit-generator type must match."""
    raise NotImplementedError
