"""Plain-data simulation state for checkpoint and restart (ARCHITECTURE.md §7, legacy A7).

:meth:`Simulation.get_state <pigs.simulation.Simulation.get_state>` returns a **flat**
dict whose values are NumPy arrays, Python ``int``/``float`` or ``str``, so
``np.savez(file, **state)`` stores it without pickle, and ``set_state`` accepts what
``np.load(file)`` returns directly (any mapping; scalars and strings come back as 0-d
arrays). The library writes no files itself. Keys:

``"version"``
    :data:`STATE_VERSION` (``int``).
``"x"``, ``"u"``, ``"v_slice"``, ``"e_particle"``, ``"pair"``
    Copies of the path and energy-cache arrays (``"pair"`` is the pair cache, of shape
    ``(0, 0, 0)`` unless the strategy is ``"pair"``; it is stored and restored either
    way).
``"counts"``, ``"scales"``
    Move counters (``int64``, ``(n_moves, width)``) and scales (``float64``).
``"rng"``
    :func:`rng_state` of the generator (a JSON string).
``"sweeps_since_check"``, ``"blocks_done"``
    Sweeps counted towards the next periodic check, and completed production blocks
    (``int``).

Configuration keys (:data:`CONFIG_KEYS`), compared by ``set_state``:
``"n_particles"``, ``"n_slices"``, ``"ndim"``, ``"orientation_width"``
(``System.orientation_width``: 3, or 0 without rotation) (``int``),
``"cache"`` (the cache strategy), ``"moves"`` (move names joined with ``"|"``) and
``"bit_generator"`` (the bit-generator class name) (``str``).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import numpy as np

#: Bumped whenever the state layout changes.
STATE_VERSION = 1

#: Keys that describe the configuration rather than the chain.
CONFIG_KEYS = (
    "n_particles",
    "n_slices",
    "ndim",
    "orientation_width",
    "cache",
    "moves",
    "bit_generator",
)

#: Every key of a valid state.
STATE_KEYS = (
    "version",
    "x",
    "u",
    "v_slice",
    "e_particle",
    "pair",
    "counts",
    "scales",
    "rng",
    "sweeps_since_check",
    "blocks_done",
    *CONFIG_KEYS,
)


def validate_state(state: Mapping[str, Any]) -> None:
    """Raise ``ValueError`` if the mapping ``state`` does not have exactly :data:`STATE_KEYS`
    (naming the missing and unexpected keys), or its ``"version"`` is not
    :data:`STATE_VERSION` (naming both versions). Values may be 0-d arrays (as after
    ``np.load``)."""
    missing = [k for k in STATE_KEYS if k not in state]
    extra = [k for k in state if k not in STATE_KEYS]
    if missing or extra:
        raise ValueError(f"invalid state: missing keys {missing}, unexpected keys {extra}")
    version = int(state["version"])
    if version != STATE_VERSION:
        raise ValueError(f"state version {version} != supported version {STATE_VERSION}")


def rng_state(rng: np.random.Generator) -> str:
    """The generator's ``bit_generator.state`` as a JSON string (arrays become lists;
    Python's arbitrary-precision integers keep 128-bit states exact). Works for every
    NumPy bit generator (PCG64, PCG64DXSM, Philox, SFC64, MT19937)."""

    def default(obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(f"cannot serialise {type(obj).__name__}")

    return json.dumps(rng.bit_generator.state, default=default)


def restore_rng_state(rng: np.random.Generator, state: str) -> None:
    """Restore a state from :func:`rng_state` into ``rng``, after which it produces the
    same stream as the generator that was snapshotted.

    Raises
    ------
    ValueError
        If the state's bit-generator type differs from ``rng``'s (naming both).
    """
    saved = json.loads(state)
    name = type(rng.bit_generator).__name__
    if saved["bit_generator"] != name:
        raise ValueError(f"state is for bit generator {saved['bit_generator']}, not {name}")
    rng.bit_generator.state = saved
