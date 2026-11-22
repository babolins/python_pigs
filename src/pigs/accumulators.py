"""Block averaging of observables."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from pigs.observables.base import Observable


class BlockAccumulator:
    """Running means of each observable over the current block.

    Parameters
    ----------
    observables
        Observables whose samples will be accumulated (names must be unique).
    """

    def __init__(self, observables: Sequence[Observable]) -> None:
        raise NotImplementedError

    def reset(self) -> None:
        """Start a new block."""
        raise NotImplementedError

    def add(self, samples: dict[str, np.ndarray]) -> None:
        """Add one sample per observable (one sweep)."""
        raise NotImplementedError

    @property
    def n_samples(self) -> int:
        raise NotImplementedError

    def means(self) -> dict[str, np.ndarray]:
        """Copies of the current block means."""
        raise NotImplementedError

    def get_state(self) -> dict:
        """Plain-data state (for checkpoints taken in the middle of a block)."""
        raise NotImplementedError

    def set_state(self, state: dict) -> None:
        raise NotImplementedError
