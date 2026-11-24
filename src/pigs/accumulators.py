"""Block averaging of observables (ARCHITECTURE.md §6.7)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike

from pigs.observables.base import Observable


class BlockAccumulator:
    """Running means of each observable over the current block.

    Samples are converted to ``float64`` and summed; :meth:`means` divides by the number
    of samples.

    Parameters
    ----------
    observables
        Observables whose samples will be accumulated; only their ``name`` and ``shape``
        are used.

    Raises
    ------
    ValueError
        If two observables share a name.
    """

    def __init__(self, observables: Sequence[Observable]) -> None:
        self._shapes: dict[str, tuple[int, ...]] = {}
        for obs in observables:
            if obs.name in self._shapes:
                raise ValueError(f"duplicate observable name {obs.name!r}")
            self._shapes[obs.name] = tuple(obs.shape)
        self._sums: dict[str, np.ndarray] = {}
        self._n = 0
        self.reset()

    def reset(self) -> None:
        """Start a new block (no samples)."""
        self._sums = {name: np.zeros(shape) for name, shape in self._shapes.items()}
        self._n = 0

    def add(self, samples: Mapping[str, ArrayLike]) -> None:
        """Add one sample per observable (one sweep). Scalars, Python numbers and any
        numeric dtype are accepted and converted to ``float64``.

        Raises
        ------
        ValueError
            If the keys are not exactly the observable names, or a sample's shape is not
            its observable's ``shape`` exactly (naming the observable and both shapes;
            a scalar for a ``(1,)`` observable is a mismatch). Nothing is added in that
            case.
        """
        if set(samples) != set(self._shapes):
            raise ValueError(
                f"sample keys {sorted(samples)} do not match observables {sorted(self._shapes)}"
            )
        converted = {name: np.asarray(samples[name], dtype=np.float64) for name in self._shapes}
        for name, value in converted.items():
            if value.shape != self._shapes[name]:
                raise ValueError(
                    f"observable {name!r}: sample has shape {value.shape}, "
                    f"expected {self._shapes[name]}"
                )
        for name, value in converted.items():
            self._sums[name] += value
        self._n += 1

    @property
    def n_samples(self) -> int:
        """Samples added since construction or the last :meth:`reset`."""
        return self._n

    def means(self) -> dict[str, np.ndarray]:
        """Copies of the current block means (``float64``, each of its observable's
        shape).

        Raises
        ------
        RuntimeError
            If the block has no samples.
        """
        if self._n == 0:
            raise RuntimeError("no samples in the current block")
        return {name: total / self._n for name, total in self._sums.items()}

    def get_state(self) -> dict:
        """Plain-data state ``{"n_samples": int, "sums": {name: float64 array}}`` (copies),
        for checkpoints taken in the middle of a block by custom drivers."""
        return {"n_samples": self._n, "sums": {n: a.copy() for n, a in self._sums.items()}}

    def set_state(self, state: dict) -> None:
        """Restore a state from :meth:`get_state` (copying the arrays).

        Raises
        ------
        ValueError
            If the names or shapes in ``state`` do not match this accumulator.
        """
        sums = state["sums"]
        if set(sums) != set(self._shapes):
            raise ValueError(f"state names {sorted(sums)} do not match {sorted(self._shapes)}")
        new = {name: np.array(sums[name], dtype=np.float64) for name in self._shapes}
        for name, value in new.items():
            if value.shape != self._shapes[name]:
                raise ValueError(
                    f"observable {name!r}: state has shape {value.shape}, "
                    f"expected {self._shapes[name]}"
                )
        self._sums = new
        self._n = int(state["n_samples"])
