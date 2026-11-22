"""Observable protocol.

Observables are called once per sweep, so they may be plain NumPy code (use ``@njit``
inside if they are expensive). They receive a read-only
:class:`~pigs.path.PathView` and return an array of fixed shape; the framework does the
block averaging.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np

if TYPE_CHECKING:
    from pigs.path import PathView, TimeGrid
    from pigs.simulation import Simulation
    from pigs.system import System


@runtime_checkable
class Observable(Protocol):
    """What the framework requires of an observable."""

    # Read-only members: the framework only reads them, so a plain class attribute such as
    # ``shape = (3,)`` satisfies the protocol.

    @property
    def name(self) -> str:
        """Unique key in :attr:`BlockResult.means`."""
        ...

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of the array returned by :meth:`measure`."""
        ...

    def measure(self, view: PathView) -> np.ndarray:
        """Return one sample (an array of shape :attr:`shape`)."""
        ...


class ObservableBase:
    """Optional convenience base class.

    :meth:`bind` is called once by the simulation before sampling starts, so built-in
    observables can fetch what they need (system, grid, trial-function kernels) and fix
    their shape. Subclasses override :meth:`measure`.
    """

    name: str = ""
    shape: tuple[int, ...] = ()
    #: Set to ``False`` for observables that remain valid on open (cut) paths; reserved
    #: for the future broken-path support (ARCHITECTURE.md §12).
    requires_closed: bool = True

    def bind(self, simulation: Simulation, system: System, grid: TimeGrid) -> None:
        """Hook called once before sampling."""

    def measure(self, view: PathView) -> np.ndarray:
        raise NotImplementedError
