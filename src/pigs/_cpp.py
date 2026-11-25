"""Python side of the C++ engine (``pigs._core``): builds C++ objects from pigs configuration.

Internal. During the port (phases B1-B3) the Numba engine is still the one ``Simulation``
uses; these builders give the tests the C++ implementation of the same components.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pigs.dof import LinearRotor, Translation
    from pigs.path import TimeGrid
    from pigs.system import System


def dof_kernels(dof: Translation | LinearRotor, grid: TimeGrid, system: System) -> Any:
    """The C++ kernels of ``dof`` for ``grid`` and ``system`` (``pigs._core.testing`` object
    with the :class:`~pigs.dof.DOFKernels` methods and the vectorised test helpers)."""
    from pigs.dof import LinearRotor, Translation

    if isinstance(dof, Translation):
        return _translation_kernels(dof, grid, system)
    if isinstance(dof, LinearRotor):
        return _rotor_kernels(dof, grid, system)
    raise TypeError(f"no C++ kernels for {type(dof).__name__}")


def _translation_kernels(dof: Translation, grid: TimeGrid, system: System) -> Any:
    """``pigs._core.testing.TranslationDOF`` for ``dof``. Raises ``ValueError`` unless
    ``ndim`` is 1, 2 or 3."""
    import importlib

    import numpy as np

    if dof.ndim not in (1, 2, 3):
        raise ValueError(f"the C++ translation DOF supports ndim 1, 2 or 3, not {dof.ndim}")
    lengths = dof.boundary.box_lengths(dof.ndim)
    periodic = np.isfinite(lengths)
    box = np.where(periodic, lengths, 1.0)
    tables = [np.ascontiguousarray(t, dtype=np.float64) for t in dof.tables(grid, system)]
    return importlib.import_module("pigs._core").testing.TranslationDOF(
        dof.ndim, box, periodic, *tables
    )


def _rotor_kernels(dof: LinearRotor, grid: TimeGrid, system: System) -> Any:
    """``pigs._core.testing.LinearRotorDOF`` for ``dof`` (team T3)."""
    import importlib

    import numpy as np

    core = importlib.import_module("pigs._core").testing

    def build_table(B: float, taus: np.ndarray, n_bins: int) -> np.ndarray:
        return core.rotor_propagator_table(B * taus, n_bins)

    t = dof.prepare_tables(grid, system.n_particles, build_table)
    return core.LinearRotorDOF(t.sigma, t.link_sigma, t.table_of, t.tables)
