"""Translational degree of freedom in ``d`` Euclidean dimensions.

Kinetic term ``-lam * nabla^2`` with ``lam = hbar^2 / 2m`` (per particle). The free link
is ``-|dr|^2 / (4 lam tau)`` with the minimum-image ``dr``; the bridge proposal is the
exact free-particle Brownian bridge, so with ``scale = 1`` the free part of the
acceptance cancels.

With ``sigma = link_sigma``, ``sample_near`` around a neighbour is the exact free link,
so a path-end move drawn that way also has no free part in its acceptance.

Under periodic boundaries a proposal is drawn as a Gaussian and then wrapped, so its
density is a sum over periodic images. ``log_near_density`` and ``log_bridge_density``
include every image that matters for the given width; the minimum image alone would be
wrong by up to a factor 2 near ``|dx| = L/2`` and break detailed balance for wide
proposals. (The exact cancellation above therefore holds while ``sigma << L``.)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from pigs._validation import as_count, broadcast_per_particle, per_particle_parameter
from pigs.boundary import Boundary, OpenBoundary
from pigs.dof.base import DegreeOfFreedom

if TYPE_CHECKING:
    from pigs.path import TimeGrid
    from pigs.system import System


class Translation(DegreeOfFreedom):
    """Translational DOF.

    Parameters
    ----------
    ndim
        Spatial dimension ``d``. Any ``d >= 1`` is accepted here, but a ``Simulation``
        (C++ engine) supports only 1, 2 or 3 and raises ``ValueError`` otherwise.
    lam
        ``hbar^2 / 2m``: scalar or per-particle array.
    boundary
        Boundary conditions (default: open). Checked against ``ndim`` here.

    Raises
    ------
    ValueError
        If ``ndim < 1``, ``lam`` is negative or not finite, ``lam`` is not a scalar or
        1-D array, or ``boundary`` cannot describe ``ndim`` dimensions.
    TypeError
        If ``ndim`` is not an integer or ``boundary`` is not a :class:`Boundary`.
    """

    name = "translation"

    def __init__(self, ndim: int, lam: ArrayLike, boundary: Boundary | None = None) -> None:
        self.ndim = as_count(ndim, "ndim", 1)
        #: ``float`` for a scalar, else a read-only per-particle array.
        self.lam = per_particle_parameter(lam, "lam")
        if boundary is None:
            boundary = OpenBoundary()
        if not isinstance(boundary, Boundary):
            raise TypeError(f"boundary must be a Boundary, not {type(boundary).__name__}")
        boundary.validate(self.ndim)
        self.boundary = boundary

    @property
    def width(self) -> int:
        """``ndim`` coordinates per bead."""
        return self.ndim

    @property
    def rigid_transform_size(self) -> int:
        """A rigid translation is a shift vector of length ``ndim``."""
        return self.ndim

    def lam_array(self, n_particles: int) -> np.ndarray:
        """``lam`` broadcast to a new per-particle float64 array. Raises ``ValueError`` if
        ``lam`` is an array whose length is not ``n_particles``."""
        return broadcast_per_particle(self.lam, n_particles, "lam")

    def tables(self, grid: TimeGrid, system: System) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(sigma_table, link_sigma_table, link_coef)``, each ``(N, max_level + 1)``:
        ``sqrt(lam 2^k tau)``, ``sqrt(2 lam 2^k tau)`` and ``1 / (4 lam 2^k tau)`` (0 for
        ``lam = 0``, whose link is a delta; see :class:`~pigs.dof.DegreeOfFreedom`). Used
        by the C++ kernels."""
        lam = self.lam_array(system.n_particles)
        level_taus = grid.tau * 2.0 ** np.arange(grid.max_level + 1)
        sigma_table = np.sqrt(lam[:, None] * level_taus[None, :])
        link_sigma_table = np.sqrt(2.0 * lam[:, None] * level_taus[None, :])
        with np.errstate(divide="ignore"):
            link_coef = np.where(lam[:, None] > 0, 0.25 / (lam[:, None] * level_taus), 0.0)
        return sigma_table, link_sigma_table, link_coef

    def __repr__(self) -> str:
        return f"Translation(ndim={self.ndim}, lam={self.lam!r}, boundary={self.boundary!r})"
