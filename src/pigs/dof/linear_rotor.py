"""Linear-rotor degree of freedom: a unit vector on the sphere S^2.

Kinetic term ``B L^2`` with ``B = hbar^2 / 2I`` (per particle). The free link is looked up
in a table built by the C++ engine (``cpp/rotor_propagator.cpp``).

Proposals take a Gaussian step in the tangent plane: they rotate a centre vector by a
Rayleigh angle ``theta`` (the length of a 2D Gaussian vector of per-component width
``sigma``, truncated at pi) about a uniformly random perpendicular axis. The density on
the sphere is ``exp(-theta^2 / 2 sigma^2) theta / sin(theta)``, up to a constant that
depends on ``sigma`` only. This is the small-angle form of free rotor diffusion, so with
``sigma = bridge_sigma`` the bridge is nearly exact: the free part of its acceptance is
0.98 or more for ``B t <= 0.1`` (a half-normal angle would give about 0.57). With
``sigma = link_sigma`` a draw around a neighbour approximates the free link.

The antipodal-neighbour case of the bridge is handled deterministically, and angles
cannot be NaN.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from pigs._validation import as_count, broadcast_per_particle, per_particle_parameter
from pigs.dof.base import DegreeOfFreedom

if TYPE_CHECKING:
    from pigs.path import TimeGrid


class RotorTables(NamedTuple):
    """Per-particle tables of a :class:`LinearRotor` build, built for the C++ engine."""

    #: ``(N, levels)`` bridge widths ``sqrt(B tau 2^k)`` (0 for ``B = 0``).
    sigma: np.ndarray
    #: ``(N, levels)`` free-link widths ``sqrt(2 B tau 2^k)``.
    link_sigma: np.ndarray
    #: ``(N,)`` index of each particle's table in :attr:`tables`, -1 for ``B = 0``.
    table_of: np.ndarray
    #: ``(n_distinct_B, levels, n_bins)`` of ``ln rho``; ``(1, levels, 2)`` zeros if no ``B > 0``.
    tables: np.ndarray


class LinearRotor(DegreeOfFreedom):
    """Linear-rotor DOF.

    Parameters
    ----------
    B
        Rotational constant ``hbar^2 / 2I``: scalar or per-particle array. ``B = 0`` is an
        infinitely heavy rotor whose orientation is constant in imaginary time (see
        :class:`~pigs.dof.DegreeOfFreedom`); it may be mixed with ``B > 0``.
    n_table_bins
        Number of ``cos(gamma)`` grid points in the propagator tables (at least 2).

    Raises
    ------
    ValueError
        If ``B`` is negative or not finite, ``B`` is not a scalar or 1-D array, or
        ``n_table_bins < 2``.
    """

    name = "rotation"

    def __init__(self, B: ArrayLike, *, n_table_bins: int = 2000) -> None:
        #: ``float`` for a scalar, else a read-only per-particle array.
        self.B = per_particle_parameter(B, "B")
        self.n_table_bins = as_count(n_table_bins, "n_table_bins", 2)

    @property
    def width(self) -> int:
        """Always 3 (unit vector)."""
        return 3

    @property
    def rigid_transform_size(self) -> int:
        """A rigid rotation is a flattened 3x3 rotation matrix."""
        return 9

    def B_array(self, n_particles: int) -> np.ndarray:
        """``B`` broadcast to a new per-particle float64 array. Raises ``ValueError`` if
        ``B`` is an array whose length is not ``n_particles``."""
        return broadcast_per_particle(self.B, n_particles, "B")

    def prepare_tables(
        self,
        grid: TimeGrid,
        n_particles: int,
        build_table: Callable[[float, np.ndarray, int], np.ndarray],
    ) -> RotorTables:
        """The width and propagator tables for ``grid``, one propagator table per distinct
        ``B > 0`` and bisection level. ``build_table(B, taus, n_bins)`` returns ``ln rho``
        of shape ``(len(taus), n_bins)`` (the C++ engine's builder)."""
        B = self.B_array(n_particles)
        level_taus = grid.tau * 2.0 ** np.arange(grid.max_level + 1)
        sigma = np.sqrt(B[:, None] * level_taus[None, :])
        link_sigma = np.sqrt(2.0 * B[:, None] * level_taus[None, :])
        distinct = np.unique(B[B > 0])
        # table_of[p] indexes tables, or is -1 for B = 0 (a delta link).
        table_of = np.full(n_particles, -1, dtype=np.int64)
        for i, b in enumerate(distinct):
            table_of[B == b] = i
        if distinct.size:
            tables = np.stack([build_table(b, level_taus, self.n_table_bins) for b in distinct])
        else:
            tables = np.zeros((1, level_taus.size, 2))  # never read
        return RotorTables(sigma, link_sigma, table_of, tables)

    def __repr__(self) -> str:
        return f"LinearRotor(B={self.B!r}, n_table_bins={self.n_table_bins})"
