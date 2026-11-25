"""Linear-rotor degree of freedom: a unit vector on the sphere S^2.

Kinetic term ``B L^2`` with ``B = hbar^2 / 2I`` (per particle). The free link is looked up
in a :class:`~pigs.dof.rotor_propagator.RotorPropagatorTable`.

Proposals take a Gaussian step in the tangent plane: they rotate a centre vector by a
Rayleigh angle ``theta`` (the length of a 2D Gaussian vector of per-component width
``sigma``, truncated at pi) about a uniformly random perpendicular axis. The density on
the sphere is ``exp(-theta^2 / 2 sigma^2) theta / sin(theta)``, up to a constant that
depends on ``sigma`` only. This is the small-angle form of free rotor diffusion, so with
``sigma = bridge_sigma`` the bridge is nearly exact: the free part of its acceptance is
0.98 or more for ``B t <= 0.1`` (a half-normal angle would give about 0.57). With
``sigma = link_sigma`` a draw around a neighbour approximates the free link.

The antipodal-neighbour case of the bridge is handled deterministically, and
angles come from :func:`~pigs._kernels.geometry.angle_between`, which cannot return NaN.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numba import njit
from numpy.typing import ArrayLike

from pigs._kernels.geometry import (
    Vec3,
    angle_between,
    normalized_midpoint,
    random_perpendicular_axis,
    rotate_about_axis,
    rotation_matrix,
    sample_truncated_angle,
    sample_truncated_rayleigh,
)
from pigs._validation import as_count, broadcast_per_particle, per_particle_parameter
from pigs.dof.base import DegreeOfFreedom, DOFKernels
from pigs.dof.rotor_propagator import RotorPropagatorTable, interpolate

if TYPE_CHECKING:
    from pigs.path import TimeGrid
    from pigs.system import System


@njit(nogil=True)
def _rotate_near(
    centre: np.ndarray | Vec3, sigma: float, rng: np.random.Generator, out: np.ndarray
) -> None:
    """Rotate ``centre`` by a truncated Rayleigh angle about a uniformly random
    perpendicular axis, into ``out`` (which may alias ``centre``): a Gaussian step in the
    tangent plane."""
    theta = sample_truncated_rayleigh(sigma, rng)
    rotate_about_axis(centre, random_perpendicular_axis(centre, rng), theta, out)


#: ``sin(theta)`` is floored here. The proposal density diverges like ``1/(pi - theta)``
#: opposite its centre, an integrable singularity hit with probability zero; the floor
#: keeps the log density finite (below ~690), so acceptance ratios never become
#: ``inf - inf``.
_MIN_SIN = 1e-300


@njit(nogil=True)
def _log_rotation_density(x: np.ndarray, centre: np.ndarray | Vec3, sigma: float) -> float:
    """Log density, up to a constant in ``sigma``, of :func:`_rotate_near` producing ``x``:
    ``-theta^2 / 2 sigma^2 + ln(theta / sin theta)``. Smooth at ``theta = 0``, where the
    second term tends to 0; 0 for ``sigma = 0``."""
    if sigma == 0.0:
        return 0.0
    theta = angle_between(x, centre)
    if theta < 1e-4:
        jacobian = theta * theta / 6.0  # ln(theta / sin theta), to rounding
    else:
        jacobian = math.log(theta) - math.log(max(math.sin(theta), _MIN_SIN))
    return -theta * theta / (2.0 * sigma * sigma) + jacobian


class RotorTables(NamedTuple):
    """Per-particle tables of a :class:`LinearRotor` build, shared by the Numba and C++ paths."""

    #: ``(N, levels)`` bridge widths ``sqrt(B tau 2^k)`` (0 for ``B = 0``).
    sigma: np.ndarray
    #: ``(N, levels)`` free-link widths ``sqrt(2 B tau 2^k)``.
    link_sigma: np.ndarray
    #: ``(N,)`` index of each particle's table in :attr:`tables`, -1 for ``B = 0``.
    table_of: np.ndarray
    #: ``(n_distinct_B, levels, n_bins)`` of ``ln rho``; ``(1, levels, 2)`` zeros if no ``B > 0``.
    tables: np.ndarray


def _python_table(B: float, taus: np.ndarray, n_bins: int) -> np.ndarray:
    return RotorPropagatorTable(B, taus, n_bins).table


class LinearRotor(DegreeOfFreedom):
    """Linear-rotor DOF.

    Parameters
    ----------
    B
        Rotational constant ``hbar^2 / 2I``: scalar or per-particle array. ``B = 0`` is an
        infinitely heavy rotor whose orientation is constant in imaginary time (see
        :class:`~pigs.dof.DOFKernels`); it may be mixed with ``B > 0``.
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
        build_table: Callable[[float, np.ndarray, int], np.ndarray] = _python_table,
    ) -> RotorTables:
        """The width and propagator tables for ``grid``, one propagator table per distinct
        ``B > 0`` and bisection level. ``build_table(B, taus, n_bins)`` returns ``ln rho``
        of shape ``(len(taus), n_bins)`` (default: :class:`RotorPropagatorTable`; the C++
        path passes its own builder)."""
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

    def build_kernels(self, grid: TimeGrid, system: System) -> DOFKernels:
        """Build one propagator table per (distinct B > 0, bisection level) and compile
        the kernels. The tables are frozen into the compiled kernels, so they belong to
        this build; there is no global cache. Rigid rotations have a uniformly random
        axis and a truncated half-normal angle."""
        sigma_table, link_sigma_table, table_of, tables = self.prepare_tables(
            grid, system.n_particles
        )

        @njit(nogil=True)
        def sample_near(
            old: np.ndarray, sigma: float, rng: np.random.Generator, out: np.ndarray
        ) -> None:
            _rotate_near(old, sigma, rng, out)

        @njit(nogil=True)
        def sample_bridge(
            a: np.ndarray, b: np.ndarray, sigma: float, rng: np.random.Generator, out: np.ndarray
        ) -> None:
            _rotate_near(normalized_midpoint(a, b), sigma, rng, out)

        @njit(nogil=True)
        def log_near_density(x: np.ndarray, centre: np.ndarray, sigma: float) -> float:
            return _log_rotation_density(x, centre, sigma)

        @njit(nogil=True)
        def log_bridge_density(x: np.ndarray, a: np.ndarray, b: np.ndarray, sigma: float) -> float:
            return _log_rotation_density(x, normalized_midpoint(a, b), sigma)

        @njit(nogil=True)
        def bridge_sigma(p: int, k: int) -> float:
            return sigma_table[p, k]

        @njit(nogil=True)
        def link_sigma(p: int, k: int) -> float:
            return link_sigma_table[p, k]

        @njit(nogil=True)
        def log_link(a: np.ndarray, b: np.ndarray, p: int, k: int) -> float:
            t = table_of[p]
            if t < 0:
                return 0.0
            return interpolate(tables[t, k], a[0] * b[0] + a[1] * b[1] + a[2] * b[2])

        @njit(nogil=True)
        def sample_rigid(sigma: float, rng: np.random.Generator, transform: np.ndarray) -> None:
            while True:  # a uniform axis: an isotropic Gaussian vector, normalised
                g0, g1, g2 = rng.standard_normal(), rng.standard_normal(), rng.standard_normal()
                norm = math.sqrt(g0 * g0 + g1 * g1 + g2 * g2)
                if norm > 1e-150:
                    break
            axis = (g0 / norm, g1 / norm, g2 / norm)
            rotation_matrix(axis, sample_truncated_angle(sigma, rng), transform.reshape((3, 3)))

        @njit(nogil=True)
        def apply_rigid(transform: np.ndarray, x: np.ndarray, out: np.ndarray) -> None:
            x0, x1, x2 = x[0], x[1], x[2]
            for i in range(3):
                out[i] = (
                    transform[3 * i] * x0 + transform[3 * i + 1] * x1 + transform[3 * i + 2] * x2
                )

        @njit(nogil=True)
        def project(x: np.ndarray) -> None:
            norm = math.sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2])
            for i in range(3):
                x[i] /= norm

        return DOFKernels(
            sample_near=sample_near,
            log_near_density=log_near_density,
            sample_bridge=sample_bridge,
            log_bridge_density=log_bridge_density,
            bridge_sigma=bridge_sigma,
            link_sigma=link_sigma,
            log_link=log_link,
            sample_rigid=sample_rigid,
            apply_rigid=apply_rigid,
            project=project,
        )

    def __repr__(self) -> str:
        return f"LinearRotor(B={self.B!r}, n_table_bins={self.n_table_bins})"
