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

import math
from typing import TYPE_CHECKING

import numpy as np
from numba import njit
from numpy.typing import ArrayLike

from pigs._validation import as_count, broadcast_per_particle, per_particle_parameter
from pigs.boundary import Boundary, OpenBoundary
from pigs.dof.base import DegreeOfFreedom, DOFKernels

if TYPE_CHECKING:
    from pigs.path import TimeGrid
    from pigs.system import System

#: Periodic images are added to the bridge density while their weight relative to the
#: minimum image, ``exp(-((nL)^2 - 2 nL |q|) / 2 sigma^2)``, exceeds ``exp(-40)``. The
#: density is then accurate to that relative precision at every point.
_IMAGE_EXPONENT = 40.0


class Translation(DegreeOfFreedom):
    """Translational DOF.

    Parameters
    ----------
    ndim
        Spatial dimension ``d``.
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
        ``lam = 0``, whose link is a delta; see :class:`DOFKernels`). Shared by the Numba
        and C++ kernels."""
        lam = self.lam_array(system.n_particles)
        level_taus = grid.tau * 2.0 ** np.arange(grid.max_level + 1)
        sigma_table = np.sqrt(lam[:, None] * level_taus[None, :])
        link_sigma_table = np.sqrt(2.0 * lam[:, None] * level_taus[None, :])
        with np.errstate(divide="ignore"):
            link_coef = np.where(lam[:, None] > 0, 0.25 / (lam[:, None] * level_taus), 0.0)
        return sigma_table, link_sigma_table, link_coef

    def build_kernels(self, grid: TimeGrid, system: System) -> DOFKernels:
        """Compile the kernels for this grid and system. Proposals are Gaussian: a
        displacement for ``sample_near``, the Brownian bridge for ``sample_bridge`` and
        a shift for ``sample_rigid``."""
        sigma_table, link_sigma_table, link_coef = self.tables(grid, system)
        lengths = self.boundary.box_lengths(self.ndim)
        periodic = np.isfinite(lengths)
        box = np.where(periodic, lengths, 1.0)  # placeholder 1.0 is never used
        boundary = self.boundary.build_kernels(self.ndim)
        min_image, wrap = boundary.min_image, boundary.wrap
        d = self.ndim
        # Every kernel works one coordinate at a time through min_image, so none needs a
        # scratch vector, and each reads a component before writing it (alias-safe).

        @njit(nogil=True)
        def sample_near(
            old: np.ndarray, sigma: float, rng: np.random.Generator, out: np.ndarray
        ) -> None:
            for i in range(d):
                out[i] = old[i] + sigma * rng.standard_normal()
            wrap(out)

        # ``sample_bridge``, ``log_bridge_density`` and ``log_link`` are ``inline="always"``:
        # a bisection move calls them for every midpoint, and a call that is not inlined
        # pays an atomic incref/decref per array argument (measured: 2.5x -> 1.8x of C).
        @njit(nogil=True, inline="always")
        def sample_bridge(
            a: np.ndarray, b: np.ndarray, sigma: float, rng: np.random.Generator, out: np.ndarray
        ) -> None:
            for i in range(d):
                mid = a[i] - 0.5 * min_image(a[i] - b[i], i)
                out[i] = mid + sigma * rng.standard_normal()
            wrap(out)

        @njit(nogil=True)
        def log_gaussian_component(q: float, i: int, inv: float) -> float:
            """Log density, up to a constant, of a wrapped Gaussian at minimum-image
            offset ``q`` in dimension ``i``; ``inv = 1 / (2 sigma^2)``."""
            value = -q * q * inv
            if periodic[i]:
                # Images q -+ nL relative to the minimum image q (|q| <= L/2, so both
                # exponents are >= 0). For |q| well inside L/2 the loop body never runs.
                length = box[i]
                aq = abs(q)
                images = 1.0
                shift = length
                while True:
                    near = shift * (shift - 2.0 * aq) * inv
                    if near > _IMAGE_EXPONENT:
                        break
                    images += math.exp(-near) + math.exp(-shift * (shift + 2.0 * aq) * inv)
                    shift += length
                value += math.log(images)
            return value

        @njit(nogil=True)
        def log_near_density(x: np.ndarray, centre: np.ndarray, sigma: float) -> float:
            if sigma == 0.0:
                return 0.0
            inv = 0.5 / (sigma * sigma)
            total = 0.0
            for i in range(d):
                total += log_gaussian_component(min_image(x[i] - centre[i], i), i, inv)
            return total

        @njit(nogil=True, inline="always")
        def log_bridge_density(x: np.ndarray, a: np.ndarray, b: np.ndarray, sigma: float) -> float:
            if sigma == 0.0:
                return 0.0
            inv = 0.5 / (sigma * sigma)
            total = 0.0
            for i in range(d):
                mid = a[i] - 0.5 * min_image(a[i] - b[i], i)
                total += log_gaussian_component(min_image(x[i] - mid, i), i, inv)
            return total

        @njit(nogil=True)
        def bridge_sigma(p: int, k: int) -> float:
            return sigma_table[p, k]

        @njit(nogil=True)
        def link_sigma(p: int, k: int) -> float:
            return link_sigma_table[p, k]

        @njit(nogil=True, inline="always")
        def log_link(a: np.ndarray, b: np.ndarray, p: int, k: int) -> float:
            coef = link_coef[p, k]
            if coef == 0.0:
                return 0.0
            s = 0.0
            for i in range(d):
                dr = min_image(a[i] - b[i], i)
                s += dr * dr
            return -coef * s

        @njit(nogil=True)
        def sample_rigid(sigma: float, rng: np.random.Generator, transform: np.ndarray) -> None:
            for i in range(d):
                transform[i] = sigma * rng.standard_normal()

        @njit(nogil=True)
        def apply_rigid(transform: np.ndarray, x: np.ndarray, out: np.ndarray) -> None:
            for i in range(d):
                out[i] = x[i] + transform[i]
            wrap(out)

        @njit(nogil=True)
        def project(x: np.ndarray) -> None:
            wrap(x)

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
        return f"Translation(ndim={self.ndim}, lam={self.lam!r}, boundary={self.boundary!r})"
