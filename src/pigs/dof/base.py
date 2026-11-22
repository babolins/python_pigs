"""Degree-of-freedom interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from pigs.path import TimeGrid
    from pigs.system import System


class DOFKernels(NamedTuple):
    """Compiled kernels for one DOF; every field is an ``@njit(nogil=True)`` function.

    Coordinates are 1-D arrays of length :attr:`DegreeOfFreedom.width`; ``p`` is the
    particle index and ``k`` a bisection level: a link at level ``k`` spans ``2**k``
    slices, and a bridge midpoint at level ``k`` has its neighbours ``2**k`` slices away
    on each side. Kernels are built for ``k = 0 .. grid.max_level``; neither ``p`` nor
    ``k`` is bounds-checked.

    Conventions shared by every DOF:

    - Kernels that produce a coordinate (``sample_near``, ``sample_bridge``,
      ``apply_rigid``) leave it on the manifold, wrapped or of unit length up to
      rounding, so moves never call ``project``. ``project`` removes accumulated drift
      (periodic renormalisation) and is idempotent.
    - ``out`` may alias any input: every kernel reads what it needs before writing.
    - The kernels never allocate. A Numba heap allocation costs more than the arithmetic
      of a whole link (tests/unit/test_allocations.py enforces this).
    - A width ``sigma = 0`` is allowed: the proposal is then its centre, and
      ``log_bridge_density`` returns 0 (the forward and reverse densities of a
      deterministic proposal cancel).
    - A particle with a zero kinetic constant (``lam = 0`` or ``B = 0``) is infinitely
      heavy: its free link is a delta function, so its worldline must stay constant in
      imaginary time. Its ``bridge_sigma`` is 0 and its ``log_link`` is 0 for every
      link, so near and bridge moves leave it in place (up to rounding of the rotor
      midpoint), and only rigid moves, which keep a constant worldline constant, move it.

    Contracts the generic moves rely on for detailed balance (ARCHITECTURE.md §6.1):

    1. ``sample_near`` is symmetric: the density of ``old -> new`` equals that of
       ``new -> old``. ``log_near_density`` is exactly its log density, including
       Jacobians, up to a constant that depends on ``sigma`` only. Single-bead moves rely
       on the symmetry; path-end moves, which draw around a *neighbour* rather than the
       old bead, use the density.
    2. ``log_bridge_density`` is exactly the log density of ``sample_bridge``, including
       Jacobians. Dropped constants may depend on ``sigma`` only, not on ``a`` or ``b``.
    3. ``apply_rigid`` leaves ``log_link`` of every link unchanged, and ``sample_rigid``
       proposes a transform and its inverse with equal probability.
    """

    #: ``(old, sigma, rng, out) -> None``: symmetric proposal around ``old``.
    sample_near: Callable
    #: ``(x, centre, sigma) -> float``: log density of :attr:`sample_near` around
    #: ``centre`` producing ``x``.
    log_near_density: Callable
    #: ``(a, b, sigma, rng, out) -> None``: draw a midpoint between neighbours ``a``, ``b``.
    sample_bridge: Callable
    #: ``(x, a, b, sigma) -> float``: log density of :attr:`sample_bridge` producing ``x``.
    log_bridge_density: Callable
    #: ``(p, k) -> float``: natural bridge width for particle ``p`` at level ``k``.
    bridge_sigma: Callable
    #: ``(p, k) -> float``: natural width of a free link at level ``k``. ``sample_near``
    #: around a neighbour with this width is (close to) the free link, so a path-end move
    #: proposed that way keeps (nearly) all of the free part of its acceptance.
    link_sigma: Callable
    #: ``(a, b, p, k) -> float``: log free propagator for one link at level ``k``.
    log_link: Callable
    #: ``(sigma, rng, transform) -> None``: draw a rigid transformation into ``transform``.
    sample_rigid: Callable
    #: ``(transform, x, out) -> None``: apply a rigid transformation to one bead.
    apply_rigid: Callable
    #: ``(x) -> None``: map back onto the DOF's manifold in place (wrap / renormalise).
    project: Callable


class DegreeOfFreedom(ABC):
    """Base class for a degree of freedom."""

    #: Identifier used by moves to select this DOF ("translation", "rotation", ...).
    name: str

    @property
    @abstractmethod
    def width(self) -> int:
        """Number of coordinates per bead for this DOF."""

    @property
    @abstractmethod
    def rigid_transform_size(self) -> int:
        """Length of the flat array describing one rigid transformation."""

    @abstractmethod
    def build_kernels(self, grid: TimeGrid, system: System) -> DOFKernels:
        """Compile the kernel bundle for this grid and system (run once per simulation)."""
