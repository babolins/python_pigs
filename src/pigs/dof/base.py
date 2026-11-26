"""Degree-of-freedom interface."""

from __future__ import annotations

from abc import ABC, abstractmethod


class DegreeOfFreedom(ABC):
    """Base class for a degree of freedom: configuration that the C++ engine implements
    (``cpp/translation.h``, ``cpp/linear_rotor.h``).

    The engine's DOF kernels work on coordinates that are 1-D arrays of length
    :attr:`width`; ``p`` is the particle index and ``k`` a bisection level: a link at level
    ``k`` spans ``2**k`` slices, and a bridge midpoint at level ``k`` has its neighbours
    ``2**k`` slices away on each side. They are ``sample_near``, ``log_near_density``,
    ``sample_bridge``, ``log_bridge_density``, ``bridge_sigma``, ``link_sigma``,
    ``log_link``, ``sample_rigid``, ``apply_rigid`` and ``project``.

    Conventions shared by every DOF:

    - Kernels that produce a coordinate (``sample_near``, ``sample_bridge``,
      ``apply_rigid``) leave it on the manifold, wrapped or of unit length up to
      rounding, so moves never call ``project``. ``project`` removes accumulated drift
      (periodic renormalisation) and is idempotent.
    - The kernels never allocate.
    - A width ``sigma = 0`` is allowed: the proposal is then its centre, and
      ``log_bridge_density`` returns 0 (the forward and reverse densities of a
      deterministic proposal cancel).
    - A particle with a zero kinetic constant (``lam = 0`` or ``B = 0``) is infinitely
      heavy: its free link is a delta function, so its worldline must stay constant in
      imaginary time. Its ``bridge_sigma`` is 0 and its ``log_link`` is 0 for every
      link, so near and bridge moves leave it in place (up to rounding of the rotor
      midpoint), and only rigid moves, which keep a constant worldline constant, move it.

    Contracts the generic moves rely on for detailed balance:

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
