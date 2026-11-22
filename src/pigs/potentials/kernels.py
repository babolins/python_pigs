"""Energy-cache strategies and ΔV kernel factories (internal).

ΔV for moving particle ``p`` at slice ``s`` is ``particle_energy(new) - e_particle[s, p]``:
``N`` pair evaluations per proposal instead of the legacy ``2N``. On acceptance the other
particles' cache entries need the old pair values, which is what the strategies trade off.
See ARCHITECTURE.md §5.3.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Literal, NamedTuple

if TYPE_CHECKING:
    from pigs.boundary import BoundaryKernels
    from pigs.potentials.base import CustomPotential, Potential

#: ``"none"``: no per-particle cache (legacy behaviour, 2N evaluations per proposal).
#: ``"particle"``: cache e[s, p] (memory M*N); N evaluations, plus N on acceptance.
#: ``"pair"``: cache every pair term (memory M*N^2); N evaluations; small N only.
CacheStrategy = Literal["none", "particle", "pair"]


class EnergyKernels(NamedTuple):
    """Compiled energy kernels (``@njit``)."""

    #: ``(x_s, u_s, p, xp, up, species, params, pair_out) -> float``
    particle_energy: Callable
    #: ``(x_s, u_s, species, params, e_out) -> float``
    slice_energy: Callable
    #: ``(cache arrays..., s, p, pair_new, e_new) -> None``: update caches on acceptance.
    commit: Callable
    #: ``(path arrays..., species, params) -> float``: recompute all caches from scratch
    #: and return the maximum drift found.
    recompute: Callable


def make_energy_kernels(
    potential: Potential | CustomPotential,
    boundary: BoundaryKernels,
    strategy: CacheStrategy = "particle",
) -> EnergyKernels:
    """Build the energy kernels by closing over the potential's ``@njit`` functions
    (kernel-factory pattern, ARCHITECTURE.md §5.1)."""
    raise NotImplementedError


def drift_exceeds(old: float, new: float, *, rtol: float = 1e-8, atol: float = 1e-10) -> bool:
    """Drift test with absolute plus relative tolerance (the legacy check divided by V,
    B8)."""
    raise NotImplementedError
