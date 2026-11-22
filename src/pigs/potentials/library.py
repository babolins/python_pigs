"""Built-in potentials. Each returns a :class:`~pigs.potentials.base.Potential` whose
parameters live in ``params`` (so they can be changed without recompiling)."""

from __future__ import annotations

import numpy as np

from pigs.potentials.base import Potential


class HarmonicTrap(Potential):
    """Isotropic harmonic trap ``V = k |x - center|^2 / 2``."""

    def __init__(self, k: float, center: np.ndarray | None = None) -> None:
        raise NotImplementedError


class QuarticTrap(Potential):
    """Quartic trap ``V = k * sum_a x_a^4``."""

    def __init__(self, k: float) -> None:
        raise NotImplementedError


class ExternalField(Potential):
    """Orientational coupling to a uniform field: ``V = -strength * (axis . u)``."""

    def __init__(self, strength: float, axis: np.ndarray | None = None) -> None:
        raise NotImplementedError


class DipoleDipole(Potential):
    """Point dipole-dipole interaction
    ``V = C/(4 pi) * (ui.uj - 3 (ui.rhat)(uj.rhat)) / r^3``.

    Parameters
    ----------
    strength
        ``C_dd``.
    fixed_axis
        If given, all dipoles are polarised along this axis and ``u`` is ignored (useful
        for translation-only models of polarised dipoles).
    """

    def __init__(self, strength: float, fixed_axis: np.ndarray | None = None) -> None:
        raise NotImplementedError


class CouplingTensor(Potential):
    """Orientational couplings through a precomputed tensor:
    ``V = sum_{i<j} u_i^T S_ij u_j + sum_i u_i^T S_ii u_i``.

    Covers lattice-pinned rotor models with precomputed lattice sums (the legacy
    ``triangular_lattice`` problem). ``tensor`` has shape ``(N, N, 3, 3)`` with
    ``S_ij = S_ji^T``. Positions are ignored, so translation is normally frozen.
    """

    def __init__(self, tensor: np.ndarray) -> None:
        raise NotImplementedError
