"""Potential definitions.

User functions must be ``@numba.njit``-compilable and have these signatures::

    one_body(x, u, p, species_p, params) -> float
    pair(dr, ui, uj, i, j, species_i, species_j, params) -> float

``x``/``u`` are the position (length d) and orientation (length 3, or 0 if absent) of one
particle; ``dr`` is the minimum-image displacement ``x_i - x_j`` supplied by the boundary.
``pair`` must be symmetric under ``i <-> j`` (checked by
:func:`pigs.testing.check_potential`, not on every call). ``params`` is any
Numba-compatible object (float array, tuple of arrays, ...); it is passed at runtime, so
changing parameter values does not trigger recompilation.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


class Potential:
    """One-body plus pairwise potential built from user ``@njit`` functions.

    Parameters
    ----------
    one_body
        One-body term, or ``None``.
    pair
        Pair term, or ``None``.
    params
        Runtime parameters passed to both functions.
    name
        Optional label (used in diagnostics).
    cutoff
        Range of the pair term (``inf`` if unbounded). Used with ``images="minimum"``.
    images
        How the pair term treats periodic images. ``"minimum"`` (default): a short-range
        term evaluated at the minimum image only, so under periodic boundaries the
        simulation raises if ``cutoff > L_min / 2``. ``"included"``: the pair function
        is periodic in ``dr`` and already sums every image (for example a table built by
        :mod:`pigs.potentials.lattice_sums`), so no cutoff applies; only valid under
        periodic boundaries. Long-range interactions are split into a short-range
        minimum-image part and an image-summed long-range part, composed with ``+``
        (ARCHITECTURE.md §6.5).

    One-body terms receive wrapped absolute positions, so under periodic boundaries they
    must be periodic in the box length.

    Potentials compose with ``+``; the sum's parameters are the tuple of the operands'
    parameters, and it keeps each term's ``cutoff`` and ``images`` declaration, so each
    term is validated on its own.
    """

    def __init__(
        self,
        one_body: Callable | None = None,
        pair: Callable | None = None,
        params: Any = None,
        name: str | None = None,
        cutoff: float = float("inf"),
        images: str = "minimum",
    ) -> None:
        raise NotImplementedError

    def __add__(self, other: Potential) -> Potential:
        """Compose two potentials into one whose kernels sum both."""
        raise NotImplementedError


class CustomPotential:
    """Escape hatch for potentials that are not one-body + pairwise (many-body terms,
    neighbour lists). Long-range pair interactions do not need it: see ``images`` in
    :class:`Potential`.

    The user supplies the two kernels the energy cache needs directly::

        particle_energy(x_s, u_s, p, xp, up, species, params, pair_out) -> float
        slice_energy(x_s, u_s, species, params, e_out) -> float

    ``particle_energy`` returns the energy of particle ``p`` at proposed coordinates
    ``(xp, up)`` with all other particles at slice arrays ``(x_s, u_s)``, and writes the
    per-partner contributions into ``pair_out`` (needed to update the cache on
    acceptance). ``slice_energy`` returns the total slice energy and fills per-particle
    energies into ``e_out``.
    """

    def __init__(
        self,
        particle_energy: Callable,
        slice_energy: Callable,
        params: Any = None,
        name: str | None = None,
    ) -> None:
        raise NotImplementedError
