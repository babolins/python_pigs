"""Imaginary-time grid and path storage.

See ARCHITECTURE.md §4.1 and §4.3. Arrays are slice-major and C-contiguous so that the
dominant kernel (ΔV of one particle at one slice) reads all particles at a slice
contiguously.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from pigs._validation import as_int

if TYPE_CHECKING:
    from pigs.system import System

#: An initial condition: a single configuration ``(x0 (N, d), u0 (N, 3))`` replicated to
#: every slice, a full path ``(x (M, N, d), u (M, N, 3))``, or a callable
#: ``f(system, rng) -> (x0, u0)`` (which may also return a full path). An absent DOF takes a
#: zero-width array, e.g. ``np.zeros((N, 0))``.
InitialCondition = (
    tuple[np.ndarray, np.ndarray]
    | Callable[["System", np.random.Generator], tuple[np.ndarray, np.ndarray]]
)


@dataclass(frozen=True)
class TimeGrid:
    """Imaginary-time discretisation of a PIGS path.

    Parameters
    ----------
    beta
        Total projection time; finite and > 0.
    n_slices
        Number of beads ``M``; the time step is ``tau = beta / (M - 1)``. Must be odd and
        at least 3 so that a centre slice exists. Actions and moves add constraints (see
        :meth:`validate`): the primitive action needs only an odd ``M``; the extrapolated
        action needs ``(M - 1) % 8 == 0``; ``Bisection(levels=L)`` needs ``M - 1 >= 2**L``.

    Raises
    ------
    ValueError
        If ``beta`` is not finite and positive, or ``n_slices`` is even or below 3.
    TypeError
        If ``n_slices`` is not an integer.
    """

    beta: float
    n_slices: int

    def __post_init__(self) -> None:
        n_slices = as_int(self.n_slices, "n_slices")
        try:
            beta = float(self.beta)
        except (TypeError, ValueError):
            raise TypeError(f"beta must be a real number, not {self.beta!r}") from None
        if not (math.isfinite(beta) and beta > 0):
            raise ValueError(f"beta must be finite and > 0, got {beta}")
        object.__setattr__(self, "beta", beta)
        object.__setattr__(self, "n_slices", n_slices)
        self.validate()

    @property
    def tau(self) -> float:
        """Time step ``beta / (n_slices - 1)``."""
        return self.beta / (self.n_slices - 1)

    @property
    def center_slice(self) -> int:
        """0-based index of the centre slice, ``(n_slices - 1) // 2``."""
        return (self.n_slices - 1) // 2

    @property
    def max_level(self) -> int:
        """Largest bisection level ``k`` the grid can hold: the largest ``k`` with
        ``2**k <= n_slices - 1``. DOF kernels are built for levels ``0..max_level``."""
        return (self.n_slices - 1).bit_length() - 1

    def level_tau(self, k: int) -> float:
        """Time step at bisection spacing ``2**k``: ``2**k * tau``."""
        k = as_int(k, "k")
        if k < 0:
            raise ValueError(f"bisection level k must be >= 0, got {k}")
        return 2**k * self.tau

    def validate(self, *, link_multiple: int = 2, min_links: int = 1) -> None:
        """Raise ``ValueError`` unless ``n_slices - 1`` is a positive multiple of
        ``link_multiple`` and at least ``min_links``.

        Actions and moves call this with their own requirements, e.g. the extrapolated
        action requires ``link_multiple=8`` so the centre is a block boundary. The basic
        requirements (``n_slices`` odd and at least 3) are always checked as well. The
        message lists every violated requirement and suggests the nearest valid
        ``n_slices``.
        """
        link_multiple = as_int(link_multiple, "link_multiple")
        min_links = as_int(min_links, "min_links")
        if link_multiple < 1:
            raise ValueError(f"link_multiple must be >= 1, got {link_multiple}")
        if min_links < 1:
            raise ValueError(f"min_links must be >= 1, got {min_links}")

        m = self.n_slices
        links = m - 1
        problems = []
        if m < 3:
            problems.append("n_slices must be at least 3")
        if m % 2 == 0:
            problems.append("n_slices must be odd so that a centre slice exists")
        if link_multiple > 2 and links % link_multiple != 0:
            problems.append(
                f"the number of links, n_slices - 1 = {links}, must be a multiple of "
                f"{link_multiple}"
            )
        if links < min_links:
            problems.append(
                f"the number of links, n_slices - 1 = {links}, must be at least {min_links}"
            )
        if problems:
            nearest = " or ".join(map(str, _nearest_valid(m, link_multiple, min_links)))
            raise ValueError(
                f"invalid TimeGrid(beta={self.beta}, n_slices={m}): "
                + "; ".join(problems)
                + f". The nearest valid n_slices: {nearest}"
            )


def _nearest_valid(m: int, link_multiple: int, min_links: int) -> list[int]:
    """The valid slice counts nearest to ``m`` (two if they are equally near)."""
    step = math.lcm(2, link_multiple)
    lowest_links = max(2, min_links)
    first = 1 + step * -(-lowest_links // step)  # smallest valid M
    if m <= first:
        return [first]
    below = 1 + step * ((m - 1) // step)
    above = below if below == m else below + step
    if m - below < above - m:
        return [below]
    if above - m < m - below:
        return [above]
    return [below, above]


class Path:
    """Mutable path state owned by a :class:`~pigs.simulation.Simulation`.

    A new ``Path`` holds a valid but trivial configuration: every position at the origin,
    every orientation along ``+z`` and zero energies. Use :meth:`from_initial` to start
    from a chosen configuration. The energy arrays are filled by the energy cache
    (:mod:`pigs.potentials.kernels`), not here.

    Attributes
    ----------
    grid : TimeGrid
    system : System
    x : ndarray, shape (M, N, d)
        Translational coordinates, wrapped into the box under periodic boundaries.
    u : ndarray, shape (M, N, 3)
        Unit orientation vectors (trailing dimension 0 if rotation is absent).
    v_slice : ndarray, shape (M,)
        Total potential energy at each slice.
    e_particle : ndarray, shape (M, N)
        Per-particle energy cache (one-body + sum of pair terms); see
        :mod:`pigs.potentials.kernels`.

    All arrays are C-contiguous float64 (ARCHITECTURE.md §4.3).
    """

    def __init__(self, grid: TimeGrid, system: System) -> None:
        self.grid = grid
        self.system = system
        m, n = grid.n_slices, system.n_particles
        self.x = np.zeros((m, n, system.ndim))
        self.u = np.zeros((m, n, system.orientation_width))
        if system.orientation_width:
            self.u[..., 2] = 1.0
        self.v_slice = np.zeros(m)
        self.e_particle = np.zeros((m, n))

    @classmethod
    def from_initial(
        cls,
        grid: TimeGrid,
        system: System,
        initial: InitialCondition,
        rng: np.random.Generator,
    ) -> Path:
        """Build a path from an initial condition (see :data:`InitialCondition`).

        ``x`` and ``u`` may each be one configuration, shape ``(N, ·)``, replicated to
        every slice, or a full path, shape ``(M, N, ·)``, which is copied. A callable is
        called once as ``initial(system, rng)`` and may return either form. Positions are
        wrapped into the box and orientations normalised. Integer input is converted to
        float64.

        Raises
        ------
        TypeError
            If ``initial`` is not a pair or a callable returning one, or an array has a
            non-numeric (or bool or complex) dtype.
        ValueError
            For a wrong shape, a non-finite value, or an orientation of zero length.
        """
        if callable(initial):
            initial = initial(system, rng)
        if not (isinstance(initial, (tuple, list)) and len(initial) == 2):
            raise TypeError(
                "initial must be a pair (x, u) of arrays, or a callable f(system, rng) "
                f"returning one; got {type(initial).__name__}"
            )
        path = cls(grid, system)
        m, n = grid.n_slices, system.n_particles
        path.x[...] = _configuration(initial[0], "x", m, n, system.ndim)
        path.u[...] = _configuration(initial[1], "u", m, n, system.orientation_width)
        if system.translation is not None:
            path.x[...] = system.translation.boundary.wrapped(path.x)
        if system.orientation_width:
            norms = np.linalg.norm(path.u, axis=-1, keepdims=True)
            if np.any(norms == 0.0):
                s, p = np.argwhere(norms[..., 0] == 0.0)[0]
                raise ValueError(f"orientation u[{s}, {p}] has zero length")
            path.u /= norms
        return path

    def view(self) -> PathView:
        """Read-only view for observables."""
        return PathView(self)

    def copy_arrays(self) -> dict[str, np.ndarray]:
        """Copies of all arrays, for :meth:`Simulation.get_state`."""
        return {name: getattr(self, name).copy() for name in _ARRAYS}


_ARRAYS = ("x", "u", "v_slice", "e_particle")


def _configuration(value: object, name: str, m: int, n: int, width: int) -> np.ndarray:
    """Check one array of an initial condition; return it as float64 of shape ``(N, w)``
    or ``(M, N, w)``."""
    arr = np.asarray(value)
    if arr.dtype == np.bool_ or not (
        np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)
    ):
        raise TypeError(f"initial {name} must have a real numeric dtype, got dtype {arr.dtype}")
    if arr.shape not in ((n, width), (m, n, width)):
        raise ValueError(
            f"initial {name} has shape {arr.shape}; expected ({n}, {width}) for one "
            f"configuration or ({m}, {n}, {width}) for a full path"
        )
    arr = arr.astype(np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"initial {name} must be finite")
    return arr


def _read_only(arr: np.ndarray) -> np.ndarray:
    view = arr.view()
    view.flags.writeable = False
    return view


class PathView:
    """Read-only window onto a :class:`Path`, handed to observables once per sweep.

    Exposes non-writeable views ``x``, ``u``, ``v_slice`` plus the ``system`` and ``grid``.
    The views are live: they show the path as it is when read, not when the view was made.
    Positions are wrapped; use :meth:`displacement` and :meth:`unwrapped` for geometry.
    """

    def __init__(self, path: Path) -> None:
        self.system = path.system
        self.grid = path.grid
        self.x = _read_only(path.x)
        self.u = _read_only(path.u)
        self.v_slice = _read_only(path.v_slice)
        translation = self.system.translation
        self._boundary = None if translation is None else translation.boundary

    def center(self) -> tuple[np.ndarray, np.ndarray]:
        """``(x, u)`` at the centre slice, shapes ``(N, d)`` and ``(N, 3)``."""
        c = self.grid.center_slice
        return self.x[c], self.u[c]

    def ends(self) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
        """``((x0, u0), (xM, uM))`` at the two path ends, where the trial function sits."""
        return (self.x[0], self.u[0]), (self.x[-1], self.u[-1])

    def displacement(self, xi: np.ndarray, xj: np.ndarray) -> np.ndarray:
        """Boundary-aware displacement ``xi - xj`` (minimum image if periodic); works on
        single vectors or broadcast arrays of them."""
        if self._boundary is None:
            return np.subtract(xi, xj, dtype=np.float64)
        return self._boundary.displacement(xi, xj)

    def unwrapped(self) -> np.ndarray:
        """Continuous worldlines rebuilt from the minimum-image link vectors, shape
        ``(M, N, d)``, anchored so the centre slice equals the stored (wrapped) one.
        Identical to ``x`` for open boundaries. Returns a new, writeable array."""
        x = self.x
        y = x.copy()
        if self._boundary is None:
            return y
        periodic = self._boundary.periodic_dims(self.system.ndim)
        if not periodic.any():
            return y
        # Rebuild only the periodic dimensions; open ones are copied exactly.
        xp = x[..., periodic]
        links = self._boundary.displacement(x[1:], x[:-1])[..., periodic]
        c = self.grid.center_slice
        yp = np.empty_like(xp)
        yp[c] = xp[c]
        yp[c + 1 :] = xp[c] + np.cumsum(links[c:], axis=0)
        yp[:c] = xp[c] - np.cumsum(links[:c][::-1], axis=0)[::-1]
        y[..., periodic] = yp
        return y

    def slices(self, window: int) -> tuple[np.ndarray, np.ndarray]:
        """``(x, u)`` for the ``2 * window + 1`` slices around the centre (for averaging
        diagonal observables over central slices). Raises ``ValueError`` if
        ``2 * window + 1`` exceeds the number of slices."""
        window = as_int(window, "window")
        c = self.grid.center_slice
        if not 0 <= window <= c:
            raise ValueError(
                f"window must be in [0, {c}] for {self.grid.n_slices} slices, got {window}"
            )
        return self.x[c - window : c + window + 1], self.u[c - window : c + window + 1]
