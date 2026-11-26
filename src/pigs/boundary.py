"""Boundary conditions for translational coordinates (orientations are unaffected).

Each boundary defines two ``@njit`` kernels: ``min_image(d, a)``, the minimum image of
one coordinate difference ``d`` in dimension ``a``, and ``wrap(x)`` (in place). From
``min_image`` the vector kernel ``displacement(xi, xj, out)`` is derived, in one place
for every boundary. Every geometric quantity in the library (pair potentials,
free-particle links, bridge midpoints, observables) goes through one of the two, so user
code never handles periodicity. Hot kernels use ``min_image`` component by component, so
they need no scratch vector (a heap allocation in Numba).

For Python-side code (initial conditions, observables), :meth:`Boundary.displacement` and
:meth:`Boundary.wrapped` apply the same compiled kernels to arrays of coordinates,
broadcasting over leading axes. A boundary is therefore defined by its two kernels alone.
"""

from __future__ import annotations

import functools
import math
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from numba import njit
from numpy.typing import ArrayLike

from pigs._validation import as_count


class BoundaryKernels(NamedTuple):
    """Compiled boundary kernels."""

    min_image: Callable  # (d, a) -> float: minimum image of difference d in dimension a
    displacement: Callable  # (xi, xj, out) -> None: min_image of xi - xj, componentwise
    wrap: Callable  # (x) -> None, in place
    box: np.ndarray  # (ndim,) box lengths, inf for an open dimension


class _Compiled(NamedTuple):
    """The kernels plus loops applying them to every row of an ``(n, d)`` array."""

    kernels: BoundaryKernels
    displacement_rows: Callable  # (xi (n, d), xj (n, d), out (n, d)) -> None
    wrap_rows: Callable  # (x (n, d)) -> None, in place


def _compile(min_image: Callable, wrap: Callable, box: np.ndarray) -> _Compiled:
    """Derive ``displacement`` from ``min_image`` for ``len(box)`` dimensions (a compile-time
    constant, so the loop unrolls), plus the row loops for Python callers."""
    ndim = box.shape[0]

    @njit(nogil=True)
    def displacement(xi: np.ndarray, xj: np.ndarray, out: np.ndarray) -> None:
        for a in range(ndim):
            out[a] = min_image(xi[a] - xj[a], a)

    @njit(nogil=True)
    def displacement_rows(xi: np.ndarray, xj: np.ndarray, out: np.ndarray) -> None:
        for n in range(xi.shape[0]):
            displacement(xi[n], xj[n], out[n])

    @njit(nogil=True)
    def wrap_rows(x: np.ndarray) -> None:
        for n in range(x.shape[0]):
            wrap(x[n])

    kernels = BoundaryKernels(min_image, displacement, wrap, box)
    return _Compiled(kernels, displacement_rows, wrap_rows)


#: Guards the per-instance kernel memo. Compiled kernels are immutable, so once built
#: they are shared freely, including between threads.
_COMPILE_LOCK = threading.Lock()


def _rows(x: np.ndarray) -> np.ndarray:
    """``x`` as a C-contiguous ``(n, d)`` array (a view when ``x`` is already contiguous)."""
    return np.ascontiguousarray(x).reshape(math.prod(x.shape[:-1]), x.shape[-1])


class Boundary(ABC):
    """Base class for boundary conditions.

    A subclass implements :meth:`_make_kernels`, :meth:`box_lengths` and
    :attr:`min_periodic_length`, and overrides :meth:`validate` if it constrains ``ndim``.
    """

    def validate(self, ndim: int) -> None:
        """Raise ``ValueError`` unless the boundary can describe ``ndim`` dimensions."""
        as_count(ndim, "ndim", 1)

    @abstractmethod
    def _make_kernels(self, ndim: int) -> _Compiled:
        """Build the kernels for an already validated ``ndim`` (called once per ``ndim``)."""

    def _compiled(self, ndim: int) -> _Compiled:
        self.validate(ndim)
        with _COMPILE_LOCK:
            # Set lazily, so subclasses need not call Boundary.__init__.
            memo: dict[int, _Compiled] | None = getattr(self, "_compiled_kernels", None)
            if memo is None:
                memo = self._compiled_kernels = {}
            if ndim not in memo:
                memo[ndim] = self._make_kernels(ndim)
            return memo[ndim]

    def build_kernels(self, ndim: int) -> BoundaryKernels:
        """Return compiled kernels for coordinates of dimension ``ndim``.

        The kernels are built once per boundary and ``ndim``, then reused: they are
        immutable, so every simulation sharing this boundary can share them.
        """
        return self._compiled(ndim).kernels

    @abstractmethod
    def box_lengths(self, ndim: int) -> np.ndarray:
        """Period of each dimension, a new array of shape ``(ndim,)``; ``inf`` for an open
        dimension. Raises ``ValueError`` if the boundary cannot describe ``ndim``
        dimensions."""

    def periodic_dims(self, ndim: int) -> np.ndarray:
        """Boolean array of shape ``(ndim,)``: which dimensions are periodic."""
        return np.isfinite(self.box_lengths(ndim))

    def displacement(self, xi: ArrayLike, xj: ArrayLike) -> np.ndarray:
        """The ``displacement`` kernel applied to arrays: the (minimum-image) ``xi - xj``,
        broadcast over leading axes; the last axis holds the coordinates."""
        xi, xj = np.asarray(xi, dtype=np.float64), np.asarray(xj, dtype=np.float64)
        shape = np.broadcast_shapes(xi.shape, xj.shape)
        # broadcast_to gives read-only views; broadcast_arrays' views warn when Numba
        # inspects their writeable flag.
        a, b = np.broadcast_to(xi, shape), np.broadcast_to(xj, shape)
        out = np.empty(shape)
        compiled = self._compiled(a.shape[-1] if a.ndim else 0)
        compiled.displacement_rows(_rows(a), _rows(b), _rows(out))
        return out

    def wrapped(self, x: ArrayLike) -> np.ndarray:
        """The ``wrap`` kernel applied to an array: a wrapped copy of ``x`` (last axis:
        coordinates)."""
        out = np.array(x, dtype=np.float64, order="C")
        compiled = self._compiled(out.shape[-1] if out.ndim else 0)
        compiled.wrap_rows(_rows(out))
        return out

    @property
    @abstractmethod
    def min_periodic_length(self) -> float:
        """Smallest periodic box length (``inf`` if no dimension is periodic). Used to
        check potential cutoffs (``<= L/2``) and link lengths (RMS bridge width
        ``<= L/4``)."""


@njit(nogil=True)
def _open_min_image(d: float, a: int) -> float:
    return d


@njit(nogil=True)
def _open_wrap(x: np.ndarray) -> None:
    pass


#: One build per ``ndim``, shared by every OpenBoundary.
_open_kernels = functools.cache(
    lambda ndim: _compile(_open_min_image, _open_wrap, np.full(ndim, math.inf))
)


class OpenBoundary(Boundary):
    """No boundary: plain difference and no wrapping.

    Something (an external potential or a decaying trial wavefunction) must confine the
    particles; otherwise there is no normalisable ground state and the centre of mass
    diffuses without bound.
    """

    def _make_kernels(self, ndim: int) -> _Compiled:
        return _open_kernels(ndim)

    def box_lengths(self, ndim: int) -> np.ndarray:
        self.validate(ndim)
        return np.full(ndim, math.inf)

    @property
    def min_periodic_length(self) -> float:
        return math.inf

    def __repr__(self) -> str:
        return "OpenBoundary()"


def _make_periodic_kernels(lengths: np.ndarray) -> _Compiled:
    """Kernels for box ``lengths`` (shape (d,)); ``inf`` entries are open dimensions."""
    periodic = np.isfinite(lengths)
    box = np.where(periodic, lengths, 1.0)  # placeholder 1.0 is never used
    ndim = lengths.shape[0]

    @njit(nogil=True)
    def min_image(d: float, a: int) -> float:
        if periodic[a]:
            # rint (half to even) is odd-symmetric, so min_image(-d) is exactly
            # -min_image(d), even at |d| = L/2.
            return d - box[a] * np.rint(d / box[a])
        return d

    @njit(nogil=True)
    def wrap(x: np.ndarray) -> None:
        for a in range(ndim):
            if periodic[a]:
                length = box[a]
                r = x[a] - length * np.floor(x[a] / length)
                # Rounding can leave r just below 0 or equal to L; both fixes are exact.
                if r < 0.0:
                    r += length
                if r >= length:
                    r -= length
                x[a] = r

    return _compile(min_image, wrap, lengths)


class PeriodicBox(Boundary):
    """Orthorhombic periodic box with minimum-image displacements.

    Stored coordinates are wrapped into ``[0, L_a)`` in every periodic dimension.
    Displacement components lie in ``[-L_a/2, L_a/2]``; at exactly ``L_a/2`` either sign
    may result, but ``displacement(xi, xj) == -displacement(xj, xi)`` always holds.

    Parameters
    ----------
    lengths
        Box length per dimension (a scalar applies to all of them). Each must be > 0;
        ``inf`` makes that dimension open, which gives slab or wire
        geometries.
    """

    def __init__(self, lengths: ArrayLike) -> None:
        arr = np.array(lengths, dtype=np.float64)
        if arr.ndim > 1 or arr.size == 0:
            raise ValueError(
                f"lengths must be a scalar or a non-empty 1-D array, got shape {arr.shape}"
            )
        if not np.all(arr > 0):  # also catches NaN
            raise ValueError(f"every box length must be > 0 (inf for open), got {arr}")
        arr.flags.writeable = False
        self._lengths = arr

    @property
    def lengths(self) -> np.ndarray:
        """Read-only box lengths as given: shape ``()`` for a scalar, else ``(d,)``."""
        return self._lengths

    def box_lengths(self, ndim: int) -> np.ndarray:
        """Lengths for ``ndim`` dimensions, a new array of shape ``(ndim,)`` (a scalar
        length is repeated). Raises ``ValueError`` if :attr:`lengths` is an array of a
        different length."""
        self.validate(ndim)
        return np.broadcast_to(self._lengths, (ndim,)).copy()

    def validate(self, ndim: int) -> None:
        ndim = as_count(ndim, "ndim", 1)
        if self._lengths.ndim == 1 and self._lengths.shape[0] != ndim:
            raise ValueError(f"PeriodicBox has {self._lengths.shape[0]} lengths but ndim is {ndim}")

    def _make_kernels(self, ndim: int) -> _Compiled:
        return _make_periodic_kernels(self.box_lengths(ndim))

    @property
    def min_periodic_length(self) -> float:
        return float(np.min(self._lengths))  # inf if no dimension is periodic

    def __repr__(self) -> str:
        return f"PeriodicBox({self._lengths.tolist()!r})"
