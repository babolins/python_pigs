"""Lattice sums by Ewald summation (IMPLEMENTATION_PLAN step 3.4, ARCHITECTURE §6.5).

The sums of long-range interactions over periodic images are slowly convergent in two
dimensions (the neglected tail of a direct sum decays as ``2 pi / (A r_cut)``, which is
0.66% at N = 12 for the legacy cutoff, LEGACY_REVIEW N6) and only conditionally convergent
in three. Here they are computed by Ewald's method, with each series stopped by a bound
on its *whole* neglected tail. There is no truncated or direct-sum-only mode (plan §0.5).

Public functions
----------------
:func:`dipolar_lattice_sum`
    ``sum_R T(r + R)`` for the dipole tensor ``T(v) = (I - 3 v v^T / |v|^2) / |v|^3``.
:func:`dipolar_coupling_tensor`
    The ``(N, N, 3, 3)`` tensor of :class:`~pigs.potentials.library.CouplingTensor` for pinned
    dipoles on a lattice.

Method
------
The core is organised around the Coulomb kernel ``phi(r) = 1 / r``; the dipole tensor is
its second derivative, ``T = -grad grad phi`` (for ``v != 0``). With ``E = erfc(alpha r)``
and ``g = 2 alpha exp(-alpha^2 r^2) / sqrt(pi)``, split ``phi = E / r + erf(alpha r) / r``.

*Real space.* ``-grad grad (E / r) = B I - C v v^T / r^2`` with
``B = E / r^3 + g / r^2`` and ``C = 3 B + 2 alpha^2 g``, summed over the images ``v = r + R``
with ``v != 0``. Its operator norm is ``2 B + 2 alpha^2 g``.

*Reciprocal space.* The smooth part ``erf(alpha r) / r`` has the Fourier transform
``4 pi exp(-k^2 / 4 alpha^2) / k^2``; ``-grad grad`` multiplies it by ``k k^T``. With cell
measure ``V`` (area for a 2D lattice) and reciprocal vectors ``G``:

* 3D lattice: ``(4 pi / V) sum_{G != 0} (G G^T / G^2) exp(-G^2 / 4 alpha^2) cos(G . r)``.
* 2D lattice (sites in the plane ``z = 0``, field in 3D). The lattice sum of the smooth
  part at in-plane offset ``rho`` and height ``z`` is ``sum_G phi_G(z) cos(G . rho)``. With
  ``b = G / 2 alpha``, for ``G != 0``
  ``phi_G(z) = (pi / A G) [e^{G z} erfc(b + alpha z) + e^{-G z} erfc(b - alpha z)]``, and
  ``phi_0(z) = -(2 pi / A) [z erf(alpha z) + e^{-alpha^2 z^2} / (alpha sqrt(pi))]``
  (up to a constant, which no derivative sees). ``-grad grad`` at ``z = 0`` gives
  ``G_a G_b phi_G(0)`` in the plane, ``-phi_G''(0)`` for ``zz``, and nothing for ``xz`` and
  ``yz`` (``phi_G`` is even in ``z``). Written out, the in-plane block is
  ``(2 pi / A) sum_{G != 0} (G_a G_b / G) erfc(G / 2 alpha) cos(G . r)``, the ``zz`` element
  is ``sum_{G != 0} [-(2 pi G / A) erfc(G / 2 alpha) + (4 alpha sqrt(pi) / A)
  exp(-G^2 / 4 alpha^2)] cos(G . r) + 4 alpha sqrt(pi) / A``. The last term is the ``G = 0``
  term, which is finite in 2D; the trace of the 2D reciprocal part is the Gaussian
  charge density ``(4 alpha sqrt(pi) / A) sum_G exp(-G^2 / 4 alpha^2) cos(G . r)``.

*Self term.* When ``r`` is itself a lattice point the image ``v = 0`` is omitted, but the
reciprocal sum contains it: ``-grad grad [erf(alpha r) / r]`` at 0 is
``(4 alpha^3 / (3 sqrt(pi))) I``, which is subtracted.

*Surface term (3D lattices only).* The ``G = 0`` term of the 3D reciprocal sum depends on how
the conditionally convergent series is summed, i.e. on the shape and surroundings of the
sample. For a spherical sample the smooth part's real-space sum over a large sphere has the
``G = 0`` term ``(1/V) lim_{rho -> inf} integral_{|x| < rho} (-grad grad erf(alpha x) / x) d^3x``.
By Gauss's theorem ``integral grad_a grad_b phi = oint grad_a phi n_b dS``, and for large
``rho``, ``phi ~ 1 / x``, so the integral is ``-(4 pi / 3) delta_ab``: the ``G = 0`` term of
the sum of ``T`` is ``+(4 pi / 3V) I``.

* ``surface="vacuum"``: the sample is a sphere surrounded by vacuum; the sum is the limit of
  sums over growing spheres and equals ``tinfoil + (4 pi / 3V) I``. It is traceless (every
  ``T`` is). For a cubic lattice its self sum is exactly 0. Energy form: the
  de Leeuw-Perram-Smith term ``+ 2 pi |M|^2 / 3V`` for total moment ``M``.
* ``surface="tinfoil"``: the sample is surrounded by a perfect conductor; the ``G = 0``
  term is dropped, so the trace is ``-4 pi / V`` (the depolarising field of a
  uniform polarisation is cancelled).

*Truncation.* The real-space series is cut at ``|v| <= R_c`` and the reciprocal series at
``|G| <= G_c``. Each cutoff is the smallest one for which an integral bound on the *whole*
tail of the series is below ``tol / 2``. The bound sums the operator norms of the neglected
terms, which are decreasing functions ``f`` of ``|v|`` beyond a minimum radius. Each lattice
point owns a cell of measure ``V`` within a distance ``delta`` (half the longest diagonal of
the cell) of it, so
``sum_{|v| > R_c} f(|v|) <= (1/V) integral_{|x| > R_c - delta} f(|x| - delta) d^dx``,
which is a closed form in ``erfc`` after bounding ``f`` by a Gaussian times a constant
(``f <= 2.6 alpha^3 exp(-alpha^2 s^2)`` for ``s >= 3 / alpha`` in real space). The same
argument with the reciprocal lattice bounds the reciprocal tail. ``tol`` is relative to the
natural scale of the sum, ``V^-1`` (3D) or ``A^-3/2`` (2D), so it does not depend on the
unit of length. The truncation error is therefore bounded, not estimated from a single
term (the legacy mistake).

Extension to other orders
-------------------------
The same two series give the Coulomb lattice sums of any order. Replace the second derivative
by order ``k = 0`` (charge-charge; the sum needs a neutralising background, which is the
tinfoil ``G = 0`` rule), ``k = 1`` (charge-dipole) or ``k = 2`` (this module):

* real space: ``(-grad)^k [erfc(alpha r) / r]``, replacing the ``B I - C v v^T / r^2`` kernel
  (``_real_space_dipolar``);
* reciprocal space: multiply the transform by ``(i G)^k`` instead of ``G G^T``
  (``_reciprocal_dipolar``);
* the self term is the ``k``-th derivative at 0 of ``erf(alpha r) / r = (2 alpha / sqrt(pi))
  (1 - alpha^2 r^2 / 3 + ...)``: ``2 alpha / sqrt(pi)`` for ``k = 0``, none for ``k = 1``;
* the cutoff search (``_cutoffs``) needs a new Gaussian bound on the norm of those terms.

Nothing else (lattice handling, truncation search, chunking, surface handling) is specific
to dipoles. The same core will tabulate image-summed pair functions for moving particles
(roadmap R1).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["dipolar_coupling_tensor", "dipolar_lattice_sum"]

Surface = Literal["tinfoil", "vacuum"]

_erfc = np.vectorize(math.erfc, otypes=[np.float64])

# A point is on a lattice site if its reduced coordinates are integers to this tolerance.
_SITE_TOL = 1e-9
# Largest number of (point, image) pairs evaluated at once (memory ~ 200 bytes per pair).
_CHUNK_PAIRS = 250_000
# Real-space bound: ``2 / x^3 + 4 / (sqrt(pi) x^2) + 4 / sqrt(pi) <= _REAL_BOUND_CONST``
# for ``x = alpha s >= _REAL_BOUND_X0``.
_REAL_BOUND_X0 = 3.0
_REAL_BOUND_CONST = 2.6


@dataclass(frozen=True)
class _Lattice:
    """A 2D or 3D lattice embedded in 3D space.

    ``vectors`` and ``dual`` are ``(n, 3)`` with ``a_i . b_j = 2 pi delta_ij``; for a 2D
    lattice both lie in the plane ``z = 0``. ``measure`` is the area (2D) or volume (3D)
    of the unit cell.
    """

    vectors: NDArray[np.float64]
    dual: NDArray[np.float64]
    measure: float

    @property
    def dim(self) -> int:
        return self.vectors.shape[0]

    @property
    def scale(self) -> float:
        """Natural scale of a dipolar sum, ``V^-1`` (3D) or ``A^-3/2`` (2D)."""
        return 1.0 / self.measure if self.dim == 3 else self.measure**-1.5

    @property
    def default_alpha(self) -> float:
        """Balances the real- and reciprocal-space work: ``sqrt(pi)`` per cell length."""
        return math.sqrt(math.pi) / self.measure ** (1.0 / self.dim)


# ---------------------------------------------------------------------------------------
# Input handling
# ---------------------------------------------------------------------------------------


def _reduce_basis(vectors: np.ndarray) -> np.ndarray:
    """A pairwise size-reduced basis of the same lattice (Lagrange reduction in 2D).

    Replaces ``a_i -> a_i - round(a_i . a_j / a_j . a_j) a_j`` until no vector can be
    shortened by another. A lattice sum does not depend on the basis, but the cost of the
    sums does: a strongly sheared basis has a huge reciprocal cell and needs enormous
    index boxes.
    """
    a = vectors.copy()
    for _ in range(10_000):
        changed = False
        for i in range(a.shape[0]):
            for j in range(a.shape[0]):
                if i != j:
                    mu = round(float(a[i] @ a[j]) / float(a[j] @ a[j]))
                    if mu != 0:
                        a[i] -= mu * a[j]
                        changed = True
        if not changed:
            return a
    raise ValueError("could not reduce the lattice basis; pass a less skewed set of vectors")


def _as_lattice(lattice_vectors: ArrayLike, surface: str | None) -> _Lattice:
    """Validate the lattice vectors and ``surface``; build the :class:`_Lattice`."""
    a = np.array(lattice_vectors, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] not in (2, 3) or a.shape[1] not in (2, 3):
        raise ValueError(
            "lattice_vectors must have shape (2, 2), (2, 3) or (3, 3) (one vector per row), "
            f"got {a.shape}"
        )
    n = a.shape[0]
    if n == 3 and a.shape[1] != 3:
        raise ValueError(
            f"lattice_vectors: three lattice vectors need three components, got shape {a.shape}"
        )
    if not np.all(np.isfinite(a)):
        raise ValueError("lattice_vectors must be finite")
    if a.shape[1] == 2:
        a = np.column_stack([a, np.zeros(n)])
    elif n == 2 and np.any(a[:, 2] != 0.0):
        raise ValueError("a 2D lattice must lie in the z = 0 plane: z components must be 0")

    if n == 2:
        if surface is not None:
            raise ValueError(
                f"surface must be None for a 2D lattice (the sum converges absolutely), "
                f"got {surface!r}"
            )
        basis = a[:, :2]
    else:
        if surface not in ("tinfoil", "vacuum"):
            raise ValueError(
                "surface must be 'tinfoil' or 'vacuum' for a 3D lattice (the sum is "
                f"conditionally convergent), got {surface!r}"
            )
        basis = a
    lengths = np.linalg.norm(a, axis=1)
    if np.any(lengths == 0.0):
        raise ValueError("lattice vectors must be non-zero")
    det = float(np.linalg.det(basis))
    if abs(det) <= 1e-9 * float(np.prod(lengths)):
        raise ValueError("lattice vectors are linearly dependent (degenerate lattice)")
    a = _reduce_basis(a)
    basis = a[:, :2] if n == 2 else a
    dual = np.zeros((n, 3))
    dual[:, : basis.shape[1]] = 2.0 * math.pi * np.linalg.inv(basis).T
    return _Lattice(vectors=a, dual=dual, measure=abs(det))


def _as_points(points: ArrayLike, lattice: _Lattice, name: str, *, single: bool) -> np.ndarray:
    """``points`` as an ``(n, 3)`` float64 array (``single``: one point, given as a vector)."""
    p = np.array(points, dtype=np.float64)
    expected = "a vector of length 2 or 3" if single else "an array of shape (N, 2) or (N, 3)"
    if p.ndim != (1 if single else 2) or p.shape[-1] not in (2, 3) or p.size == 0:
        raise ValueError(f"{name} must be {expected}, got shape {p.shape}")
    if single:
        p = p[None, :]
    if not np.all(np.isfinite(p)):
        raise ValueError(f"{name} must be finite")
    if p.shape[1] == 2:
        if lattice.dim == 3:
            raise ValueError(f"{name} must have three components for a 3D lattice")
        p = np.column_stack([p, np.zeros(p.shape[0])])
    elif lattice.dim == 2 and np.any(p[:, 2] != 0.0):
        raise ValueError(f"{name} must lie in the lattice plane z = 0 for a 2D lattice")
    return p


def _check_tol_alpha(tol: float, alpha: float | None) -> None:
    if not (math.isfinite(tol) and 0.0 < tol < 1.0):
        raise ValueError(f"tol must be in (0, 1), got {tol}")
    if alpha is not None and not (math.isfinite(alpha) and alpha > 0.0):
        raise ValueError(f"alpha must be positive and finite, got {alpha}")


def _reduce_points(points: np.ndarray, lattice: _Lattice) -> tuple[np.ndarray, np.ndarray]:
    """Move each point into the home cell; flag the points that are lattice points.

    Returns ``(reduced, on_site)``; reduced lattice points are exactly zero.
    """
    frac = points @ lattice.dual.T / (2.0 * math.pi)  # (n, dim)
    nearest = np.round(frac)
    on_site = np.all(np.abs(frac - nearest) <= _SITE_TOL, axis=1)
    reduced = points - nearest @ lattice.vectors
    reduced[on_site] = 0.0
    return reduced, on_site


# ---------------------------------------------------------------------------------------
# Truncation: bounds on the whole neglected tails
# ---------------------------------------------------------------------------------------


def _cell_radius(vectors: np.ndarray) -> float:
    """Radius of the smallest ball around a lattice point containing its centred unit cell.

    The cell ``{sum_i t_i a_i, |t_i| <= 1/2}`` is a convex polytope; its farthest points from
    the centre are the vertices ``(1/2) sum_i +-a_i``.
    """
    signs = itertools.product((-1.0, 1.0), repeat=vectors.shape[0])
    return 0.5 * max(float(np.linalg.norm(np.array(s) @ vectors)) for s in signs)


def _gaussian_moments(a: float, eta: float) -> tuple[float, float, float]:
    """``I_k = integral_a^inf s^k exp(-eta^2 s^2) ds`` for ``k = 0, 1, 2``."""
    gauss = math.exp(-((eta * a) ** 2))
    erfc = math.erfc(eta * a)
    i0 = math.sqrt(math.pi) * erfc / (2.0 * eta)
    i1 = gauss / (2.0 * eta**2)
    i2 = a * gauss / (2.0 * eta**2) + math.sqrt(math.pi) * erfc / (4.0 * eta**3)
    return i0, i1, i2


def _real_tail_bound(radius: float, lattice: _Lattice, alpha: float) -> float:
    """Bound on ``sum_{|v| > radius} ||T_real(v)||`` over any shifted copy of the lattice.

    Valid for ``radius - 2 delta >= 3 / alpha`` (``delta`` is the cell radius, see the
    module docstring).
    """
    delta = _cell_radius(lattice.vectors)
    i0, i1, i2 = _gaussian_moments(radius - 2.0 * delta, alpha)
    const = _REAL_BOUND_CONST * alpha**3
    if lattice.dim == 3:
        return const * 4.0 * math.pi / lattice.measure * (i2 + 2.0 * delta * i1 + delta**2 * i0)
    return const * 2.0 * math.pi / lattice.measure * (i1 + delta * i0)


def _reciprocal_tail_bound(radius: float, lattice: _Lattice, alpha: float) -> float:
    """Bound on the sum of the norms of the reciprocal terms with ``0 < |G|``, ``> radius``.

    Valid for ``radius - 2 delta* >= 2 alpha`` (``delta*``: cell radius of the reciprocal
    lattice).
    """
    delta = _cell_radius(lattice.dual)
    i0, i1, i2 = _gaussian_moments(radius - 2.0 * delta, 0.5 / alpha)
    if lattice.dim == 3:
        return 2.0 / math.pi * (i2 + 2.0 * delta * i1 + delta**2 * i0)
    c = 2.0 * alpha / math.sqrt(math.pi)
    return i2 + (delta + c) * i1 + c * delta * i0


def _smallest_radius(tail: Callable[[float], float], lower: float, target: float) -> float:
    """Smallest ``R >= lower`` with ``tail(R) <= target``; ``tail`` decreases beyond ``lower``."""
    if tail(lower) <= target:
        return lower
    lo, hi = lower, 2.0 * lower
    for _ in range(200):
        if tail(hi) <= target:
            break
        lo, hi = hi, 2.0 * hi
    else:  # pragma: no cover - the tails decay faster than exponentially
        raise RuntimeError("could not find a cutoff radius")
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if tail(mid) <= target:
            hi = mid
        else:
            lo = mid
    return hi


def _cutoffs(lattice: _Lattice, alpha: float, tol: float) -> tuple[float, float]:
    """The real- and reciprocal-space cutoff radii ``(R_c, G_c)``.

    The neglected tail of each series is bounded by ``tol * scale / 2``.
    """
    target = 0.5 * tol * lattice.scale
    delta_real = _cell_radius(lattice.vectors)
    delta_recip = _cell_radius(lattice.dual)
    r_cut = _smallest_radius(
        lambda x: _real_tail_bound(x, lattice, alpha),
        2.0 * delta_real + _REAL_BOUND_X0 / alpha,
        target,
    )
    g_cut = _smallest_radius(
        lambda x: _reciprocal_tail_bound(x, lattice, alpha),
        2.0 * delta_recip + 2.0 * alpha,
        target,
    )
    return r_cut, g_cut


# ---------------------------------------------------------------------------------------
# The Ewald sums
# ---------------------------------------------------------------------------------------


def _lattice_points(
    basis: np.ndarray, dual: np.ndarray, radius: float, *, include_origin: bool
) -> np.ndarray:
    """All ``sum_i n_i basis_i`` of length ``<= radius`` as a ``(K, 3)`` array.

    ``dual`` is the reciprocal basis, which gives the bound ``|n_i| <= radius |dual_i| / 2 pi``
    on the integer coefficients of a vector of that length.
    """
    limits = np.ceil(radius * np.linalg.norm(dual, axis=1) / (2.0 * math.pi)).astype(int)
    axes = [np.arange(-m, m + 1) for m in limits]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, basis.shape[0])
    pts = grid @ basis
    keep = np.sum(pts**2, axis=1) <= radius**2 * (1.0 + 1e-12)
    if not include_origin:
        keep &= np.any(grid != 0, axis=1)
    return pts[keep]


def _real_space_dipolar(
    points: np.ndarray, images: np.ndarray, r_cut: float, alpha: float
) -> np.ndarray:
    """``sum_v (-grad grad)[erfc(alpha |v|) / |v|]`` for ``v = point + R``, ``0 < |v| <= r_cut``."""
    v = points[:, None, :] + images[None, :, :]  # (c, K, 3)
    r2 = np.sum(v * v, axis=2)
    inside = (r2 > 0.0) & (r2 <= r_cut**2)
    r2 = np.where(inside, r2, 1.0)
    r = np.sqrt(r2)
    erfc = _erfc(alpha * r)
    g = 2.0 * alpha / math.sqrt(math.pi) * np.exp(-((alpha * r) ** 2))
    b = np.where(inside, erfc / (r2 * r) + g / r2, 0.0)
    c = np.where(inside, 3.0 * b + 2.0 * alpha**2 * g, 0.0) / r2
    out = np.einsum("ck,cka,ckb->cab", c, v, v)
    return -out + b.sum(axis=1)[:, None, None] * np.eye(3)


def _reciprocal_dipolar(
    points: np.ndarray, recip: np.ndarray, lattice: _Lattice, alpha: float, surface: str | None
) -> np.ndarray:
    """``sum_G`` of the transform of ``erf(alpha r) / r`` times ``G G^T``, including ``G = 0``.

    ``recip`` holds the reciprocal vectors with ``0 < |G| <= G_c``. For the 3D ``G = 0`` term
    see the module docstring (``surface``).
    """
    g2 = np.sum(recip * recip, axis=1)
    g = np.sqrt(g2)
    cos = np.cos(points @ recip.T)  # (c, Kg)
    eye = np.eye(3)
    if lattice.dim == 3:
        weight = 4.0 * math.pi / lattice.measure * np.exp(-g2 / (4.0 * alpha**2)) / g2
        out = np.einsum("ck,ka,kb->cab", cos * weight, recip, recip)
        if surface == "vacuum":
            out += 4.0 * math.pi / (3.0 * lattice.measure) * eye
        return out
    area = lattice.measure
    erfc = _erfc(g / (2.0 * alpha))
    in_plane = 2.0 * math.pi / area * erfc / g
    out = np.einsum("ck,ka,kb->cab", cos * in_plane, recip, recip)
    gauss = 4.0 * alpha * math.sqrt(math.pi) / area * np.exp(-g2 / (4.0 * alpha**2))
    out[:, 2, 2] = cos @ (gauss - 2.0 * math.pi * g / area * erfc) + (
        4.0 * alpha * math.sqrt(math.pi) / area
    )
    return out


def _ewald_dipolar(
    points: np.ndarray,
    on_site: np.ndarray,
    lattice: _Lattice,
    *,
    surface: str | None,
    tol: float,
    alpha: float | None,
) -> np.ndarray:
    """``sum_R T(p + R)`` for reduced points; the image at ``v = 0`` is omitted for lattice
    points. Returns ``(n, 3, 3)``."""
    a = lattice.default_alpha if alpha is None else alpha
    r_cut, g_cut = _cutoffs(lattice, a, tol)
    reach = r_cut + float(np.max(np.linalg.norm(points, axis=1)))
    images = _lattice_points(lattice.vectors, lattice.dual, reach, include_origin=True)
    recip = _lattice_points(lattice.dual, lattice.vectors, g_cut, include_origin=False)
    chunk = max(1, _CHUNK_PAIRS // max(len(images), len(recip), 1))
    out = np.empty((points.shape[0], 3, 3))
    for start in range(0, points.shape[0], chunk):
        sl = slice(start, start + chunk)
        out[sl] = _real_space_dipolar(points[sl], images, r_cut, a)
        out[sl] += _reciprocal_dipolar(points[sl], recip, lattice, a, surface)
    # The reciprocal sum includes the (smooth) image at v = 0, which does not belong to the sum.
    out[on_site] -= 4.0 * a**3 / (3.0 * math.sqrt(math.pi)) * np.eye(3)
    return out


# ---------------------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------------------


def dipolar_lattice_sum(
    r: ArrayLike,
    lattice_vectors: ArrayLike,
    *,
    surface: Surface | None = None,
    tol: float = 1e-12,
    alpha: float | None = None,
) -> np.ndarray:
    """The dipolar lattice sum ``sum_R T(r + R)`` as a symmetric ``(3, 3)`` matrix.

    ``T(v) = (I - 3 v v^T / |v|^2) / |v|^3 = -grad grad (1/|v|)`` is the dipole tensor: the
    interaction energy of unit dipoles ``u_i`` at ``0`` and ``u_j`` at ``v`` is
    ``u_i . T(v) . u_j`` (in units where ``C_dd / 4 pi = 1``). The sum runs over every lattice
    vector ``R`` and omits the term with ``r + R == 0`` (so ``r = 0`` gives the self sum
    ``sum'_R T(R)``). It is computed by Ewald summation (see the module docstring), with both
    series truncated by a bound on the whole neglected tail.

    Parameters
    ----------
    r
        Field point, a vector of length 3 (length 2 is accepted for a 2D lattice and is
        embedded at ``z = 0``). For a 2D lattice it must lie in the plane ``z = 0``.
    lattice_vectors
        One lattice vector per row. Two vectors, shape ``(2, 2)`` or ``(2, 3)`` with zero
        ``z`` components, define a 2D lattice in the plane ``z = 0`` with a 3D dipole
        field; three vectors, shape ``(3, 3)``, define a 3D lattice.
    surface
        Required for a 3D lattice, whose sum is only conditionally convergent: ``"vacuum"``
        for the limit of spherical samples in vacuum (the usual Lorentz sum), or
        ``"tinfoil"`` for a spherical sample in a conductor, which differs from ``"vacuum"``
        by ``-(4 pi / 3V) I``. Must be ``None`` for a 2D lattice (absolutely convergent).
    tol
        Bound, relative to the natural scale of the sum (``1/V`` in 3D, ``A^-3/2`` in 2D),
        on the neglected tail of each of the real- and reciprocal-space series. The actual
        error is usually far smaller.
    alpha
        Ewald splitting parameter (inverse length). The result does not depend on it beyond
        ``tol``; the default balances the two series. Exposed for tests.

    Returns
    -------
    numpy.ndarray
        The ``(3, 3)`` sum. For a 2D lattice and ``r`` in the plane it is block diagonal
        (the ``xz`` and ``yz`` elements vanish) and traceless. In 3D the ``"vacuum"`` sum is
        traceless and the ``"tinfoil"`` sum has trace ``-4 pi / V``.

    Raises
    ------
    ValueError
        For wrong shapes, non-finite entries, linearly dependent lattice vectors, a
        ``surface`` that does not match the lattice dimension, or an invalid ``tol`` or
        ``alpha``.
    """
    _check_tol_alpha(tol, alpha)
    lattice = _as_lattice(lattice_vectors, surface)
    point = _as_points(r, lattice, "r", single=True)
    reduced, on_site = _reduce_points(point, lattice)
    return _ewald_dipolar(reduced, on_site, lattice, surface=surface, tol=tol, alpha=alpha)[0]


def dipolar_coupling_tensor(
    sites: ArrayLike,
    lattice_vectors: ArrayLike,
    *,
    strength: float = 1.0,
    surface: Surface | None = None,
    tol: float = 1e-12,
    alpha: float | None = None,
) -> np.ndarray:
    """The ``(N, N, 3, 3)`` tensor ``S`` of :class:`~pigs.potentials.library.CouplingTensor`
    for ``N`` pinned dipoles per cell of a periodic lattice.

    With ``C_dd = strength`` (the :class:`~pigs.potentials.library.DipoleDipole` convention,
    pair energy ``C_dd / 4 pi * u_i . T(r) . u_j``), the energy per cell of the infinite
    periodic system is ``sum_{i<j} u_i^T S_ij u_j + sum_i u_i^T S_ii u_i`` with

    * ``S_ij = strength / (4 pi) * dipolar_lattice_sum(r_i - r_j)`` for ``i != j``;
    * ``S_ii = strength / (4 pi) * dipolar_lattice_sum(0) / 2``: the factor 1/2 is because
      ``CouplingTensor`` counts each ``i`` once while the self-image energy is
      ``(1/2) sum'_R u . T(R) . u``.

    ``S_ij = S_ji^T`` and every block is symmetric.

    Parameters
    ----------
    sites
        ``(N, 2)`` or ``(N, 3)`` positions in the cell. For a 2D lattice they must lie in the
        plane ``z = 0``. No two may differ by a lattice vector.
    lattice_vectors, surface, tol, alpha
        As for :func:`dipolar_lattice_sum`.
    strength
        The dipolar coupling ``C_dd``.

    Raises
    ------
    ValueError
        As for :func:`dipolar_lattice_sum`, and for coincident sites (two sites equal or
        differing by a lattice vector), or a non-finite ``strength``.
    """
    _check_tol_alpha(tol, alpha)
    if not math.isfinite(strength):
        raise ValueError(f"strength must be finite, got {strength}")
    lattice = _as_lattice(lattice_vectors, surface)
    pos = _as_points(sites, lattice, "sites", single=False)
    n = pos.shape[0]
    first, second = np.triu_indices(n, k=1)
    separations, on_site = _reduce_points(pos[first] - pos[second], lattice)
    if np.any(on_site):
        k = int(np.argmax(on_site))
        raise ValueError(
            f"sites {first[k]} and {second[k]} coincide (they differ by a lattice vector)"
        )
    # Row 0 is the self sum (r = 0); the others are the distinct pairs.
    points = np.vstack([np.zeros((1, 3)), separations])
    flags = np.zeros(points.shape[0], dtype=bool)
    flags[0] = True
    sums = _ewald_dipolar(points, flags, lattice, surface=surface, tol=tol, alpha=alpha)
    prefactor = strength / (4.0 * math.pi)
    tensor = np.zeros((n, n, 3, 3))
    for i in range(n):
        tensor[i, i] = 0.5 * prefactor * sums[0]
    block = prefactor * sums[1:]
    tensor[first, second] = block
    tensor[second, first] = np.swapaxes(block, 1, 2)
    return tensor
