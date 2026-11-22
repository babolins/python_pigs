"""Free linear-rotor propagator, tabulated as ``ln rho`` against ``cos(gamma)``.

    rho(cos g; tau) = sum_l (2l + 1) / (4 pi) * P_l(cos g) * exp(-B tau l (l + 1))

This is a density on the sphere (``int rho dOmega = 1``) for the angle ``g`` between the
two orientations of one link. The table and linear interpolation in ``cos(gamma)`` follow
the legacy code (near the peak ``ln rho ~ -(1 - cos g) / (2 B tau)`` is linear in
``cos g``), with two fixes:

- the series is truncated at ``lmax ~ sqrt(cutoff / (B tau))``, not ``cutoff / (B tau)``
  (legacy N1, P2);
- for small ``B tau`` the alternating series cancels in the tails, leaving rounding noise
  that the legacy hid with ``log(abs(.))``. Where the series cannot be trusted, ``ln rho``
  comes instead from an exact integral representation (:func:`log_density_integral`)
  that has no cancellation and is evaluated in the log domain, so it stays finite even
  where ``rho`` underflows.

Everything here is independent of user code, so the compiled helpers are cached on disk.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from numba import njit
from numpy.typing import ArrayLike

from pigs._validation import as_count

#: Default series cutoff: terms with ``B tau l(l+1)`` above this are dropped. The dropped
#: tail is then below ``exp(-cutoff)`` of the series at its peak.
DEFAULT_EXPONENT_CUTOFF = 40.0

#: The series is trusted where its estimated rounding error is below this fraction of its
#: value. The error is estimated as ``(lmax + 1) * eps * peak``: each Legendre value from
#: the Bonnet recursion carries an error of order ``l * eps``, and the terms are bounded
#: by their values at ``cos(gamma) = 1``, whose sum is the peak.
_SERIES_RTOL = 1e-10

#: Image terms and quadrature nodes whose exponent is below ``-_NEGLIGIBLE_EXPONENT`` are
#: skipped: they contribute less than ``exp(-60)`` relative to the integral.
_NEGLIGIBLE_EXPONENT = 60.0


def _check_B_tau(B_tau: float) -> float:
    B_tau = float(B_tau)
    if not (math.isfinite(B_tau) and B_tau > 0):
        raise ValueError(f"B_tau must be finite and > 0, got {B_tau}")
    return B_tau


def _clamped(cos_gamma: ArrayLike) -> np.ndarray:
    """``cos_gamma`` as a float64 array of any shape, clamped to ``[-1, 1]``."""
    return np.clip(np.asarray(cos_gamma, dtype=np.float64), -1.0, 1.0)


def required_lmax(B_tau: float, cutoff: float = DEFAULT_EXPONENT_CUTOFF) -> int:
    """Smallest ``l`` with ``B tau l (l + 1) >= cutoff``.

    This grows as ``sqrt(cutoff / (B tau))``; the legacy code used ``500 / (B tau)``.
    Raises ``ValueError`` unless ``B_tau`` and ``cutoff`` are finite and positive.
    """
    B_tau = _check_B_tau(B_tau)
    cutoff = float(cutoff)
    if not (math.isfinite(cutoff) and cutoff > 0):
        raise ValueError(f"cutoff must be finite and > 0, got {cutoff}")
    l = max(1, math.ceil((math.sqrt(1.0 + 4.0 * cutoff / B_tau) - 1.0) / 2.0))
    # The closed form can be off by one through rounding; settle it exactly.
    while B_tau * l * (l + 1) < cutoff:
        l += 1
    while l > 1 and B_tau * (l - 1) * l >= cutoff:
        l -= 1
    return l


@njit(nogil=True, cache=True)
def _series(c: np.ndarray, B_tau: float, lmax: int, out: np.ndarray) -> None:
    weights = np.empty(lmax + 1)
    peak = 0.0
    for l in range(lmax + 1):
        weights[l] = (2 * l + 1) * math.exp(-B_tau * l * (l + 1))
        peak += weights[l]
    floor = (lmax + 1) * 2.220446049250313e-16 * peak / _SERIES_RTOL
    for i in range(c.shape[0]):
        x = c[i]
        p_prev = 1.0
        p = x
        total = weights[0]
        for l in range(1, lmax + 1):
            total += weights[l] * p
            p_prev, p = p, ((2 * l + 1) * x * p - l * p_prev) / (l + 1)
        out[i] = math.log(total / (4.0 * math.pi)) if total > floor else math.nan


def log_density_series(cos_gamma: ArrayLike, B_tau: float, lmax: int) -> np.ndarray:
    """``ln rho`` from the Legendre series truncated after ``l = lmax`` (Bonnet recursion).

    Returns ``nan`` where the sum is not positive or is too small to be trusted against
    its rounding error, relative tolerance ``1e-10`` (see :data:`_SERIES_RTOL`). That
    happens in the tails for ``B tau`` below about 0.2. ``cos_gamma`` (any shape) is
    clamped to ``[-1, 1]``.
    """
    B_tau = _check_B_tau(B_tau)
    lmax = as_count(lmax, "lmax", 0)
    c = _clamped(cos_gamma)
    out = np.empty(c.shape)
    _series(c.ravel(), B_tau, lmax, out.reshape(-1))
    return out


@njit(nogil=True, cache=True)
def _integral(c: np.ndarray, B_tau: float, out: np.ndarray) -> None:
    s = B_tau
    two_pi = 2.0 * math.pi
    # Gauss–Chebyshev nodes. The integrand decays from its end point over a width of
    # about sqrt(2 s) in the node angle, so the node spacing pi / n stays well below it.
    n = math.ceil(6.0 / math.sqrt(s)) + 24
    # Images n_img with a lower bound on the exponent below the negligible threshold:
    # n_img <= -1 contributes at most exp(-pi^2 n^2 / s); n_img >= 2 at most
    # exp(-pi^2 n (n - 1) / s). n_img = 0 and 1 are always included.
    lo = -int(math.sqrt(_NEGLIGIBLE_EXPONENT * s) / math.pi)
    hi = 1
    while math.pi**2 * (hi + 1) * hi / s < _NEGLIGIBLE_EXPONENT:
        hi += 1
    log_prefactor = math.log(math.sqrt(two_pi) / (8.0 * math.pi**2)) + 0.25 * s - 1.5 * math.log(s)
    for i in range(c.shape[0]):
        ci = c[i]
        gamma = math.atan2(math.sqrt(max((1.0 - ci) * (1.0 + ci), 0.0)), ci)
        g2 = gamma * gamma
        total = 0.0
        for j in range(n):
            t = (j + 0.5) * math.pi / n
            # x = cos(phi) runs over [-1, c]; 1 + x and 1 - x are formed without
            # cancellation.
            one_plus_x = (1.0 + ci) * math.cos(0.5 * t) ** 2
            one_minus_x = (1.0 - ci) + (1.0 + ci) * math.sin(0.5 * t) ** 2
            phi = math.atan2(math.sqrt(one_plus_x * one_minus_x), 1.0 - one_minus_x)
            f = 0.0
            for m in range(lo, hi + 1):
                arg = phi - two_pi * m
                e = -(arg * arg - g2) / (4.0 * s)
                if e > -_NEGLIGIBLE_EXPONENT:
                    term = arg * math.exp(e)
                    f += term if m % 2 == 0 else -term
            total += f / math.sqrt(one_minus_x)
        out[i] = log_prefactor - g2 / (4.0 * s) + math.log(total * math.pi / n)


def log_density_integral(cos_gamma: ArrayLike, B_tau: float) -> np.ndarray:
    """``ln rho`` from an exact integral representation, valid for every ``B tau > 0``.

    The Mehler–Dirichlet integral for ``P_l`` and Poisson resummation of the sum over
    ``l`` give, with ``s = B tau`` and ``gamma`` the angle,

        rho = sqrt(2 pi) e^{s/4} / (8 pi^2 s^{3/2})
              * int_gamma^pi F(phi) / sqrt(cos gamma - cos phi) dphi,
        F(phi) = sum_n (-1)^n (phi - 2 pi n) exp(-(phi - 2 pi n)^2 / 4s).

    The dominant images (``n = 0, 1``) are positive, so nothing cancels; the factor
    ``exp(-gamma^2 / 4s)`` is taken out analytically, so the result is finite even where
    ``rho`` underflows. With ``x = cos phi`` the integral becomes a Gauss–Chebyshev
    quadrature. Its cost grows as ``1/sqrt(B tau)``, so it is used only where the series
    is unreliable. ``cos_gamma`` (any shape) is clamped to ``[-1, 1]``.
    """
    B_tau = _check_B_tau(B_tau)
    c = _clamped(cos_gamma)
    out = np.empty(c.shape)
    _integral(c.ravel(), B_tau, out.reshape(-1))
    return out


def log_density(
    cos_gamma: ArrayLike, B_tau: float, cutoff: float = DEFAULT_EXPONENT_CUTOFF
) -> np.ndarray:
    """``ln rho`` at ``cos_gamma`` (clamped to ``[-1, 1]``): the series truncated at
    ``required_lmax(B_tau, cutoff)`` where it is reliable, :func:`log_density_integral`
    elsewhere. Finite for every ``cos_gamma`` and every ``B tau > 0``."""
    c = _clamped(cos_gamma)
    out = log_density_series(c, B_tau, required_lmax(B_tau, cutoff))
    bad = np.isnan(out)
    if bad.any():
        out[bad] = log_density_integral(c[bad], B_tau)
    return out


@njit(nogil=True, cache=True)
def interpolate(row: np.ndarray, cos_gamma: float) -> float:
    """Linear interpolation in ``row``, tabulated on ``len(row)`` evenly spaced points over
    ``[-1, 1]`` (both ends included). ``cos_gamma`` is clamped to ``[-1, 1]``; ``nan``
    gives ``nan``."""
    n = row.shape[0]
    if cos_gamma >= 1.0:
        return row[-1]
    if cos_gamma != cos_gamma:
        return math.nan
    if cos_gamma <= -1.0:
        return row[0]
    t = (cos_gamma + 1.0) * (n - 1) * 0.5
    i = min(int(t), n - 2)
    return row[i] + (t - i) * (row[i + 1] - row[i])


class RotorPropagatorTable:
    """Tables of ``ln rho`` for a set of time steps at a single ``B``.

    Parameters
    ----------
    B
        Rotational constant; finite and > 0. (``B = 0`` has no table: the link is then a
        delta function, which :class:`~pigs.dof.LinearRotor` handles directly.)
    taus
        Time steps to tabulate, one per bisection level (``2**k * tau``); finite, > 0.
    n_bins
        Number of evenly spaced ``cos(gamma)`` points in ``[-1, 1]``, ends included
        (at least 2).

    The arrays are read-only, so a table can be shared freely once built.
    """

    def __init__(self, B: float, taus: ArrayLike, n_bins: int = 2000) -> None:
        B = float(B)
        if not (math.isfinite(B) and B > 0):
            raise ValueError(f"B must be finite and > 0, got {B}")
        taus_arr = np.array(taus, dtype=np.float64)
        if taus_arr.ndim != 1 or taus_arr.size == 0:
            raise ValueError(f"taus must be a non-empty 1-D array, got shape {taus_arr.shape}")
        if not np.all(np.isfinite(taus_arr) & (taus_arr > 0)):
            raise ValueError(f"taus must be finite and > 0, got {taus_arr}")
        n_bins = as_count(n_bins, "n_bins", 2)
        self.B = B
        self.taus = taus_arr
        self.cos_gamma = np.linspace(-1.0, 1.0, n_bins)
        self._table = np.stack([log_density(self.cos_gamma, B * tau) for tau in taus_arr])
        for arr in (self.taus, self.cos_gamma, self._table):
            arr.flags.writeable = False

    @property
    def table(self) -> np.ndarray:
        """``ln rho`` values, shape ``(len(taus), n_bins)``; row ``k`` is for ``taus[k]``."""
        return self._table

    def build_lookup(self) -> Callable:
        """Compile ``lookup(cos_gamma, k) -> ln rho`` with linear interpolation and
        clamping of ``cos_gamma`` to ``[-1, 1]``. ``k`` must index :attr:`taus`; it is
        not bounds-checked."""
        table = self._table

        @njit(nogil=True)
        def lookup(cos_gamma: float, k: int) -> float:
            return interpolate(table[k], cos_gamma)

        return lookup

    def __repr__(self) -> str:
        return (
            f"RotorPropagatorTable(B={self.B!r}, taus={self.taus.tolist()!r}, "
            f"n_bins={self.cos_gamma.size})"
        )
