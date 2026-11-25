"""Spherical harmonics and Clebsch–Gordan coefficients for the rotational observables.

Harmonics up to degree ``l_max`` are stored along one axis of length ``(l_max + 1)**2``,
at index ``l * l + l + m`` (:func:`harmonic_index`). The phase convention is
Condon–Shortley throughout, as in :func:`scipy.special.sph_harm_y`, and the Clebsch–Gordan
coefficients use the standard (Condon–Shortley) phase, so that the coupled product
``sum_{m1 m2} <l1 m1 l2 m2 | l m> Y_{l1 m1} Y_{l2 m2}`` transforms like ``Y_{lm}``.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import sph_harm_y


def harmonic_index(l: int, m: int) -> int:
    """Position of ``Y_lm`` along the harmonic axis: ``l * l + l + m``."""
    return l * l + l + m


def spherical_harmonics(l_max: int, u: np.ndarray) -> np.ndarray:
    """``Y_lm(u)`` for every ``l <= l_max`` and ``|m| <= l``.

    ``u`` has shape ``(..., 3)`` and holds unit vectors (not normalised here). Returns a
    complex array of shape ``(..., (l_max + 1)**2)``, indexed by :func:`harmonic_index`.
    """
    u = np.asarray(u, dtype=np.float64)
    theta = np.arccos(np.clip(u[..., 2], -1.0, 1.0))[..., None]
    phi = np.arctan2(u[..., 1], u[..., 0])[..., None]
    l = np.repeat(np.arange(l_max + 1), 2 * np.arange(l_max + 1) + 1)
    m = np.arange(l.size) - l * l - l
    return sph_harm_y(l, m, theta, phi)


def clebsch_gordan(l1: int, m1: int, l2: int, m2: int, l: int, m: int) -> float:
    """``<l1 m1 l2 m2 | l m>`` for integer angular momenta (Racah's formula).

    Zero unless ``m = m1 + m2``, every ``|m_i| <= l_i`` and ``|l1 - l2| <= l <= l1 + l2``.
    Exact to rounding for the small ``l`` used here (factorials of at most ``2 l_max + 1``).
    """
    if m != m1 + m2 or not abs(l1 - l2) <= l <= l1 + l2:
        return 0.0
    if abs(m1) > l1 or abs(m2) > l2 or abs(m) > l:
        return 0.0
    f = math.factorial
    pre = (2 * l + 1) * f(l + l1 - l2) * f(l - l1 + l2) * f(l1 + l2 - l) / f(l1 + l2 + l + 1)
    pre *= f(l + m) * f(l - m) * f(l1 - m1) * f(l1 + m1) * f(l2 - m2) * f(l2 + m2)
    total = 0.0
    for k in range(l1 + l2 - l + 1):
        args = (l1 + l2 - l - k, l1 - m1 - k, l2 + m2 - k, l - l2 + m1 + k, l - l1 - m2 + k)
        if min(args) < 0:
            continue
        denominator = f(k)
        for a in args:
            denominator *= f(a)
        total += (-1) ** k / denominator
    return math.sqrt(pre) * total
