"""Geometry kernels for unit vectors and rotations.

All kernels are ``@njit(nogil=True, cache=True)``: none of them depend on user code, so
they are compiled once and cached on disk. Input vectors are anything indexable with
``[0]``, ``[1]``, ``[2]``: length-3 float64 arrays, or the 3-tuples that the vector-valued
helpers return. Returning tuples instead of filling scratch arrays keeps the hot kernels
free of heap allocations, which Numba does not elide. Every kernel that writes to ``out``
reads its inputs first, so ``out`` may alias an input.
"""

from __future__ import annotations

import math
from typing import TypeAlias

import numpy as np
from numba import njit

#: A 3-vector returned by value (lives in registers, not on the heap).
Vec3: TypeAlias = tuple[float, float, float]

#: Below this norm ``a + b`` is treated as zero in :func:`normalized_midpoint`. For unit
#: inputs ``|a + b|`` is either exactly 0 or at least about one ulp (~1e-16), so the exact
#: value is immaterial; it only has to keep the division far from overflow.
_ANTIPODAL_NORM = 1e-150

#: Above this width :func:`sample_truncated_angle` samples uniformly on [0, pi] and
#: accepts with the Gaussian factor, instead of drawing half-normals and rejecting those
#: beyond pi. The two have equal acceptance rates at ``sigma = sqrt(2 pi)``.
_UNIFORM_PROPOSAL_SIGMA = math.sqrt(2.0 * math.pi)


@njit(nogil=True, cache=True)
def safe_acos(c: float) -> float:
    """``acos`` with its argument clamped to [-1, 1] (legacy B5)."""
    if c >= 1.0:
        return 0.0
    if c <= -1.0:
        return math.pi
    return math.acos(c)


@njit(nogil=True, cache=True)
def angle_between(a: np.ndarray | Vec3, b: np.ndarray | Vec3) -> float:
    """Angle in ``[0, pi]`` between 3-vectors ``a`` and ``b`` (any non-zero lengths).

    Computed as ``atan2(|a x b|, a . b)``, which is accurate everywhere, including near 0
    and pi where ``acos(a . b)`` loses half its digits, and never returns NaN for finite
    input (the concern of legacy B5).
    """
    c0 = a[1] * b[2] - a[2] * b[1]
    c1 = a[2] * b[0] - a[0] * b[2]
    c2 = a[0] * b[1] - a[1] * b[0]
    return math.atan2(
        math.sqrt(c0 * c0 + c1 * c1 + c2 * c2), a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    )


@njit(nogil=True, cache=True)
def perpendicular_basis(u: np.ndarray | Vec3) -> tuple[Vec3, Vec3]:
    """Deterministic orthonormal vectors ``(e1, e2)`` perpendicular to unit vector ``u``,
    with ``(u, e1, e2)`` right-handed (``e2 = u x e1``).

    ``e1`` is the Gram–Schmidt projection of the coordinate axis least aligned with ``u``,
    so the construction is well conditioned for every ``u``, including the coordinate axes.
    """
    u0, u1, u2 = u[0], u[1], u[2]
    a0, a1, a2 = abs(u0), abs(u1), abs(u2)
    if a0 <= a1 and a0 <= a2:
        r0, r1, r2 = 1.0, 0.0, 0.0
    elif a1 <= a2:
        r0, r1, r2 = 0.0, 1.0, 0.0
    else:
        r0, r1, r2 = 0.0, 0.0, 1.0
    d = r0 * u0 + r1 * u1 + r2 * u2
    p0, p1, p2 = r0 - d * u0, r1 - d * u1, r2 - d * u2
    n = math.sqrt(p0 * p0 + p1 * p1 + p2 * p2)  # >= sqrt(2/3) for unit u
    p0, p1, p2 = p0 / n, p1 / n, p2 / n
    q0 = u1 * p2 - u2 * p1
    q1 = u2 * p0 - u0 * p2
    q2 = u0 * p1 - u1 * p0
    m = math.sqrt(q0 * q0 + q1 * q1 + q2 * q2)
    return (p0, p1, p2), (q0 / m, q1 / m, q2 / m)


@njit(nogil=True, cache=True)
def random_perpendicular_axis(u: np.ndarray | Vec3, rng: np.random.Generator) -> Vec3:
    """Uniformly random unit vector perpendicular to unit vector ``u``.

    Draws exactly one uniform: the azimuth in the basis of :func:`perpendicular_basis`.
    """
    e1, e2 = perpendicular_basis(u)
    phi = 2.0 * math.pi * rng.random()
    c = math.cos(phi)
    s = math.sin(phi)
    return (c * e1[0] + s * e2[0], c * e1[1] + s * e2[1], c * e1[2] + s * e2[2])


@njit(nogil=True, cache=True)
def rotate_about_axis(
    v: np.ndarray | Vec3, axis: np.ndarray | Vec3, angle: float, out: np.ndarray
) -> None:
    """Rotate ``v`` by ``angle`` (right-handed) about the unit vector ``axis`` (Rodrigues).

    Equals ``rotation_matrix(axis, angle) @ v``. ``out`` may alias ``v``.
    """
    k0, k1, k2 = axis[0], axis[1], axis[2]
    v0, v1, v2 = v[0], v[1], v[2]
    c = math.cos(angle)
    s = math.sin(angle)
    kv = (k0 * v0 + k1 * v1 + k2 * v2) * (1.0 - c)
    out[0] = c * v0 + s * (k1 * v2 - k2 * v1) + kv * k0
    out[1] = c * v1 + s * (k2 * v0 - k0 * v2) + kv * k1
    out[2] = c * v2 + s * (k0 * v1 - k1 * v0) + kv * k2


@njit(nogil=True, cache=True)
def rotation_matrix(axis: np.ndarray | Vec3, angle: float, out: np.ndarray) -> None:
    """3x3 matrix ``R`` of the right-handed rotation by ``angle`` about the unit vector
    ``axis``, so that ``R @ v`` is the rotated ``v``. This is ``R`` itself, *not* its
    transpose (legacy B10). ``out`` has shape ``(3, 3)``."""
    k0, k1, k2 = axis[0], axis[1], axis[2]
    c = math.cos(angle)
    s = math.sin(angle)
    t = 1.0 - c
    out[0, 0] = c + t * k0 * k0
    out[0, 1] = t * k0 * k1 - s * k2
    out[0, 2] = t * k0 * k2 + s * k1
    out[1, 0] = t * k1 * k0 + s * k2
    out[1, 1] = c + t * k1 * k1
    out[1, 2] = t * k1 * k2 - s * k0
    out[2, 0] = t * k2 * k0 - s * k1
    out[2, 1] = t * k2 * k1 + s * k0
    out[2, 2] = c + t * k2 * k2


@njit(nogil=True, cache=True)
def sample_truncated_angle(sigma: float, rng: np.random.Generator) -> float:
    """``|N(0, sigma^2)|`` conditioned on being at most ``pi``.

    Exact for every ``sigma >= 0``, including ``0`` (always 0) and ``inf`` (uniform on
    [0, pi]). Raises ``ValueError`` for a negative or NaN ``sigma``.
    """
    if not sigma >= 0.0:
        raise ValueError("sigma must be >= 0 (and not NaN)")
    if sigma <= _UNIFORM_PROPOSAL_SIGMA:
        # Half-normal proposals; acceptance erf(pi / (sigma sqrt 2)) >= 0.79.
        while True:
            theta = abs(sigma * rng.standard_normal())
            if theta <= math.pi:
                return theta
    # Uniform proposals on [0, pi), accepted with exp(-theta^2 / 2 sigma^2) >= 0.45.
    inv = 0.5 / (sigma * sigma)
    while True:
        theta = math.pi * rng.random()
        if rng.random() < math.exp(-theta * theta * inv):
            return theta


@njit(nogil=True, cache=True)
def sample_truncated_rayleigh(sigma: float, rng: np.random.Generator) -> float:
    """The length of a 2D Gaussian vector (per-component width ``sigma``), conditioned on
    being at most ``pi``: density ``theta exp(-theta^2 / 2 sigma^2)`` on ``[0, pi]``.

    Rotating a unit vector by this angle about a uniformly random perpendicular axis is
    a Gaussian step in the tangent plane, the small-angle form of free rotor diffusion.
    Sampled by inverting the CDF with exactly one uniform, so it is exact for every
    ``sigma >= 0``: ``0`` always gives 0 and ``inf`` gives the density
    ``2 theta / pi^2``. Raises ``ValueError`` for a negative or NaN ``sigma``.
    """
    if not sigma >= 0.0:
        raise ValueError("sigma must be >= 0 (and not NaN)")
    u = rng.random()
    if sigma == 0.0:
        return 0.0
    if sigma == math.inf:
        return math.pi * math.sqrt(u)
    # The mass below pi is 1 - exp(-pi^2 / 2 sigma^2); expm1 and log1p keep full
    # precision for narrow (mass -> 1) and wide (mass -> 0) widths alike.
    mass = -math.expm1(-(math.pi**2) / (2.0 * sigma * sigma))
    return min(sigma * math.sqrt(-2.0 * math.log1p(-u * mass)), math.pi)


@njit(nogil=True, cache=True)
def normalized_midpoint(a: np.ndarray | Vec3, b: np.ndarray | Vec3) -> Vec3:
    """``(a + b) / |a + b|`` for unit vectors ``a`` and ``b``.

    For antipodal inputs (``a + b = 0``) the midpoint is undefined; the result is then the
    vector ``e1`` of ``perpendicular_basis(a)``. That choice is deterministic and draws no
    random numbers (legacy B12), so the reverse density of a bridge move is reproducible.
    """
    s0, s1, s2 = a[0] + b[0], a[1] + b[1], a[2] + b[2]
    n = math.sqrt(s0 * s0 + s1 * s1 + s2 * s2)
    if n > _ANTIPODAL_NORM:
        return (s0 / n, s1 / n, s2 / n)
    return perpendicular_basis(a)[0]
