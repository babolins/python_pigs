"""Sphere utilities for tests, built independently of the code under test."""

from __future__ import annotations

import numpy as np


def random_unit(rng: np.random.Generator, n: int | None = None) -> np.ndarray:
    """Uniform random unit vector(s): shape ``(3,)``, or ``(n, 3)`` if ``n`` is given."""
    v = rng.standard_normal((3,) if n is None else (n, 3))
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def frame(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Orthonormal ``e1, e2`` with ``(u, e1, e2)`` right-handed, by Gram–Schmidt on the
    coordinate axis least aligned with unit vector ``u``."""
    ref = np.eye(3)[np.argmin(np.abs(u))]
    e1 = ref - (ref @ u) * u
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(u, e1)


def azimuth(v: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Azimuth in ``[0, 2 pi)`` of vector(s) ``v`` about the unit vector ``u``."""
    e1, e2 = frame(u)
    return np.mod(np.arctan2(v @ e2, v @ e1), 2 * np.pi)


def polar(v: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Polar angle (from ``u``, accurate near 0 and pi) and azimuth of ``v`` about ``u``."""
    theta = np.arctan2(np.linalg.norm(np.cross(v, u), axis=-1), v @ u)
    return theta, azimuth(v, u)


def from_polar(u: np.ndarray, theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Unit vectors at polar angle ``theta`` and azimuth ``phi`` about ``u`` (the inverse
    of :func:`polar`); the result has shape ``broadcast(theta, phi).shape + (3,)``."""
    e1, e2 = frame(u)
    theta, phi = np.broadcast_arrays(np.asarray(theta, float), np.asarray(phi, float))
    s = np.sin(theta)[..., None]
    return (
        np.cos(theta)[..., None] * u
        + s * np.cos(phi)[..., None] * e1
        + s * np.sin(phi)[..., None] * e2
    )
