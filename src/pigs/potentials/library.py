"""Built-in potentials. Each returns a :class:`~pigs.potentials.base.Potential` whose
parameters live in ``params`` (so they can be changed without recompiling).

The formula functions are plain module-level ``@njit`` functions that never allocate.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from numba import njit
from numpy.typing import ArrayLike

from pigs.potentials.base import Potential
from pigs.system import System

# ------------------------------------------------------------------ argument checking


def _finite_scalar(value: object, name: str) -> float:
    try:
        x = float(value)  # type: ignore[arg-type]  # a TypeError is the check
    except (TypeError, ValueError):
        raise TypeError(f"{name} must be a real number, got {value!r}") from None
    if not math.isfinite(x):
        raise ValueError(f"{name} must be finite, got {x}")
    return x


def _unit_vector(value: ArrayLike, name: str) -> np.ndarray:
    """``value`` as a normalised float64 3-vector; ``ValueError`` if not (3,), non-finite
    or zero."""
    try:
        v = np.array(value, dtype=np.float64)
    except (TypeError, ValueError):
        raise TypeError(f"{name} must be an array of 3 numbers") from None
    if v.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {v.shape}")
    if not np.all(np.isfinite(v)):
        raise ValueError(f"{name} must be finite, got {v}")
    norm = float(np.linalg.norm(v))
    if norm == 0.0:
        raise ValueError(f"{name} must not be the zero vector")
    return v / norm


def _need_translation(system: System, who: str) -> None:
    if system.translation is None:
        raise ValueError(f"{who} needs a translational degree of freedom")


def _need_rotation(system: System, who: str) -> None:
    if system.rotation is None:
        raise ValueError(f"{who} needs a rotational degree of freedom")


# ----------------------------------------------------------------------------- formulas


@njit(nogil=True)
def harmonic_origin(
    x: np.ndarray, u: np.ndarray, p: int, species_p: int, params: np.ndarray
) -> float:
    """``params = [k]``: ``k |x|^2 / 2``."""
    s = 0.0
    for a in range(x.shape[0]):
        s += x[a] * x[a]
    return 0.5 * params[0] * s


@njit(nogil=True)
def harmonic_centered(
    x: np.ndarray, u: np.ndarray, p: int, species_p: int, params: np.ndarray
) -> float:
    """``params = [k, c_0, ..., c_{d-1}]``: ``k |x - c|^2 / 2``."""
    s = 0.0
    for a in range(x.shape[0]):
        d = x[a] - params[1 + a]
        s += d * d
    return 0.5 * params[0] * s


@njit(nogil=True)
def quartic(x: np.ndarray, u: np.ndarray, p: int, species_p: int, params: np.ndarray) -> float:
    """``params = [k]``: ``k sum_a x_a^4``."""
    s = 0.0
    for a in range(x.shape[0]):
        x2 = x[a] * x[a]
        s += x2 * x2
    return params[0] * s


@njit(nogil=True)
def field(x: np.ndarray, u: np.ndarray, p: int, species_p: int, params: np.ndarray) -> float:
    """``params = [strength, n_x, n_y, n_z]`` (n a unit vector): ``-strength n.u``."""
    return -params[0] * (params[1] * u[0] + params[2] * u[1] + params[3] * u[2])


@njit(nogil=True)
def dipole_dipole(
    dr: np.ndarray,
    ui: np.ndarray,
    uj: np.ndarray,
    i: int,
    j: int,
    species_i: int,
    species_j: int,
    params: np.ndarray,
) -> float:
    """``params = [C]``: ``C/(4 pi) (ui.uj - 3 (ui.rhat)(uj.rhat)) / r^3`` with ``dr``
    embedded in the first ``len(dr)`` of 3 components. ``r == 0`` gives ``+inf``."""
    r2 = 0.0
    ui_dr = 0.0
    uj_dr = 0.0
    for a in range(dr.shape[0]):
        r2 += dr[a] * dr[a]
        ui_dr += ui[a] * dr[a]
        uj_dr += uj[a] * dr[a]
    if r2 == 0.0:
        return np.inf
    uiuj = ui[0] * uj[0] + ui[1] * uj[1] + ui[2] * uj[2]
    return params[0] / (4.0 * np.pi) * (uiuj - 3.0 * ui_dr * uj_dr / r2) / (r2 * math.sqrt(r2))


@njit(nogil=True)
def dipole_dipole_fixed(
    dr: np.ndarray,
    ui: np.ndarray,
    uj: np.ndarray,
    i: int,
    j: int,
    species_i: int,
    species_j: int,
    params: np.ndarray,
) -> float:
    """``params = [C, n_x, n_y, n_z]``: :func:`dipole_dipole` with both dipoles along the
    unit vector n; ``ui`` and ``uj`` are never read."""
    r2 = 0.0
    n_dr = 0.0
    for a in range(dr.shape[0]):
        r2 += dr[a] * dr[a]
        n_dr += params[1 + a] * dr[a]
    if r2 == 0.0:
        return np.inf
    nn = params[1] * params[1] + params[2] * params[2] + params[3] * params[3]
    return params[0] / (4.0 * np.pi) * (nn - 3.0 * n_dr * n_dr / r2) / (r2 * math.sqrt(r2))


@njit(nogil=True)
def tensor_pair(
    dr: np.ndarray,
    ui: np.ndarray,
    uj: np.ndarray,
    i: int,
    j: int,
    species_i: int,
    species_j: int,
    params: np.ndarray,
) -> float:
    """``params = S`` of shape (N, N, 3, 3): ``ui^T S_ij uj`` (``dr`` is ignored)."""
    s = 0.0
    for a in range(3):
        for b in range(3):
            s += ui[a] * params[i, j, a, b] * uj[b]
    return s


@njit(nogil=True)
def tensor_one_body(
    x: np.ndarray, u: np.ndarray, p: int, species_p: int, params: np.ndarray
) -> float:
    """``params = S`` of shape (N, N, 3, 3): ``u^T S_pp u``."""
    s = 0.0
    for a in range(3):
        for b in range(3):
            s += u[a] * params[p, p, a, b] * u[b]
    return s


# --------------------------------------------------------------------------- potentials


class HarmonicTrap(Potential):
    """Isotropic harmonic trap ``V = k |x - center|^2 / 2`` (legacy ``k = m omega^2``).

    ``center`` defaults to the origin; if given, its length must equal the dimension.
    """

    def __init__(self, k: float, center: ArrayLike | None = None) -> None:
        k = _finite_scalar(k, "k")
        if center is None:
            params = np.array([k])
            one_body: Callable = harmonic_origin
            self._center = None
        else:
            c = np.array(center, dtype=np.float64)
            if c.ndim != 1 or c.size == 0 or not np.all(np.isfinite(c)):
                raise ValueError(f"center must be a finite 1-D array, got {c}")
            params = np.concatenate(([k], c))
            one_body = harmonic_centered
            self._center = c
        super().__init__(
            one_body=one_body, params=params, name="HarmonicTrap", validator=self._validate
        )

    def _validate(self, system: System) -> None:
        _need_translation(system, "HarmonicTrap")
        if self._center is not None and self._center.size != system.ndim:
            raise ValueError(
                f"HarmonicTrap center has length {self._center.size} but the system has "
                f"{system.ndim} spatial dimensions"
            )


class QuarticTrap(Potential):
    """Quartic trap ``V = k * sum_a x_a^4``."""

    def __init__(self, k: float) -> None:
        super().__init__(
            one_body=quartic,
            params=np.array([_finite_scalar(k, "k")]),
            name="QuarticTrap",
            validator=lambda system: _need_translation(system, "QuarticTrap"),
        )


class ExternalField(Potential):
    """Orientational coupling to a uniform field: ``V = -strength * (axis . u)``.

    ``axis`` defaults to +z; it is normalised, and a zero or non-finite axis raises
    ``ValueError``.
    """

    def __init__(self, strength: float, axis: ArrayLike | None = None) -> None:
        strength = _finite_scalar(strength, "strength")
        n = _unit_vector([0.0, 0.0, 1.0] if axis is None else axis, "axis")
        super().__init__(
            one_body=field,
            params=np.concatenate(([strength], n)),
            name="ExternalField",
            validator=lambda system: _need_rotation(system, "ExternalField"),
        )


class DipoleDipole(Potential):
    """Point dipole-dipole interaction
    ``V = C/(4 pi) * (ui.uj - 3 (ui.rhat)(uj.rhat)) / r^3``.

    The displacement of ``d`` spatial dimensions is embedded in the first ``d`` of the 3
    components of the dipoles (so 2D positions with 3D dipoles work, as in the legacy
    ``polarized_trapped_dipoles``). At ``r = 0`` the value is ``+inf`` (never NaN), so a
    coincident pair is always rejected by a Metropolis test.

    Under a periodic box :meth:`validate` raises: the interaction is long-ranged, and
    moving dipoles under periodic boundaries are not supported (silent truncation is not
    allowed).

    Parameters
    ----------
    strength
        ``C_dd``.
    fixed_axis
        If given, all dipoles are polarised along this (normalised) axis and ``u`` is
        ignored, so the system needs no rotational degree of freedom.
    """

    def __init__(self, strength: float, fixed_axis: ArrayLike | None = None) -> None:
        strength = _finite_scalar(strength, "strength")
        self._fixed = fixed_axis is not None
        if fixed_axis is None:
            params = np.array([strength])
            pair: Callable = dipole_dipole
        else:
            params = np.concatenate(([strength], _unit_vector(fixed_axis, "fixed_axis")))
            pair = dipole_dipole_fixed
        super().__init__(pair=pair, params=params, name="DipoleDipole", validator=self._validate)

    def _validate(self, system: System) -> None:
        _need_translation(system, "DipoleDipole")
        if not self._fixed:
            _need_rotation(system, "DipoleDipole (without fixed_axis)")
        if system.ndim > 3:
            raise ValueError(f"DipoleDipole needs at most 3 spatial dimensions, got {system.ndim}")


class CouplingTensor(Potential):
    """Orientational couplings through a precomputed tensor:
    ``V = sum_{i<j} u_i^T S_ij u_j + sum_i u_i^T S_ii u_i``.

    Covers lattice-pinned rotor models with precomputed lattice sums (the legacy
    ``triangular_lattice`` problem). ``tensor`` has shape ``(N, N, 3, 3)`` with
    ``S_ij = S_ji^T``. Positions are ignored, so translation is normally frozen. The
    lattice sums are in the tensor, so the pair term is declared ``images="included"``.
    """

    def __init__(self, tensor: ArrayLike) -> None:
        s = np.array(tensor, dtype=np.float64, order="C")
        if s.ndim != 4 or s.shape[0] != s.shape[1] or s.shape[2:] != (3, 3):
            raise ValueError(f"tensor must have shape (N, N, 3, 3), got {s.shape}")
        if not np.all(np.isfinite(s)):
            raise ValueError("tensor must be finite")
        if not np.allclose(s, s.transpose(1, 0, 3, 2), rtol=1e-12, atol=1e-14 * np.abs(s).max()):
            raise ValueError("tensor must satisfy S[i, j] == S[j, i].T")
        self._n = s.shape[0]
        super().__init__(
            one_body=tensor_one_body,
            pair=tensor_pair,
            params=s,
            name="CouplingTensor",
            images="included",
            validator=self._validate,
        )

    def _validate(self, system: System) -> None:
        _need_rotation(system, "CouplingTensor")
        if system.n_particles != self._n:
            raise ValueError(
                f"CouplingTensor is for {self._n} particles but the system has {system.n_particles}"
            )
