"""Built-in trial wavefunctions: one-body Jastrow terms with analytic derivatives.

Each is a :class:`~pigs.trial.base.TrialWavefunction` with a float64 ``params`` array, so
its values can change in place without recompiling, and they multiply with each other and with
user terms (``GaussianTrial(0.5) * FieldAlignedRotorTrial(1.0)``). The formula functions
are module-level ``@njit`` functions with the user signatures; they never allocate. The
derivative functions ADD into ``grad_x`` / ``grad_u`` and return ``(lap_x, lap_u)``, the
Laplacian in ``x`` and the Laplace-Beltrami value in ``u`` of ``ln phi``.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit
from numpy.typing import ArrayLike

from pigs._validation import (
    finite_scalar,
    need_rotation,
    need_translation,
    reject_periodic,
    unit_vector,
)
from pigs.system import System
from pigs.trial.base import TrialWavefunction

# ----------------------------------------------------------------------------- formulas


@njit(nogil=True)
def gaussian_log(x: np.ndarray, u: np.ndarray, p: int, species_p: int, params: np.ndarray) -> float:
    """``params = [alpha]``: ``-alpha |x|^2``."""
    s = 0.0
    for a in range(x.shape[0]):
        s += x[a] * x[a]
    return -params[0] * s


@njit(nogil=True)
def gaussian_log_derivs(
    x: np.ndarray,
    u: np.ndarray,
    p: int,
    species_p: int,
    params: np.ndarray,
    grad_x: np.ndarray,
    grad_u: np.ndarray,
) -> tuple[float, float]:
    """Adds ``-2 alpha x`` to ``grad_x``; returns ``(-2 alpha d, 0)``."""
    alpha = params[0]
    for a in range(x.shape[0]):
        grad_x[a] += -2.0 * alpha * x[a]
    return -2.0 * alpha * x.shape[0], 0.0


@njit(nogil=True)
def exponential_log(
    x: np.ndarray, u: np.ndarray, p: int, species_p: int, params: np.ndarray
) -> float:
    """``params = [alpha]``: ``-alpha |x|``."""
    s = 0.0
    for a in range(x.shape[0]):
        s += x[a] * x[a]
    return -params[0] * math.sqrt(s)


@njit(nogil=True, error_model="numpy")
def exponential_log_derivs(
    x: np.ndarray,
    u: np.ndarray,
    p: int,
    species_p: int,
    params: np.ndarray,
    grad_x: np.ndarray,
    grad_u: np.ndarray,
) -> tuple[float, float]:
    """Adds ``-alpha x / r`` to ``grad_x``; returns ``(-alpha (d - 1) / r, 0)``. At
    ``r = 0`` adds nothing and returns ``(-inf, 0)`` (``(0, 0)`` if ``alpha == 0``)."""
    alpha = params[0]
    s = 0.0
    for a in range(x.shape[0]):
        s += x[a] * x[a]
    r = math.sqrt(s)
    if r == 0.0:
        return (-math.inf if alpha > 0.0 else 0.0), 0.0
    for a in range(x.shape[0]):
        grad_x[a] += -alpha * x[a] / r
    return -alpha * (x.shape[0] - 1) / r, 0.0


@njit(nogil=True)
def aligned_log(x: np.ndarray, u: np.ndarray, p: int, species_p: int, params: np.ndarray) -> float:
    """``params = [a, n0, n1, n2]``: ``a (n . u)``."""
    return params[0] * (params[1] * u[0] + params[2] * u[1] + params[3] * u[2])


@njit(nogil=True)
def aligned_log_derivs(
    x: np.ndarray,
    u: np.ndarray,
    p: int,
    species_p: int,
    params: np.ndarray,
    grad_x: np.ndarray,
    grad_u: np.ndarray,
) -> tuple[float, float]:
    """Adds ``a (n - (n . u) u)`` to ``grad_u``; returns ``(0, -2 a (n . u))``."""
    a = params[0]
    c = params[1] * u[0] + params[2] * u[1] + params[3] * u[2]
    for k in range(3):
        grad_u[k] += a * (params[1 + k] - c * u[k])
    return 0.0, -2.0 * a * c


@njit(nogil=True)
def pair_gaussian_log(
    dr: np.ndarray,
    ui: np.ndarray,
    uj: np.ndarray,
    i: int,
    j: int,
    species_i: int,
    species_j: int,
    params: np.ndarray,
) -> float:
    """``params = [c]``: ``-c |dr|^2``."""
    s = 0.0
    for a in range(dr.shape[0]):
        s += dr[a] * dr[a]
    return -params[0] * s


@njit(nogil=True)
def pair_gaussian_log_derivs(
    dr: np.ndarray,
    ui: np.ndarray,
    uj: np.ndarray,
    i: int,
    j: int,
    species_i: int,
    species_j: int,
    params: np.ndarray,
    grad_dr: np.ndarray,
    grad_ui: np.ndarray,
    grad_uj: np.ndarray,
) -> tuple[float, float, float]:
    """Adds ``-2 c dr`` to ``grad_dr``; returns ``(-2 c d, 0, 0)``."""
    c = params[0]
    for a in range(dr.shape[0]):
        grad_dr[a] += -2.0 * c * dr[a]
    return -2.0 * c * dr.shape[0], 0.0, 0.0


# ------------------------------------------------------------------------------ classes


def _alpha(alpha: float) -> np.ndarray:
    value = finite_scalar(alpha, "alpha")
    if value < 0:
        raise ValueError(f"alpha must be >= 0, got {value}")
    return np.array([value], dtype=np.float64)


class GaussianTrial(TrialWavefunction):
    r"""``ln phi(x) = -alpha |x|^2`` about the origin (any dimension), ``alpha >= 0``.

    The exact ground state of a harmonic trap with ``alpha = sqrt(k / (8 lam))``
    (``k`` the spring constant, ``lam`` the translational constant).

    Needs a translational DOF. Rejected under any periodic dimension: a function of the
    wrapped position is discontinuous at the box edge, so the trial and its kinetic
    energy would be wrong there.
    """

    def __init__(self, alpha: float) -> None:
        super().__init__(
            gaussian_log,
            gaussian_log_derivs,
            params=_alpha(alpha),
            name="GaussianTrial",
            validator=self._check,
        )

    @staticmethod
    def _check(system: System) -> None:
        need_translation(system, "GaussianTrial")
        reject_periodic(system, "GaussianTrial")


class PairGaussianTrial(TrialWavefunction):
    r"""``ln Psi = -c sum_{i<j} |x_i - x_j|^2``: a Gaussian pair Jastrow factor.

    Parameters
    ----------
    c : float
        Coupling, any finite real number. ``c > 0`` pulls particles together, ``c < 0``
        pushes them apart (a repulsive factor, to be combined with a one-body trap trial).

    Notes
    -----
    Together with :class:`GaussianTrial` it is the exact ground state of coupled
    harmonic oscillators: for ``V = sum_i |x_i|^2 / 2 + gamma^2 sum_{i<j} |x_i - x_j|^2 / 2``
    in 1D with ``lam = 1/2``, ``m = 1`` and two particles,
    ``GaussianTrial(1/2) * PairGaussianTrial((eta - 1) / 4)`` with
    ``eta = sqrt(1 + 2 gamma^2)`` has zero-variance local energy ``(1 + eta) / 2``.

    Needs a translational DOF. Rejected under any periodic dimension: a function of the
    minimum-image separation is not smooth at ``L / 2``, so the trial and its kinetic
    energy would be wrong there. A non-finite ``c`` raises ``ValueError``.
    """

    def __init__(self, c: float) -> None:
        super().__init__(
            pair=pair_gaussian_log,
            pair_derivs=pair_gaussian_log_derivs,
            params=np.array([finite_scalar(c, "c")], dtype=np.float64),
            name="PairGaussianTrial",
            validator=self._check,
        )

    @staticmethod
    def _check(system: System) -> None:
        need_translation(system, "PairGaussianTrial")
        reject_periodic(system, "PairGaussianTrial")


class ExponentialTrial(TrialWavefunction):
    r"""``ln phi(x) = -alpha |x|`` about the origin (``d >= 2``), ``alpha >= 0``.

    The hydrogen-like cusp: with ``alpha = Z / (2 lam)`` it is the exact ground state of
    ``-Z / r`` in 3D. The Laplacian ``-alpha (d - 1) / r`` diverges at the origin, so
    ``kinetic_local`` is ``+inf`` for a particle there (with ``lam > 0``).

    Needs a translational DOF. Rejected under any periodic dimension (a function of the
    wrapped position is discontinuous at the box edge) and for ``d == 1``: the kink of
    ``exp(-alpha |x|)`` at ``x = 0`` puts a delta function in ``nabla^2 Psi`` which
    ``kinetic_local`` cannot represent, so the mixed energy would be biased.
    """

    def __init__(self, alpha: float) -> None:
        super().__init__(
            exponential_log,
            exponential_log_derivs,
            params=_alpha(alpha),
            name="ExponentialTrial",
            validator=self._check,
        )

    @staticmethod
    def _check(system: System) -> None:
        need_translation(system, "ExponentialTrial")
        reject_periodic(system, "ExponentialTrial")
        if system.ndim == 1:
            raise ValueError(
                "ExponentialTrial does not support d = 1: the kink of exp(-alpha |x|) at "
                "x = 0 puts a delta function in nabla^2 Psi, which kinetic_local cannot "
                "represent, so the mixed energy would be biased"
            )


class FieldAlignedRotorTrial(TrialWavefunction):
    r"""``ln phi(u) = a (n . u)``: rotors aligned with a field along ``axis``.

    ``a`` is any finite real number and ``axis`` (default z) is normalised. The kinetic
    term uses the sphere derivatives, ``grad_S = a (n - (n . u) u)`` and
    ``nabla_S^2 = -2 a (n . u)``. Needs a rotational DOF; the boundary does not matter.
    """

    def __init__(self, a: float, axis: ArrayLike | None = None) -> None:
        n = unit_vector([0.0, 0.0, 1.0] if axis is None else axis, "axis")
        super().__init__(
            aligned_log,
            aligned_log_derivs,
            params=np.array([finite_scalar(a, "a"), *n], dtype=np.float64),
            name="FieldAlignedRotorTrial",
            validator=self._check,
        )

    @staticmethod
    def _check(system: System) -> None:
        need_rotation(system, "FieldAlignedRotorTrial")
