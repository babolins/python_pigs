"""Built-in trial wavefunctions: one-body (and one pair) Jastrow terms with analytic
derivatives, each a :class:`~pigs.trial.base.TrialWavefunction` of one C++ term precompiled
into the extension (``pigs/include/pigs/builtins.h``).

Its ``params`` is a :class:`~pigs.CppParams` with the field names given in each class, so values
can change in place without recompiling, and they multiply with each other and with user terms
(``GaussianTrial(0.5) * FieldAlignedRotorTrial(1.0)``).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from numpy.typing import ArrayLike

from pigs._cxx import CppTerm
from pigs._validation import (
    finite_scalar,
    need_rotation,
    need_translation,
    reject_periodic,
    unit_vector,
)
from pigs.system import System
from pigs.trial.base import TrialWavefunction


class _BuiltinTrial(TrialWavefunction):
    """A trial wavefunction of one built-in C++ term."""

    def _builtin(self, params: dict[str, Any], validator: Callable[[System], None]) -> None:
        super().__init__()
        self._init_cpp(
            CppTerm(type(self).__name__, None), params, float("inf"), type(self).__name__, validator
        )


def _alpha(alpha: float) -> float:
    value = finite_scalar(alpha, "alpha")
    if value < 0:
        raise ValueError(f"alpha must be >= 0, got {value}")
    return value


class GaussianTrial(_BuiltinTrial):
    r"""``ln phi(x) = -alpha |x|^2`` about the origin (any dimension), ``alpha >= 0``.

    The exact ground state of a harmonic trap with ``alpha = sqrt(k / (8 lam))``
    (``k`` the spring constant, ``lam`` the translational constant).

    Needs a translational DOF. Rejected under any periodic dimension: a function of the
    wrapped position is discontinuous at the box edge, so the trial and its kinetic
    energy would be wrong there.
    """

    def __init__(self, alpha: float) -> None:
        self._builtin({"alpha": _alpha(alpha)}, self._check)

    @staticmethod
    def _check(system: System) -> None:
        need_translation(system, "GaussianTrial")
        reject_periodic(system, "GaussianTrial")


class PairGaussianTrial(_BuiltinTrial):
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
        self._builtin({"c": finite_scalar(c, "c")}, self._check)

    @staticmethod
    def _check(system: System) -> None:
        need_translation(system, "PairGaussianTrial")
        reject_periodic(system, "PairGaussianTrial")


class ExponentialTrial(_BuiltinTrial):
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
        self._builtin({"alpha": _alpha(alpha)}, self._check)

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


class FieldAlignedRotorTrial(_BuiltinTrial):
    r"""``ln phi(u) = a (n . u)``: rotors aligned with a field along ``axis``.

    ``a`` is any finite real number and ``axis`` (default z) is normalised. The kinetic
    term uses the sphere derivatives, ``grad_S = a (n - (n . u) u)`` and
    ``nabla_S^2 = -2 a (n . u)``. Needs a rotational DOF; the boundary does not matter.
    """

    def __init__(self, a: float, axis: ArrayLike | None = None) -> None:
        n = unit_vector([0.0, 0.0, 1.0] if axis is None else axis, "axis")
        self._builtin({"a": finite_scalar(a, "a"), "axis": n}, self._check)

    @staticmethod
    def _check(system: System) -> None:
        need_rotation(system, "FieldAlignedRotorTrial")
