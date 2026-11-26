"""Built-in potentials. Each is a :class:`~pigs.potentials.base.Potential` made of one C++
term precompiled into the extension (``pigs/include/pigs/builtins.h``); its parameters live in
``params``, a :class:`~pigs.CppParams` with the field names given in each class, so they can
be changed in place without recompiling.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from pigs._cxx import CppTerm
from pigs._validation import (
    finite_scalar,
    need_rotation,
    need_translation,
    reject_periodic,
    unit_vector,
)
from pigs.potentials.base import Potential
from pigs.system import System


class _BuiltinPotential(Potential):
    """A potential of one built-in C++ term."""

    def _builtin(
        self,
        term: str,
        params: dict[str, Any],
        validator: Callable[[System], None],
        images: Literal["minimum", "included"] = "minimum",
    ) -> None:
        super().__init__()
        self._init_cpp(
            CppTerm(term, None), params, float("inf"), images, type(self).__name__, validator
        )


class HarmonicTrap(_BuiltinPotential):
    """Isotropic harmonic trap ``V = k |x - center|^2 / 2``.

    ``center`` defaults to the origin; if given, its length must equal the dimension.
    ``params`` has the fields ``k`` and ``center`` (shape ``(3,)``, zeros, if not given).
    Rejected (``ValueError`` from :meth:`validate`) under any periodic dimension: a
    function of the wrapped position is discontinuous at the box edge.
    """

    def __init__(self, k: float, center: ArrayLike | None = None) -> None:
        k = finite_scalar(k, "k")
        if center is None:
            c = np.zeros(3)
            self._center = None
        else:
            c = np.array(center, dtype=np.float64)
            if c.ndim != 1 or c.size == 0 or not np.all(np.isfinite(c)):
                raise ValueError(f"center must be a finite 1-D array, got {c}")
            self._center = c
        self._builtin("HarmonicTrap", {"k": k, "center": c}, self._validate)

    def _validate(self, system: System) -> None:
        need_translation(system, "HarmonicTrap")
        reject_periodic(system, "HarmonicTrap")
        if self._center is not None and self._center.size != system.ndim:
            raise ValueError(
                f"HarmonicTrap center has length {self._center.size} but the system has "
                f"{system.ndim} spatial dimensions"
            )


class QuarticTrap(_BuiltinPotential):
    """Quartic trap ``V = k * sum_a x_a^4`` (``params`` field ``k``). Rejected under any
    periodic dimension, like :class:`HarmonicTrap`."""

    def __init__(self, k: float) -> None:
        self._builtin("QuarticTrap", {"k": finite_scalar(k, "k")}, self._validate)

    @staticmethod
    def _validate(system: System) -> None:
        need_translation(system, "QuarticTrap")
        reject_periodic(system, "QuarticTrap")


class ExternalField(_BuiltinPotential):
    """Orientational coupling to a uniform field: ``V = -strength * (axis . u)``.

    ``axis`` defaults to +z; it is normalised, and a zero or non-finite axis raises
    ``ValueError``. ``params`` fields: ``strength``, ``axis`` (shape ``(3,)``).
    """

    def __init__(self, strength: float, axis: ArrayLike | None = None) -> None:
        strength = finite_scalar(strength, "strength")
        n = unit_vector([0.0, 0.0, 1.0] if axis is None else axis, "axis")
        self._builtin(
            "ExternalField",
            {"strength": strength, "axis": n},
            lambda system: need_rotation(system, "ExternalField"),
        )


class DipoleDipole(_BuiltinPotential):
    """Point dipole-dipole interaction
    ``V = C/(4 pi) * (ui.uj - 3 (ui.rhat)(uj.rhat)) / r^3``.

    The displacement of ``d`` spatial dimensions is embedded in the first ``d`` of the 3
    components of the dipoles (so 2D positions with 3D dipoles work).
    At ``r = 0`` the value is ``+inf`` (never NaN), so a coincident pair is always rejected
    by a Metropolis test.

    Under a periodic box :meth:`validate` raises: the interaction is long-ranged, and
    moving dipoles under periodic boundaries are not supported (silent truncation is not
    allowed). The fields of ``params`` are ``strength``, and ``axis`` (shape ``(3,)``) with
    ``fixed_axis``.

    Parameters
    ----------
    strength
        ``C_dd``.
    fixed_axis
        If given, all dipoles are polarised along this (normalised) axis and ``u`` is
        ignored, so the system needs no rotational degree of freedom.
    """

    def __init__(self, strength: float, fixed_axis: ArrayLike | None = None) -> None:
        strength = finite_scalar(strength, "strength")
        self._fixed = fixed_axis is not None
        if fixed_axis is None:
            self._builtin("DipoleDipole", {"strength": strength}, self._validate)
        else:
            axis = unit_vector(fixed_axis, "fixed_axis")
            self._builtin("DipoleDipoleFixed", {"strength": strength, "axis": axis}, self._validate)

    def _validate(self, system: System) -> None:
        need_translation(system, "DipoleDipole")
        if not self._fixed:
            need_rotation(system, "DipoleDipole (without fixed_axis)")
        if system.ndim > 3:
            raise ValueError(f"DipoleDipole needs at most 3 spatial dimensions, got {system.ndim}")


class CouplingTensor(_BuiltinPotential):
    """Orientational couplings through a precomputed tensor:
    ``V = sum_{i<j} u_i^T S_ij u_j + sum_i u_i^T S_ii u_i``.

    Covers lattice-pinned rotor models with precomputed lattice sums.
    ``tensor`` has shape ``(N, N, 3, 3)`` with ``S_ij = S_ji^T``. Positions are ignored, so
    translation is normally frozen. The lattice sums are in the tensor, so the pair term is
    declared ``images="included"``. ``params`` has the single field ``tensor``.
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
        self._builtin("CouplingTensor", {"tensor": s}, self._validate, images="included")

    def _validate(self, system: System) -> None:
        need_rotation(system, "CouplingTensor")
        if system.n_particles != self._n:
            raise ValueError(
                f"CouplingTensor is for {self._n} particles but the system has {system.n_particles}"
            )
