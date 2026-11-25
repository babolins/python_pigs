"""The Bijl-Feynman excitation spectrum of a rotor fluid from its structure factor."""

from __future__ import annotations

import math

import numpy as np
import scipy.linalg
from numpy.typing import ArrayLike

from pigs._validation import finite_scalar


def feynman_spectrum(s: ArrayLike, k: ArrayLike, lam: float, B: float) -> np.ndarray:
    r"""Feynman excitation energies from the rotational structure factor.

    For each ``k`` shell the energies ``E`` are the solutions of the generalised
    eigenproblem ``F x = E S x``, with the single-particle sum-rule matrix

    .. math::
        F_{ab} = \delta_{ab}\, \frac{\lambda k^2 + B\, l_a (l_a + 1)}{4\pi}

    and ``S`` the matrix measured by
    :class:`~pigs.observables.RotationalStructureFactor` (so that ``E`` is an upper bound
    to the lowest excitations of the density mode, in the single-mode approximation). For
    ``l_max = 0`` it reduces to ``E = lam k^2 / S(k)`` with the ordinary structure factor,
    and for an ideal gas to ``lam k^2 + B l (l + 1)``.

    The diagonal ``F`` assumes an orientationally isotropic fluid: a uniform
    single-particle orientation distribution. In a polarised or ordered phase (for
    example in a strong field) the exact ``F`` is not diagonal and depends on the angle
    between ``k`` and the polar axis, and the result is wrong, not merely approximate.
    ``E(k)`` exists only at the shells ``k`` of the box.

    ``S`` must be positive definite. For one configuration it is singular (a rank-one
    matrix per wave vector), so feed it block means over many configurations; near-null
    directions of a noisy ``S`` give meaningless energies.

    Block means of the observable are real arrays of shape ``(2, n_shells, n_h, n_h)``;
    pass ``m[0] + 1j * m[1]`` for such a mean ``m``.

    Parameters
    ----------
    s
        Complex structure factor, shape ``(n_shells, n_h, n_h)`` with
        ``n_h = (l_max + 1)**2``. It is made Hermitian, ``(s + s^H) / 2``, before use.
    k
        Shell radii ``|k|``, shape ``(n_shells,)``
        (:attr:`~pigs.observables.RotationalStructureFactor.k`).
    lam
        Translational constant ``lambda`` of the kinetic term ``-lambda nabla^2``.
    B
        Rotational constant of the kinetic term ``B L^2``.

    Returns
    -------
    numpy.ndarray
        Energies, shape ``(n_shells, n_h)``, ascending within each shell.

    Raises
    ------
    ValueError
        If ``s`` is not of shape ``(n_shells, n_h, n_h)`` with ``n_h`` a perfect square,
        or ``k`` does not have ``n_shells`` entries.
    numpy.linalg.LinAlgError
        If ``s`` is not positive definite.
    """
    s_arr = np.asarray(s, dtype=np.complex128)
    k_arr = np.asarray(k, dtype=np.float64)
    lam = finite_scalar(lam, "lam")
    B = finite_scalar(B, "B")
    if s_arr.ndim != 3 or s_arr.shape[1] != s_arr.shape[2]:
        raise ValueError(f"s must have shape (n_shells, n_h, n_h), got {s_arr.shape}")
    n_h = s_arr.shape[1]
    root = math.isqrt(n_h)
    if root * root != n_h:
        raise ValueError(f"n_h = {n_h} is not a perfect square (l_max + 1)**2")
    if k_arr.shape != (s_arr.shape[0],):
        raise ValueError(f"k must have shape ({s_arr.shape[0]},), got {k_arr.shape}")
    l = np.repeat(np.arange(root), 2 * np.arange(root) + 1)
    out = np.empty((s_arr.shape[0], n_h))
    for i, (s_k, k_k) in enumerate(zip(s_arr, k_arr, strict=True)):
        f = np.diag((lam * k_k**2 + B * l * (l + 1)) / (4.0 * math.pi))
        out[i] = scipy.linalg.eigh(f, 0.5 * (s_k + s_k.conj().T), eigvals_only=True)
    return out
