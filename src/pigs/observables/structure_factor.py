"""The rotational structure factor of a periodic fluid of rotors."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from pigs._validation import as_count, need_translation
from pigs.observables._harmonics import spherical_harmonics
from pigs.observables.base import ObservableBase

if TYPE_CHECKING:
    from pigs.path import PathView, TimeGrid
    from pigs.simulation import Simulation
    from pigs.system import System

#: Relative tolerance on ``|k|**2`` for two lattice vectors to share a shell.
_SHELL_RTOL = 1e-8


def _k_shells(box: np.ndarray, n_shells: int) -> tuple[np.ndarray, np.ndarray]:
    """Lattice vectors ``k = 2 pi (n_i / L_i) != 0`` of the ``n_shells`` smallest distinct
    ``|k|``: the vectors ``(K, 3)`` and the shell index of each ``(K,)``."""
    # The n_shells-th shell is at most n_shells * 2 pi / L_max away (n = (1..n_shells, 0, 0)
    # along the longest axis), so this range of n_i contains every vector of those shells.
    n_max = np.floor(n_shells * box / box.max() * (1 + _SHELL_RTOL)).astype(int)
    grids = np.meshgrid(*[np.arange(-n, n + 1) for n in n_max], indexing="ij")
    n = np.stack([g.ravel() for g in grids], axis=1)
    n = n[np.any(n != 0, axis=1)]
    k = 2.0 * np.pi * n / box
    k2 = np.sum(k * k, axis=1)
    order = np.argsort(k2, kind="stable")
    k, k2 = k[order], k2[order]
    new_shell = np.diff(k2) > _SHELL_RTOL * k2[:-1]
    shell = np.concatenate([[0], np.cumsum(new_shell)])
    keep = shell < n_shells
    return k[keep], shell[keep]


def _frame_rotations(k: np.ndarray) -> np.ndarray:
    """Rotations ``R_k = R_y(-t) R_z(-p)`` taking ``k / |k|`` to ``z``: shape ``(K, 3, 3)``."""
    khat = k / np.linalg.norm(k, axis=1, keepdims=True)
    t = np.arccos(np.clip(khat[:, 2], -1.0, 1.0))
    p = np.arctan2(khat[:, 1], khat[:, 0])
    ct, st, cp, sp = np.cos(t), np.sin(t), np.cos(p), np.sin(p)
    zero, one = np.zeros_like(t), np.ones_like(t)
    ry = np.stack([ct, zero, -st, zero, one, zero, st, zero, ct], axis=1).reshape(-1, 3, 3)
    rz = np.stack([cp, sp, zero, -sp, cp, zero, zero, zero, one], axis=1).reshape(-1, 3, 3)
    return ry @ rz


class RotationalStructureFactor(ObservableBase):
    r"""Rotational structure factor ``S_ab(k)`` of a periodic fluid of linear rotors.

    With harmonic indices ``a = (l_a, m_a)`` for ``l_a <= l_max`` (``n_h = (l_max + 1)**2``
    of them, ordered ``l = 0, 1, ...`` and ``m = -l .. l`` within each ``l``), the
    rotational density of a configuration at the wave vector ``k`` is

    .. math::
        \rho_{lm}(k) = \sum_{i=1}^{N} e^{-i k \cdot x_i}\, Y_{lm}(R_k u_i),

    where ``R_k`` is a fixed rotation taking ``k / |k|`` to the ``z`` axis, so that ``m`` is
    the angular momentum about ``k``. The observable is the matrix

    .. math::
        S_{ab}(k) = \frac{1}{N}\, \rho_a(k)^* \rho_b(k)\; \delta_{m_a m_b},

    measured on the centre slice and averaged over all wave vectors of a shell. For
    ``l_max = 0``, ``Y_{00} = 1 / \sqrt{4\pi}`` and ``S_{00} = S(k) / (4\pi)`` with
    ``S(k) = <|\sum_i e^{-i k \cdot x_i}|^2> / N`` the ordinary structure factor
    (1 for an ideal gas); in general an ideal gas gives ``S_{ab} = \delta_{ab} / (4\pi)``.

    **Wave vectors.** The system must be three-dimensional with every dimension periodic.
    The allowed vectors are ``k = 2 pi (n_1/L_1, n_2/L_2, n_3/L_3) != 0``, ``n_i`` integers.
    They are grouped into shells of equal ``|k|`` (relative tolerance ``1e-8``) and the
    ``n_shells`` smallest shells are kept, each with both ``k`` and ``-k`` and every
    symmetry-related vector. After :meth:`bind`, :attr:`k` holds the radius of each shell
    and :attr:`n_vectors` the number of vectors averaged in it (6, 12, 8, 6, 24 for the
    first five shells of a cubic box).

    **The m-projection.** The frame ``R_k`` is fixed only up to a rotation about ``z``,
    which multiplies ``S_ab`` by ``exp(i (m_a - m_b) phi)``. Elements with
    ``m_a != m_b`` therefore depend on an arbitrary choice and, in an isotropic fluid,
    vanish on average. They are set to zero (the matrix is the average over that
    rotation); the elements with ``m_a = m_b`` are independent of the gauge. The matrix
    is Hermitian and positive semi-definite.

    **Layout.** ``shape == (2, n_shells, n_h, n_h)``: ``[0]`` is the real part, ``[1]``
    the imaginary part. Block means are real arrays of this shape; to use them (for
    example with :func:`pigs.analysis.feynman_spectrum`) form the complex matrix
    ``m[0] + 1j * m[1]``.

    **Singularity.** For one configuration and one wave vector ``S`` is a rank-one outer
    product, and a shell average has rank at most the number of its vectors, so the matrix
    of a single configuration is singular. Positive-definiteness, needed to invert ``S``,
    comes only from averaging over many configurations.

    **Isotropy.** The Feynman spectrum built from this matrix assumes a uniform
    single-particle orientation distribution; see :func:`pigs.analysis.feynman_spectrum`
    for its failure in polarised or ordered phases.

    :meth:`bind` raises ``ValueError`` unless the system has a translational DOF with a
    three-dimensional, fully periodic box, and a rotational DOF (unless ``l_max == 0``,
    when a translation-only system is allowed). :meth:`measure` raises ``RuntimeError``
    before :meth:`bind`.

    Parameters
    ----------
    n_shells
        Number of ``|k|`` shells, ``>= 1``.
    l_max
        Largest rotor angular momentum, ``>= 0``.
    """

    name = "s_k_rot"

    def __init__(self, n_shells: int, l_max: int = 2) -> None:
        self.n_shells = as_count(n_shells, "n_shells", 1)
        self.l_max = as_count(l_max, "l_max", 0)
        self.n_h = (self.l_max + 1) ** 2
        self.shape = (2, self.n_shells, self.n_h, self.n_h)
        l = np.repeat(np.arange(self.l_max + 1), 2 * np.arange(self.l_max + 1) + 1)
        m = np.arange(self.n_h) - l * l - l
        self._m_mask = m[:, None] == m[None, :]
        #: From :meth:`bind`: ``(k vectors, shell index, rotations R_k, radii, counts)``.
        self._bound: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

    @property
    def k(self) -> np.ndarray:
        """Radius ``|k|`` of each shell, shape ``(n_shells,)`` (a copy); after :meth:`bind`."""
        return self._bind_result()[3].copy()

    @property
    def n_vectors(self) -> np.ndarray:
        """Number of wave vectors in each shell, shape ``(n_shells,)``; after :meth:`bind`."""
        return self._bind_result()[4].copy()

    def _bind_result(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self._bound is None:
            raise RuntimeError("RotationalStructureFactor used before bind")
        return self._bound

    def bind(self, simulation: Simulation, system: System, grid: TimeGrid) -> None:
        who = "RotationalStructureFactor"
        need_translation(system, who)
        translation = system.translation
        assert translation is not None  # need_translation raised otherwise
        if self.l_max > 0 and system.rotation is None:
            raise ValueError(f"{who} with l_max > 0 needs a rotational degree of freedom")
        if system.ndim != 3:
            raise ValueError(f"{who} needs a 3D system, got ndim = {system.ndim}")
        box = translation.boundary.box_lengths(3)
        if not np.all(np.isfinite(box)):
            raise ValueError(f"{who} needs every dimension periodic")
        k, shell = _k_shells(box, self.n_shells)
        counts = np.bincount(shell, minlength=self.n_shells)
        radii = np.bincount(shell, weights=np.linalg.norm(k, axis=1)) / counts
        self._bound = (k, shell, _frame_rotations(k), radii, counts)

    def measure(self, view: PathView) -> np.ndarray:
        k, shell, rot, _, counts = self._bind_result()
        x, u = view.center()
        n = x.shape[0]
        phase = np.exp(-1j * (k @ x.T))  # (K, N)
        if self.l_max == 0:
            y = np.full((k.shape[0], n, 1), 1.0 / np.sqrt(4.0 * np.pi))
        else:
            y = spherical_harmonics(self.l_max, np.einsum("kab,nb->kna", rot, u))
        rho = np.einsum("kn,knh->kh", phase, y)  # (K, n_h)
        s = rho.conj()[:, :, None] * rho[:, None, :] / n * self._m_mask
        mean = np.zeros((self.n_shells, self.n_h, self.n_h), dtype=np.complex128)
        np.add.at(mean, shell, s)
        mean /= counts[:, None, None]
        return np.stack([mean.real, mean.imag])
