"""Test systems shared by the Phase 10 physics tests (``tests/physics``).

Potentials and trial terms that are not in the library because they only serve tests
(a harmonic pair spring, a Gaussian pair Jastrow factor, a trap along one axis), the
harmonic cluster with its exact solution, and :func:`collect`, which runs production
blocks through :meth:`pigs.Simulation.run`.

Units as in :mod:`helpers.reference`: hbar = 1, ``lam = 1 / (2 m)``, so a spring constant
``k`` gives ``omega = sqrt(2 lam k)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

import pigs
from helpers.reference import GaussianPath

# ----------------------------------------------------------------------- formulas


@njit(nogil=True)
def _pair_spring(dr, ui, uj, i, j, species_i, species_j, params):
    """``params = [k, shift]``: ``k |dr|^2 / 2 - shift``."""
    s = 0.0
    for a in range(dr.shape[0]):
        s += dr[a] * dr[a]
    return 0.5 * params[0] * s - params[1]


@njit(nogil=True)
def _pair_gaussian_log(dr, ui, uj, i, j, species_i, species_j, params):
    """``params = [c]``: ``-c |dr|^2``."""
    s = 0.0
    for a in range(dr.shape[0]):
        s += dr[a] * dr[a]
    return -params[0] * s


@njit(nogil=True)
def _pair_gaussian_log_derivs(
    dr, ui, uj, i, j, species_i, species_j, params, grad_dr, grad_ui, grad_uj
):
    c = params[0]
    for a in range(dr.shape[0]):
        grad_dr[a] += -2.0 * c * dr[a]
    return -2.0 * c * dr.shape[0], 0.0, 0.0


@njit(nogil=True)
def _axis_spring(x, u, p, species_p, params):
    """``params = [k, axis]``: ``k x[axis]^2 / 2``."""
    q = x[int(params[1])]
    return 0.5 * params[0] * q * q


@njit(nogil=True)
def _axis_gaussian_log(x, u, p, species_p, params):
    """``params = [alpha, axis]``: ``-alpha x[axis]^2``."""
    q = x[int(params[1])]
    return -params[0] * q * q


@njit(nogil=True)
def _axis_gaussian_log_derivs(x, u, p, species_p, params, grad_x, grad_u):
    a = int(params[1])
    grad_x[a] += -2.0 * params[0] * x[a]
    return -2.0 * params[0], 0.0


# ------------------------------------------------------------------ constructors


def pair_spring(k: float, cutoff: float | None = None) -> pigs.Potential:
    """Harmonic pair spring ``V_ij = k |x_i - x_j|^2 / 2``.

    With a ``cutoff`` (needed in a periodic box, where it must be ``<= L_min / 2``) the
    spring is shifted to ``k (r^2 - cutoff^2) / 2`` inside the cutoff and is 0 beyond, so
    it is continuous. A pair that stays well inside the cutoff then sees the plain spring
    minus the constant ``k cutoff^2 / 2``.
    """
    if cutoff is None:
        return pigs.Potential(pair=_pair_spring, params=np.array([k, 0.0]), name="PairSpring")
    return pigs.Potential(
        pair=_pair_spring,
        params=np.array([k, 0.5 * k * cutoff**2]),
        cutoff=cutoff,
        name="PairSpring",
    )


def pair_gaussian_trial(c: float) -> pigs.TrialWavefunction:
    """Pair Jastrow factor ``ln Psi = -c sum_{i<j} |x_i - x_j|^2`` (open boundaries)."""
    return pigs.TrialWavefunction(
        pair=_pair_gaussian_log,
        pair_derivs=_pair_gaussian_log_derivs,
        params=np.array([c]),
        name="PairGaussian",
    )


def axis_spring(k: float, axis: int) -> pigs.Potential:
    """``V = k x_axis^2 / 2`` for each particle: a trap along one (open) dimension, valid
    with the other dimensions periodic (a slab)."""
    return pigs.Potential(
        one_body=_axis_spring, params=np.array([k, float(axis)]), name="AxisSpring"
    )


def axis_gaussian_trial(alpha: float, axis: int) -> pigs.TrialWavefunction:
    """``ln Psi = -alpha sum_i x_{i,axis}^2``: a Gaussian along one (open) dimension."""
    return pigs.TrialWavefunction(
        _axis_gaussian_log,
        _axis_gaussian_log_derivs,
        params=np.array([alpha, float(axis)]),
        name="AxisGaussian",
    )


# ------------------------------------------------------------------ harmonic cluster


@dataclass(frozen=True)
class HarmonicCluster:
    """``N`` particles in ``d`` dimensions, all with the same ``lam``:

        V = k_trap / 2 sum_i |x_i|^2 + k_pair / 2 sum_{i<j} |x_i - x_j|^2.

    Normal modes: the centre of mass at ``omega_c = sqrt(2 lam k_trap)`` and ``N - 1``
    relative modes at ``omega_r = sqrt(2 lam (k_trap + N k_pair))``, each in ``d``
    dimensions, so ``E_0 = d (omega_c + (N - 1) omega_r) / 2``. The exact ground state is
    ``GaussianTrial(a) * pair_gaussian_trial(c)`` with ``a = m omega_c / 2`` and
    ``c = m (omega_r - omega_c) / (2 N)``, ``m = 1 / (2 lam)``.

    The legacy ``int_1d_harmonic_oscillators`` problem is ``N = 2``, ``d = 1``,
    ``k_trap = m``, ``k_pair = m gamma^2`` (then ``omega_c = 1`` and
    ``omega_r = sqrt(1 + 2 gamma^2)``).
    """

    n: int
    ndim: int
    lam: float
    k_trap: float
    k_pair: float

    @property
    def omega_c(self) -> float:
        return float(np.sqrt(2.0 * self.lam * self.k_trap))

    @property
    def omega_r(self) -> float:
        return float(np.sqrt(2.0 * self.lam * (self.k_trap + self.n * self.k_pair)))

    @property
    def e0(self) -> float:
        """Exact ground-state energy (total, not per particle)."""
        return 0.5 * self.ndim * (self.omega_c + (self.n - 1) * self.omega_r)

    @property
    def exact_a(self) -> float:
        return self.omega_c / (4.0 * self.lam)

    @property
    def exact_c(self) -> float:
        return (self.omega_r - self.omega_c) / (4.0 * self.lam * self.n)

    def system(self) -> pigs.System:
        return pigs.System(self.n, translation=pigs.Translation(self.ndim, self.lam))

    def potential(self) -> pigs.Potential:
        return pigs.HarmonicTrap(self.k_trap) + pair_spring(self.k_pair)

    def trial(self, a: float, c: float = 0.0) -> pigs.TrialWavefunction:
        """``GaussianTrial(a)``, times ``pair_gaussian_trial(c)`` unless ``c == 0``."""
        if c == 0.0:
            return pigs.GaussianTrial(a)
        return pigs.GaussianTrial(a) * pair_gaussian_trial(c)

    def exact_trial(self) -> pigs.TrialWavefunction:
        return self.trial(self.exact_a, self.exact_c)

    def _laplacian(self) -> np.ndarray:
        """``x^T L x = sum_{i<j} (x_i - x_j)^2`` for one coordinate."""
        return self.n * np.eye(self.n) - np.ones((self.n, self.n))

    def gaussian_path(self, beta: float, n_slices: int, a: float, c: float = 0.0) -> GaussianPath:
        """Exact path distribution with the primitive action and ``trial(a, c)``.

        Coordinates are flattened particle-major (index ``p * d + axis``), as
        ``x.reshape(-1)`` of an ``(N, d)`` slice.
        """
        eye_d = np.eye(self.ndim)
        k = np.kron(self.k_trap * np.eye(self.n) + self.k_pair * self._laplacian(), eye_d)
        alpha = np.kron(a * np.eye(self.n) + c * self._laplacian(), eye_d)
        return GaussianPath(beta, n_slices, lam=self.lam, k=k, trial_alpha=alpha)


# ------------------------------------------------------------------------ sampling


def collect(sim: pigs.Simulation, n_blocks: int, sweeps_per_block: int) -> dict[str, np.ndarray]:
    """Run ``n_blocks`` production blocks and stack each observable's block means:
    ``{name: array of shape (n_blocks, *shape)}``. The block means form a (possibly
    correlated) time series; pass them to ``assert_mean_close``, which bins them."""
    blocks = list(sim.run(n_blocks, sweeps_per_block))
    return {name: np.array([b.means[name] for b in blocks]) for name in blocks[0].means}
