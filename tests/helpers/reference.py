"""Exact reference solutions for tests (IMPLEMENTATION_PLAN §0.3).

These make most physics tests *exact at finite tau*: they describe the same discrete path
distribution that ``pigs`` samples, so the only allowed discrepancy is statistical.

Conventions (shared with ``pigs``): hbar = 1; ``lam`` = hbar^2 / 2m and ``B`` are the
translational and rotational kinetic constants; ``M = n_slices`` beads numbered
``0 .. M-1``; ``tau = beta / (M - 1)``; the trial function sits at slices 0 and M-1. The
discrete PIGS density is

    P(R_0..R_{M-1}) ∝ Psi_T(R_0) Psi_T(R_{M-1}) prod_links rho_free(R_s, R_{s+1}; tau)
                      × prod_blocks w_block,

where ``w_block = sum_k c_k prod_j exp(-tau a_kj V(R_{s_b + j}))`` (see :data:`PRIMITIVE`
and :data:`EXTRAPOLATED`). ``MixedEnergy`` quantities are ``(V_c, T, E_mix)`` with
``E_mix`` the local energy averaged over both ends and ``T = E_mix - V_c``.

Contents:

- :class:`GaussianPath`: closed-form precision/covariance of the path for a quadratic
  potential and Gaussian trial with the primitive action (any M, tau, any number of
  coupled coordinates).
- :class:`TransferMatrix`: 1D translations on a uniform grid, linear rotors in the
  ``m = 0`` sector (potential and trial depending only on ``z = cos theta``) on
  Gauss–Legendre nodes, and product grids of these (a translation times a rotor, ``n``
  rotors), whose link kernel is applied one factor at a time; both actions.
- :func:`extrapolated_log_weight_exact`: the extrapolated action's ``sum_blocks ln w`` in
  high-precision decimal arithmetic, free of overflow and cancellation.
- :func:`free_rotor_correlation`: ``<P_l(u_s . u_s')>`` for free rotors.
- Exact diagonalisation: :func:`grid_1d_energies` (sinc-DVR), :func:`rotor_m0_energies`
  (single dipole), :func:`coupled_rotors_m0_energies` (two coupled rotors).
- AR(1) series (:func:`ar1_series`) with their exact ``tau_int``, variance of the mean and
  expected binning error, for the analysis tools.
"""

from __future__ import annotations

import decimal
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from functools import cached_property

import numpy as np
from scipy import linalg

# ------------------------------------------------------------------- actions


@dataclass(frozen=True)
class ActionBlock:
    """Potential part of an action as a weighted sum of products over the beads of a block.

    A block spans ``links`` links (``links + 1`` beads). Its weight is
    ``sum_k c_k prod_j exp(-tau a_kj V_j)`` for ``(c_k, a_k)`` in ``terms``. Adjacent blocks
    share their boundary bead.
    """

    name: str
    links: int
    terms: tuple[tuple[float, tuple[float, ...]], ...]
    #: ``n_slices - 1`` must be a multiple of this (the centre must be a block boundary).
    link_multiple: int


#: Primitive (trapezoid) action: one link per block, weights 1/2 at each end.
PRIMITIVE = ActionBlock("primitive", 1, ((1.0, (0.5, 0.5)),), link_multiple=2)

#: 6th-order Zillich–Mayrhofer–Chin extrapolation of the trapezoid over blocks of 4 links:
#: steps tau, 2 tau and 4 tau (``greens_function.f90:147-214``). Blocks start at slice 0.
EXTRAPOLATED = ActionBlock(
    "extrapolated",
    4,
    (
        (64.0 / 45.0, (0.5, 1.0, 1.0, 1.0, 0.5)),
        (-4.0 / 9.0, (1.0, 0.0, 2.0, 0.0, 1.0)),
        (1.0 / 45.0, (2.0, 0.0, 0.0, 0.0, 2.0)),
    ),
    link_multiple=8,
)


def extrapolated_log_weight_exact(v: np.ndarray, tau: float) -> Decimal | None:
    """``sum_blocks ln w`` of the extrapolated action for the slice energies ``v`` (length
    ``4 n + 1``; a single block is ``len(v) == 5``), or ``None`` if any block has
    ``w <= 0``.

    Evaluated directly from the defining formula in 60-digit decimal arithmetic with an
    unbounded exponent range, from the exact values of the float64 inputs: no overflow,
    underflow or cancellation at any slice energy a test uses. Subtract two results
    *before* converting to float, so that large ``-tau a`` terms cancel exactly.
    """
    v = np.asarray(v, dtype=np.float64)
    if v.ndim != 1 or (len(v) - 1) % 4 or len(v) < 5:
        raise ValueError(f"need 4 n + 1 slice energies, got shape {v.shape}")
    with decimal.localcontext() as ctx:
        ctx.prec = 60
        ctx.Emax = decimal.MAX_EMAX
        ctx.Emin = decimal.MIN_EMIN
        t = Decimal(float(tau))
        c = [Decimal(64) / 45, Decimal(-4) / 9, Decimal(1) / 45]
        total = Decimal(0)
        for i in range(0, len(v) - 1, 4):
            v0, v1, v2, v3, v4 = (Decimal(float(x)) for x in v[i : i + 5])
            a = (v0 + v4) / 2 + v1 + v2 + v3
            b = v0 + 2 * v2 + v4
            cc = 2 * (v0 + v4)
            w = c[0] * (-t * a).exp() + c[1] * (-t * b).exp() + c[2] * (-t * cc).exp()
            if w <= 0:
                return None
            total += w.ln()
        return total


def _check_slices(n_slices: int, action: ActionBlock) -> None:
    if n_slices < 3 or (n_slices - 1) % action.link_multiple:
        if action.link_multiple == 2:
            raise ValueError(f"n_slices must be odd and >= 3 for the {action.name} action")
        raise ValueError(
            f"n_slices - 1 must be a positive multiple of {action.link_multiple} for the "
            f"{action.name} action (got n_slices = {n_slices})"
        )


# ------------------------------------------------------------- Gaussian path


class GaussianPath:
    """Exact discrete path distribution for a quadratic problem, primitive action.

    The potential is ``V(x) = x^T K x / 2`` and the trial function ``ln Psi_T = -x^T A x``
    over ``n`` coordinates (all particles and dimensions, flattened). ``HarmonicTrap(k)``
    is ``K = k I`` and ``GaussianTrial(alpha)`` is ``A = alpha I``. The path density is then
    Gaussian with an ``(M n) x (M n)`` precision matrix known in closed form.

    Parameters
    ----------
    lam
        Scalar or per-coordinate array, length ``n``.
    k
        Scalar (times identity) or ``(n, n)`` symmetric matrix.
    trial_alpha
        Scalar (times identity) or ``(n, n)`` symmetric matrix ``A``.
    """

    def __init__(self, beta: float, n_slices: int, *, lam, k, trial_alpha) -> None:
        _check_slices(n_slices, PRIMITIVE)
        n = max(np.size(lam), _dim(k), _dim(trial_alpha))
        self.beta = float(beta)
        self.n_slices = n_slices
        self.tau = self.beta / (n_slices - 1)
        self.center = (n_slices - 1) // 2
        self.lam = np.broadcast_to(np.asarray(lam, dtype=float), (n,)).copy()
        self.k = _as_matrix(k, n)
        self.trial_alpha = _as_matrix(trial_alpha, n)
        self.n = n
        _ = self.precision  # validate now: raises if the density is improper

    @cached_property
    def precision(self) -> np.ndarray:
        """Precision matrix ``P`` with density ∝ exp(-X^T P X / 2), slice-major ordering
        (index ``s * n + i``)."""
        m, tau = self.n_slices, self.tau
        links = np.zeros((m, m))
        i = np.arange(m - 1)
        links[i, i] += 1
        links[i + 1, i + 1] += 1
        links[i, i + 1] = links[i + 1, i] = -1
        weights = np.ones(m)
        weights[[0, -1]] = 0.5
        ends = np.zeros((m, m))
        ends[0, 0] = ends[-1, -1] = 1.0
        p = (
            np.kron(links, np.diag(1.0 / (2.0 * self.lam * tau)))
            + np.kron(np.diag(tau * weights), self.k)
            + np.kron(ends, 2.0 * self.trial_alpha)
        )
        try:
            linalg.cholesky(p)
        except linalg.LinAlgError:
            raise ValueError("path precision is not positive definite (improper density)") from None
        return p

    @cached_property
    def covariance(self) -> np.ndarray:
        """Full covariance, shape ``(M, n, M, n)``."""
        cov = linalg.inv(self.precision)
        return cov.reshape(self.n_slices, self.n, self.n_slices, self.n)

    def slice_covariance(self, s: int) -> np.ndarray:
        """``<x_s x_s^T>``, shape ``(n, n)`` (the mean is zero)."""
        return self.covariance[s, :, s, :]

    def potential(self, s: int) -> float:
        """``<V(x_s)>``."""
        return 0.5 * float(np.trace(self.k @ self.slice_covariance(s)))

    def local_energy(self, s: int) -> float:
        """``<E_L(x_s)>`` with ``E_L = sum_i lam_i (2 A_ii - 4 (A x)_i^2) + V``."""
        c = self.slice_covariance(s)
        a = self.trial_alpha
        kinetic = np.sum(self.lam * (2.0 * np.diag(a) - 4.0 * np.diag(a @ c @ a)))
        return float(kinetic) + self.potential(s)

    def energy(self) -> tuple[float, float, float]:
        """``(V_c, T, E_mix)`` as reported by ``MixedEnergy`` (totals, not per particle)."""
        e_mix = 0.5 * (self.local_energy(0) + self.local_energy(self.n_slices - 1))
        v_c = self.potential(self.center)
        return v_c, e_mix - v_c, e_mix


def _dim(a) -> int:
    a = np.asarray(a)
    return a.shape[0] if a.ndim else 1


def _as_matrix(a, n: int) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    if a.ndim == 0:
        return a * np.eye(n)
    if a.shape != (n, n) or not np.allclose(a, a.T):
        raise ValueError(f"expected a symmetric ({n}, {n}) matrix")
    return a


# ----------------------------------------------------------- transfer matrix

# Accuracy requirements checked by the grid builders.
_EDGE_TOLERANCE = 1e-12  # marginal density at the grid edge, relative to its maximum
_SPACING_PER_WIDTH = 0.5  # grid spacing / sqrt(2 lam tau); trapezoid error ~exp(-2 pi^2 / r^2)
_LMAX_CUTOFF = 40.0  # drop rotor terms with exp(-B tau l(l+1)) < exp(-40)


class TransferMatrix:
    """Exact finite-tau marginals of the discrete path density on a quadrature grid.

    Every action here factorises over beads within a block, so marginals, correlations and
    ``E_mix`` are matrix products. Build one with :meth:`translation_1d`, :meth:`rotor_m0`,
    :meth:`translation_rotor_m0` or :meth:`rotors_m0`; the generic constructor takes the
    quadrature directly.

    Parameters
    ----------
    weights
        Quadrature weight of each bead state.
    kernel
        Symmetric free link ``rho(x_i, x_j; tau)`` (any constant factor): a dense matrix, or
        a tuple of symmetric factor matrices ``(K_1, ..., K_d)`` for a product grid. Then
        the link is ``K_1 ⊗ ... ⊗ K_d``, applied one factor at a time, and a bead state
        is the C-order flattening of the grid shape ``(n_1, ..., n_d)``.
    potential, log_psi, local_energy
        ``V``, ``ln Psi_T`` and ``E_L`` at each bead state.

    With the extrapolated action the block weight can be negative for some configurations;
    the reference uses the signed weight (which is what ``pigs`` samples whenever negative
    weights don't occur in practice).
    """

    #: Coordinate of each bead state, set by the builders: ``nodes`` (one DOF), ``x`` and
    #: ``z`` (:meth:`translation_rotor_m0`), ``z`` of shape ``(n_rotors, n_states)``
    #: (:meth:`rotors_m0`), ``z1`` and ``z2`` (:meth:`rotor_pair_m0`).
    nodes: np.ndarray
    x: np.ndarray
    z: np.ndarray
    z1: np.ndarray
    z2: np.ndarray

    def __init__(
        self,
        weights: np.ndarray,
        kernel: np.ndarray | tuple[np.ndarray, ...],
        potential: np.ndarray,
        log_psi: np.ndarray,
        local_energy: np.ndarray,
        *,
        beta: float,
        n_slices: int,
        action: ActionBlock,
    ) -> None:
        _check_slices(n_slices, action)
        factors = (kernel,) if isinstance(kernel, np.ndarray) else kernel
        self.kernel = tuple(np.asarray(k, dtype=float) for k in factors)
        self.shape = tuple(k.shape[0] for k in self.kernel)
        self.weights = np.asarray(weights, dtype=float)
        self.potential = np.asarray(potential, dtype=float)
        self.local_energy = np.asarray(local_energy, dtype=float)
        log_psi = np.asarray(log_psi, dtype=float)
        self.psi = np.exp(log_psi - log_psi.max())
        if self.weights.shape != (int(np.prod(self.shape)),):
            raise ValueError(f"weights must have one entry per state of the grid {self.shape}")
        self.beta = float(beta)
        self.n_slices = n_slices
        self.tau = self.beta / (n_slices - 1)
        self.center = (n_slices - 1) // 2
        self.action = action
        self.n_blocks = (n_slices - 1) // action.links
        # diag[k][j] = exp(-tau a_kj V) for term k at block position j (shared between
        # equal a_kj: product grids are large).
        self._coef = np.array([c for c, _ in action.terms])
        exp = {aj: np.exp(-self.tau * aj * self.potential) for _, a in action.terms for aj in a}
        self._diag = [[exp[aj] for aj in a] for _, a in action.terms]

    def _link(self, vec: np.ndarray) -> np.ndarray:
        """``vec`` times the (symmetric) link kernel, one factor at a time: each step
        contracts the leading grid axis and moves it to the end, so after all factors
        the axes are back in order."""
        for k in self.kernel:
            vec = (k @ vec.reshape(k.shape[0], -1)).T.reshape(-1)
        return vec

    # ----------------------------------------------------------- builders

    @classmethod
    def translation_1d(
        cls,
        *,
        lam: float,
        potential: Callable[[np.ndarray], np.ndarray],
        log_psi: Callable[[np.ndarray], np.ndarray],
        local_energy: Callable[[np.ndarray], np.ndarray],
        beta: float,
        n_slices: int,
        action: ActionBlock,
        x_max: float = 8.0,
        n_grid: int | None = None,
    ) -> TransferMatrix:
        """One particle in 1D on the uniform grid ``[-x_max, x_max]``.

        The free link is ``exp(-(x - y)^2 / (4 lam tau))``. ``n_grid`` defaults to a spacing
        of ``sqrt(2 lam tau) / 3``. Raises ``ValueError`` if the spacing is too coarse for the
        link width, or the range too narrow for the density (marginal at the edge above
        1e-12 of its peak at any slice).
        """
        _check_slices(n_slices, action)
        x, h, kernel = _translation_grid(lam, beta / (n_slices - 1), x_max, n_grid)
        tm = cls(
            np.full(x.size, h),
            kernel,
            potential(x),
            log_psi(x),
            local_energy(x),
            beta=beta,
            n_slices=n_slices,
            action=action,
        )
        tm.nodes = x
        tm._check_range(x)
        return tm

    @classmethod
    def rotor_m0(
        cls,
        *,
        B: float,
        potential: Callable[[np.ndarray], np.ndarray],
        log_psi: Callable[[np.ndarray], np.ndarray],
        local_energy: Callable[[np.ndarray], np.ndarray],
        beta: float,
        n_slices: int,
        action: ActionBlock,
        n_nodes: int | None = None,
    ) -> TransferMatrix:
        """One linear rotor whose potential and trial depend only on ``z = cos theta``.

        Integrating each link over the relative azimuth gives the ``m = 0`` kernel
        (:func:`rotor_kernel_m0`) on the measure ``dz``, evaluated on Gauss–Legendre nodes
        (``n_nodes`` defaults to ``2 lmax + 32``). The callables receive ``z``.
        """
        _check_slices(n_slices, action)
        b_tau = B * beta / (n_slices - 1)
        if n_nodes is None:
            n_nodes = 2 * rotor_lmax(b_tau) + 32
        z, w, kernel = _rotor_grid(b_tau, n_nodes)
        tm = cls(
            w,
            kernel,
            potential(z),
            log_psi(z),
            local_energy(z),
            beta=beta,
            n_slices=n_slices,
            action=action,
        )
        tm.nodes = z
        return tm

    @classmethod
    def translation_rotor_m0(
        cls,
        *,
        lam: float,
        B: float,
        potential: Callable[[np.ndarray, np.ndarray], np.ndarray],
        log_psi: Callable[[np.ndarray, np.ndarray], np.ndarray],
        local_energy: Callable[[np.ndarray, np.ndarray], np.ndarray],
        beta: float,
        n_slices: int,
        action: ActionBlock,
        x_max: float = 8.0,
        n_grid: int | None = None,
        n_nodes: int | None = None,
    ) -> TransferMatrix:
        """One particle with a 1D translation ``x`` and a linear rotor, the potential and
        trial depending only on ``(x, z = cos theta)``.

        The product of the :meth:`translation_1d` grid and the :meth:`rotor_m0` nodes
        (``n_nodes`` defaults to ``lmax + 16``), flattened ``x``-major; the callables
        receive the flattened ``x`` and ``z``, which are kept as the attributes ``x`` and
        ``z``. Raises ``ValueError`` for grids that are too coarse or narrow, as
        :meth:`translation_1d`.
        """
        _check_slices(n_slices, action)
        tau = beta / (n_slices - 1)
        x1, h, kx = _translation_grid(lam, tau, x_max, n_grid)
        z1, w, kz = _rotor_grid(B * tau, n_nodes)
        x, z = (a.ravel() for a in np.meshgrid(x1, z1, indexing="ij"))
        tm = cls(
            h * np.tile(w, x1.size),
            (kx, kz),
            potential(x, z),
            log_psi(x, z),
            local_energy(x, z),
            beta=beta,
            n_slices=n_slices,
            action=action,
        )
        tm.x, tm.z = x, z
        tm._check_range(x1)
        return tm

    @classmethod
    def rotors_m0(
        cls,
        n_rotors: int,
        *,
        B: float,
        potential: Callable[[np.ndarray], np.ndarray],
        log_psi: Callable[[np.ndarray], np.ndarray],
        local_energy: Callable[[np.ndarray], np.ndarray],
        beta: float,
        n_slices: int,
        action: ActionBlock,
        n_nodes: int | None = None,
    ) -> TransferMatrix:
        """``n_rotors`` linear rotors whose potential and trial depend only on their
        ``z_i = cos theta_i``: the ``m_1 = ... = m_n = 0`` sector.

        The link is the product of ``n_rotors`` :func:`rotor_kernel_m0` factors on the
        product of Gauss–Legendre rules (``n_nodes`` per rotor, default ``lmax + 16``, the
        smallest accurate value: there are ``n_nodes ** n_rotors`` states). The callables
        receive ``z`` of shape ``(n_rotors, n_states)``, also kept as the attribute ``z``.
        """
        _check_slices(n_slices, action)
        z1, w1, k1 = _rotor_grid(B * beta / (n_slices - 1), n_nodes)
        z = np.stack([a.ravel() for a in np.meshgrid(*[z1] * n_rotors, indexing="ij")])
        w = np.prod(np.meshgrid(*[w1] * n_rotors, indexing="ij"), axis=0).ravel()
        tm = cls(
            w,
            (k1,) * n_rotors,
            potential(z),
            log_psi(z),
            local_energy(z),
            beta=beta,
            n_slices=n_slices,
            action=action,
        )
        tm.z = z
        return tm

    @classmethod
    def rotor_pair_m0(
        cls,
        *,
        B: float,
        potential: Callable[[np.ndarray, np.ndarray], np.ndarray],
        log_psi: Callable[[np.ndarray, np.ndarray], np.ndarray],
        local_energy: Callable[[np.ndarray, np.ndarray], np.ndarray],
        beta: float,
        n_slices: int,
        action: ActionBlock,
        n_nodes: int | None = None,
    ) -> TransferMatrix:
        """:meth:`rotors_m0` for two rotors, with callables of ``(z1, z2)`` (kept as the
        attributes ``z1`` and ``z2``)."""
        tm = cls.rotors_m0(
            2,
            B=B,
            potential=lambda z: potential(z[0], z[1]),
            log_psi=lambda z: log_psi(z[0], z[1]),
            local_energy=lambda z: local_energy(z[0], z[1]),
            beta=beta,
            n_slices=n_slices,
            action=action,
            n_nodes=n_nodes,
        )
        tm.z1, tm.z2 = tm.z
        return tm

    # ------------------------------------------------------------ sweeps

    def _block_left(self, vec: np.ndarray, k: int, upto: int) -> np.ndarray:
        """Apply term k of a block from position 0 through ``upto`` (diag at ``upto``
        included, its weight not)."""
        for j in range(upto):
            vec = self._link(vec * self._diag[k][j] * self.weights)
        return vec * self._diag[k][upto]

    def _block_right(self, vec: np.ndarray, k: int, after: int) -> np.ndarray:
        """Apply term k of a block from the end back to just after position ``after``."""
        for j in range(self.action.links, after, -1):
            vec = self._link(vec * self._diag[k][j] * self.weights)
        return vec

    @cached_property
    def _left(self) -> list[np.ndarray]:
        """``left[b]``: everything left of block boundary ``b`` (weight at ``b`` excluded),
        normalised to max 1."""
        out = [self.psi]
        for _ in range(self.n_blocks):
            v = sum(
                c * self._block_left(out[-1], k, self.action.links)
                for k, c in enumerate(self._coef)
            )
            out.append(v / np.abs(v).max())
        return out

    @cached_property
    def _right(self) -> list[np.ndarray]:
        """``right[b]``: everything right of block boundary ``b`` including block b's
        diagonal there (weight excluded), normalised to max 1."""
        out = [self.psi]
        for _ in range(self.n_blocks):
            v = sum(
                c * self._diag[k][0] * self._block_right(out[-1], k, 0)
                for k, c in enumerate(self._coef)
            )
            out.append(v / np.abs(v).max())
        return out[::-1]

    def marginal(self, s: int) -> np.ndarray:
        """Probability of each node at slice ``s`` (sums to 1; includes the quadrature
        weight, so ``expectation(f, s) = marginal(s) @ f``)."""
        if not 0 <= s < self.n_slices:
            raise IndexError(s)
        if s == self.n_slices - 1:
            p = self._left[-1] * self.weights * self.psi
        else:
            b, j = divmod(s, self.action.links)
            p = (
                sum(
                    c
                    * self._block_left(self._left[b], k, j)
                    * self._block_right(self._right[b + 1], k, j)
                    for k, c in enumerate(self._coef)
                )
                * self.weights
            )
        return p / p.sum()

    def expectation(self, f: np.ndarray, s: int) -> float:
        """``<f(x_s)>`` for ``f`` given at the nodes."""
        return float(self.marginal(s) @ f)

    def correlation(self, f: np.ndarray, g: np.ndarray, s: int, t: int) -> float:
        """``<f(x_s) g(x_t)>`` for functions given at the nodes."""
        return self._chain_product({s: f, t: g} if s != t else {s: f * g}) / self._chain_product({})

    def _chain_product(self, insert: dict[int, np.ndarray]) -> float:
        """Path integral with diagonal insertions, up to a factor common to all calls."""
        ones = np.ones_like(self.weights)
        vec = self.psi
        log_scale = 0.0
        for b in range(self.n_blocks):
            s0 = b * self.action.links
            total = 0.0
            for k, c in enumerate(self._coef):
                v = vec
                for j in range(self.action.links):
                    v = self._link(v * self._diag[k][j] * self.weights * insert.get(s0 + j, ones))
                total = total + c * v * self._diag[k][-1]
            scale = np.abs(total).max()
            vec = total / scale
            log_scale += np.log(scale)
        end = insert.get(self.n_slices - 1, ones)
        return float(vec @ (self.weights * self.psi * end)) * np.exp(log_scale - self._log_norm)

    @cached_property
    def _log_norm(self) -> float:
        # Fixed reference scale so that _chain_product values stay O(1) (no insertions).
        vec, log_scale = self.psi, 0.0
        for _ in range(self.n_blocks):
            v = sum(
                c * self._block_left(vec, k, self.action.links) for k, c in enumerate(self._coef)
            )
            scale = np.abs(v).max()
            vec, log_scale = v / scale, log_scale + np.log(scale)
        return log_scale

    def energy(self) -> tuple[float, float, float]:
        """``(V_c, T, E_mix)`` as reported by ``MixedEnergy``."""
        e_mix = 0.5 * (
            self.expectation(self.local_energy, 0)
            + self.expectation(self.local_energy, self.n_slices - 1)
        )
        v_c = self.expectation(self.potential, self.center)
        return v_c, e_mix - v_c, e_mix

    def _check_range(self, x: np.ndarray) -> None:
        """Raise if the marginal along the leading grid axis, the uniform translation grid
        ``x``, is not negligible at its edges at every slice."""
        for s in range(self.n_slices):
            p = self.marginal(s).reshape(x.size, -1).sum(axis=1)
            edge = max(abs(p[0]), abs(p[-1])) / np.abs(p).max()
            if edge > _EDGE_TOLERANCE:
                raise ValueError(
                    f"grid range [{x[0]:g}, {x[-1]:g}] too narrow: the "
                    f"marginal at slice {s} is {edge:.2g} of its peak at the edge"
                )


def _translation_grid(
    lam: float, tau: float, x_max: float, n_grid: int | None
) -> tuple[np.ndarray, float, np.ndarray]:
    """Uniform grid on ``[-x_max, x_max]``, its spacing and the free link
    ``exp(-(x - y)^2 / (4 lam tau))``; ``n_grid`` defaults to a spacing of
    ``sqrt(2 lam tau) / 3``. Raises ``ValueError`` if the spacing is too coarse."""
    width = np.sqrt(2.0 * lam * tau)
    if n_grid is None:
        n_grid = int(np.ceil(2 * x_max / (width / 3))) + 1
    x = np.linspace(-x_max, x_max, n_grid)
    h = x[1] - x[0]
    if h > _SPACING_PER_WIDTH * width:
        raise ValueError(
            f"grid spacing {h:.3g} too coarse for the link width {width:.3g}: use "
            f"n_grid >= {int(np.ceil(2 * x_max / (_SPACING_PER_WIDTH * width))) + 1}"
        )
    return x, h, np.exp(-((x[:, None] - x[None, :]) ** 2) / (4.0 * lam * tau))


def _rotor_grid(b_tau: float, n_nodes: int | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gauss–Legendre nodes and weights and the ``m = 0`` link kernel for one rotor.
    ``n_nodes`` defaults to ``lmax + 16``, the smallest value that resolves the kernel;
    raises ``ValueError`` below it."""
    lmax = rotor_lmax(b_tau)
    if n_nodes is None:
        n_nodes = lmax + 16
    if n_nodes < lmax + 16:
        raise ValueError(f"n_nodes must be >= {lmax + 16} to resolve the kernel (lmax={lmax})")
    z, w = np.polynomial.legendre.leggauss(n_nodes)
    return z, w, rotor_kernel_m0(z, b_tau, lmax)


# --------------------------------------------------------------------- rotors


def rotor_lmax(b_tau: float, cutoff: float = _LMAX_CUTOFF) -> int:
    """Smallest ``l`` with ``B tau l (l + 1) > cutoff``."""
    return int(np.ceil((-1 + np.sqrt(1 + 4 * cutoff / b_tau)) / 2))


def legendre_table(z: np.ndarray, lmax: int) -> np.ndarray:
    """``P_l(z)`` for ``l = 0..lmax``, shape ``(lmax + 1, len(z))`` (Bonnet recursion)."""
    p = np.empty((lmax + 1, z.size))
    p[0] = 1.0
    if lmax:
        p[1] = z
    for l in range(1, lmax):
        p[l + 1] = ((2 * l + 1) * z * p[l] - l * p[l - 1]) / (l + 1)
    return p


def rotor_kernel_m0(z: np.ndarray, B_tau: float, lmax: int | None = None) -> np.ndarray:
    """Free-rotor propagator integrated over the relative azimuth:

    ``K(z, z') = sum_l (2l + 1)/2 exp(-B tau l(l+1)) P_l(z) P_l(z')``,

    a conditional density on the measure ``dz'``. Follows from
    ``rho(cos gamma) = sum_l (2l+1)/(4 pi) exp(-B tau l(l+1)) P_l(cos gamma)`` and the
    addition theorem.
    """
    if lmax is None:
        lmax = rotor_lmax(B_tau)
    p = legendre_table(np.asarray(z, dtype=float), lmax)
    l = np.arange(lmax + 1)
    coef = (2 * l + 1) / 2 * np.exp(-B_tau * l * (l + 1))
    return (p.T * coef) @ p


def free_rotor_correlation(l: int, B: float, tau: float, ds: int) -> float:
    """``<P_l(u_s . u_s')>`` for free rotors with ``|s - s'| = ds``: the exact propagator
    composes, so this is ``exp(-B l(l+1) tau |ds|)`` for any action (V = 0)."""
    return float(np.exp(-B * l * (l + 1) * tau * abs(ds)))


def _z_matrix(lmax: int) -> np.ndarray:
    """``<l|cos theta|l'>`` in normalised ``m = 0`` Legendre functions."""
    l = np.arange(lmax)
    off = (l + 1) / np.sqrt((2 * l + 1) * (2 * l + 3))
    return np.diag(off, 1) + np.diag(off, -1)


def rotor_m0_energies(*, B: float, field: float, lmax: int) -> np.ndarray:
    """Eigenvalues of ``B L^2 - field cos theta`` in the ``m = 0`` sector (single dipole in
    a field), basis ``l = 0..lmax``, ascending."""
    l = np.arange(lmax + 1)
    off = -field * (l[:-1] + 1) / np.sqrt((2 * l[:-1] + 1) * (2 * l[:-1] + 3))
    return linalg.eigh_tridiagonal(B * l * (l + 1.0), off, eigvals_only=True)


def coupled_rotors_m0_energies(*, B: float, alpha: float, field: float, lmax: int) -> np.ndarray:
    """Eigenvalues of ``B (L1^2 + L2^2) + alpha z1 z2 - field (z1 + z2)`` in the
    ``m1 = m2 = 0`` sector, basis ``P_l1 P_l2`` with ``l1, l2 <= lmax``, ascending."""
    l = np.arange(lmax + 1)
    one = np.eye(lmax + 1)
    rot = np.diag(B * l * (l + 1.0))
    z = _z_matrix(lmax)
    h = (
        np.kron(rot, one)
        + np.kron(one, rot)
        + alpha * np.kron(z, z)
        - field * (np.kron(z, one) + np.kron(one, z))
    )
    return linalg.eigh(h, eigvals_only=True)


def rotor_vector_matrices(lmax: int) -> tuple[np.ndarray, np.ndarray]:
    """``(Z, P)``: matrices of ``n_z = cos theta`` and ``n_+ = n_x + i n_y`` in the
    spherical harmonics ``|l m>`` with ``l <= lmax`` (Condon–Shortley phases), index
    ``l^2 + l + m``. Both are real, ``n_- = P.T``, and the basis is truncated, so products
    are exact only on states with ``l <= lmax - 1``."""
    n = (lmax + 1) ** 2

    def idx(l: int, m: int) -> int:
        return l * l + l + m

    z = np.zeros((n, n))
    p = np.zeros((n, n))
    for l in range(lmax + 1):
        for m in range(-l, l + 1):
            if l < lmax:
                z[idx(l + 1, m), idx(l, m)] = np.sqrt(
                    ((l + 1) ** 2 - m**2) / ((2 * l + 1) * (2 * l + 3))
                )
                p[idx(l + 1, m + 1), idx(l, m)] = -np.sqrt(
                    (l + m + 1) * (l + m + 2) / ((2 * l + 1) * (2 * l + 3))
                )
            if l > 0 and m + 1 <= l - 1:
                p[idx(l - 1, m + 1), idx(l, m)] = np.sqrt(
                    (l - m) * (l - m - 1) / ((2 * l - 1) * (2 * l + 1))
                )
    return z + z.T, p


def dipolar_rotor_pair_energies(
    *, B: float, D: float, lmax: int, total_m: int = 0, n_levels: int = 1
) -> np.ndarray:
    """Lowest ``n_levels`` eigenvalues of ``B (L1^2 + L2^2) + D (n1.n2 - 3 n1z n2z)``,
    two linear rotors whose separation is along ``z`` (``DipoleDipole`` with
    ``D = C / (4 pi r^3)``), in the sector of total ``m1 + m2 = total_m`` (conserved:
    the coupling is symmetric about ``z``), basis ``l1, l2 <= lmax``, ascending.

    Uses ``n1.n2 - 3 n1z n2z = (n1+ n2- + n1- n2+) / 2 - 2 n1z n2z``.
    """
    z, p = rotor_vector_matrices(lmax)
    lm = [(l, m) for l in range(lmax + 1) for m in range(-l, l + 1)]
    sector = np.array(
        [
            (i, j)
            for i, (_, m1) in enumerate(lm)
            for j, (_, m2) in enumerate(lm)
            if m1 + m2 == total_m
        ]
    )
    a, b = sector[:, 0], sector[:, 1]

    def pair(x: np.ndarray, y: np.ndarray) -> np.ndarray:  # (x ⊗ y) restricted to the sector
        return x[np.ix_(a, a)] * y[np.ix_(b, b)]

    l_sq = np.array([l * (l + 1.0) for l, _ in lm])
    h = np.diag(B * (l_sq[a] + l_sq[b])) + D * (
        0.5 * (pair(p, p.T) + pair(p.T, p)) - 2.0 * pair(z, z)
    )
    return linalg.eigh(h, eigvals_only=True, subset_by_index=[0, n_levels - 1])


# ----------------------------------------------------------------- 1D grids


def grid_1d_energies(
    potential: Callable[[np.ndarray], np.ndarray],
    *,
    lam: float,
    x_max: float,
    n_grid: int,
    n_levels: int = 1,
) -> np.ndarray:
    """Lowest ``n_levels`` eigenvalues of ``-lam d^2/dx^2 + V(x)`` by sinc-DVR
    (Colbert–Miller) on the uniform grid ``[-x_max, x_max]``; converges exponentially in
    the spacing for smooth potentials."""
    x = np.linspace(-x_max, x_max, n_grid)
    h = x[1] - x[0]
    d = np.arange(n_grid)[:, None] - np.arange(n_grid)[None, :]
    with np.errstate(divide="ignore"):
        t = np.where(d == 0, np.pi**2 / 3, 2.0 * (-1.0) ** d / d.astype(float) ** 2)
    hamiltonian = lam / h**2 * t + np.diag(potential(x))
    return linalg.eigh(hamiltonian, eigvals_only=True, subset_by_index=[0, n_levels - 1])


# ----------------------------------------------------------------- AR(1) series


def ar1_series(
    rng: np.random.Generator, n: int, rho: float, size: tuple[int, ...] = ()
) -> np.ndarray:
    """Stationary AR(1) series ``x_t = rho x_{t-1} + sqrt(1 - rho^2) e_t`` with zero mean
    and unit marginal variance, shape ``(n,) + size``; the components along ``size`` are
    independent series."""
    from scipy.signal import lfilter

    e = rng.standard_normal((n, *size))
    e[1:] *= np.sqrt(1.0 - rho**2)
    return lfilter([1.0], [1.0, -rho], e, axis=0)


def ar1_tau_int(rho: float) -> float:
    """Integrated autocorrelation time ``1/2 + sum_{t>=1} rho^t`` of an AR(1) series."""
    return (1.0 + rho) / (2.0 * (1.0 - rho))


def ar1_mean_variance(n: int, rho: float) -> float:
    """Exact variance of the mean of ``n`` consecutive samples of :func:`ar1_series`,
    ``(1/n^2) sum_{i,j} rho^|i-j|``."""
    if rho == 0.0:
        return 1.0 / n
    return ((1.0 + rho) / (1.0 - rho) - 2.0 * rho * (1.0 - rho**n) / (n * (1.0 - rho) ** 2)) / n


def ar1_binning_expectation(n: int, rho: float, bin_size: int) -> float:
    """Exact expectation of the squared binning error ``var(bin means, ddof=1) / m`` for
    an AR(1) series of length ``n`` cut into ``m = n // bin_size`` consecutive bins (the
    trailing ``n - m bin_size`` samples unused).

    The bins are a stationary sequence, so ``E[sum_j (Y_j - Ybar)^2] = m (Var Y - Var
    Ybar)``. This differs from the true squared error ``ar1_mean_variance(m bin_size,
    rho)`` by the familiar bias of bins that are not much longer than ``tau_int``.
    """
    m = n // bin_size
    var_bin = ar1_mean_variance(bin_size, rho)
    var_all = ar1_mean_variance(m * bin_size, rho)
    return (var_bin - var_all) / (m - 1)
