"""Physics regression: two dipolar rotors at a fixed separation ``r`` along z,

    H = B (L1^2 + L2^2) + D (n1.n2 - 3 n1z n2z),    D = C / (4 pi r^3),

from ``DipoleDipole(C)`` with ``C = 4 pi r^3 D``. Zero translational ``lam`` pins the
positions (they start as constant worldlines, so only rotation moves are used). Unlike the
other rotor tests, the pair term depends on all orientation components, not on ``cos
theta`` alone: the ``x`` and ``y`` parts of ``n1.n2`` couple the ``m = +-1`` states.

Reference: ``dipolar_rotor_pair_energies`` (exact diagonalisation in ``|l1 m1 l2 m2>``,
converged in ``lmax``; the ground state is in the sector of total ``m1 + m2 = 0``, which
the coupling conserves).

The trial is ``ln Psi_T = a (n1z^2 + n2z^2) + b n1z n2z + c n1.n2``, a custom term whose
derivatives are analytic (``grad_S n_z^2 = 2 n_z (zhat - n_z n)``, ``nabla_S^2 n_z^2 =
2 - 6 n_z^2``, ``nabla_S^2 n_z = -2 n_z``, ``nabla_S^2 n1.n2 = -2 n1.n2``);
``pigs.testing.check_trial`` verifies them. The ``n1.n2`` term puts the ``m = +-1``
correlations into the trial: the variance of the mixed estimator drops by a factor ~50.

Systematic errors, both required to be below 0.2 of the statistical error:

* ``beta``: the mixed estimator obeys, rigorously (spectral decomposition of the
  projected trial; ``Delta`` is the gap of the ``M = 0`` sector, a lower bound for the gap
  to the lowest state the trial overlaps),

      0 <= E_mix(beta) - E_0 <= exp(-beta Delta) (<H>_T - E_0) / c0^2,

  with ``<H>_T`` the trial's energy expectation and ``c0^2`` its squared normalised overlap
  with the ground state. Both come from expanding the trial in ``|l1 m1> |l2 m2>`` (it
  depends on ``z1``, ``z2`` and the relative azimuth: Gauss-Legendre quadrature in ``z``,
  Fourier in the azimuth; see ``expand_trial``) and diagonalising ``H``.
* ``tau``: no exact reference exists for the full model. ESTIMATE: the ``zz``-only
  analogue ``-2 D z1 z2`` (``m1 = m2 = 0`` sector, with the same trial) has an exact
  finite-``tau`` transfer matrix and an exact ``E_0`` by diagonalisation, so
  ``TM(beta, M) - E_0`` of that model, which contains both the ``tau`` error and a ``beta``
  error well below the bound above, is taken as the size of the ``tau`` error here.
"""

from __future__ import annotations

from functools import cache
from math import factorial

import numpy as np
import pytest
from numba import njit
from scipy import linalg, special

import pigs
from helpers.physics import collect
from helpers.reference import (
    EXTRAPOLATED,
    TransferMatrix,
    coupled_rotors_m0_energies,
    dipolar_rotor_pair_energies,
    rotor_vector_matrices,
)
from helpers.stats import assert_mean_close
from pigs.testing import check_trial

pytestmark = [pytest.mark.slow, pytest.mark.filterwarnings("error")]

B = 1.0
D = 2.0
SEPARATION = 1.3  # r; any value, C = 4 pi r^3 D
LMAX = 14  # converged: test_reference.py checks lmax 8 vs 12 to 1e-10
# Trial ln Psi_T = A (n1z^2 + n2z^2) + B_ZZ n1z n2z + C_DOT n1.n2, found by minimising the
# variance of the local energy over the trial's overlap expansion (|H psi|^2 / |psi|^2 -
# <H>_T^2, Nelder-Mead from (0.5, 0.5, 0.3)): c0^2 = 0.9994, variance 0.05 (against 2.6 for
# the best trial without the n1.n2 term and 3.9 for the worst one tried).
TRIAL = (0.03, 1.33, -0.43)

BETA = 10.0
N_SLICES = 81  # tau = 1/8
LEVELS = 2
SEED = 20260102
N_TUNE = 400
N_BURN = 400
N_BLOCKS = 512
SWEEPS_PER_BLOCK = 3000  # 1.5M sweeps, ~0.05 ms each

INITIAL_X = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, SEPARATION]])


# ------------------------------------------------------------------- the trial


@njit(nogil=True)
def _one_body(x, u, p, species_p, params):
    return params[0] * u[2] * u[2]


@njit(nogil=True)
def _one_body_derivs(x, u, p, species_p, params, grad_x, grad_u):
    a = params[0]
    for k in range(3):
        grad_u[k] += -2.0 * a * u[2] * u[2] * u[k]
    grad_u[2] += 2.0 * a * u[2]
    return 0.0, a * (2.0 - 6.0 * u[2] * u[2])


@njit(nogil=True)
def _pair(dr, ui, uj, i, j, species_i, species_j, params):
    return params[1] * ui[2] * uj[2] + params[2] * (ui[0] * uj[0] + ui[1] * uj[1] + ui[2] * uj[2])


@njit(nogil=True)
def _pair_derivs(dr, ui, uj, i, j, species_i, species_j, params, grad_dr, grad_ui, grad_uj):
    b = params[1]
    c = params[2]
    dot = ui[0] * uj[0] + ui[1] * uj[1] + ui[2] * uj[2]
    for k in range(3):
        grad_ui[k] += -b * uj[2] * ui[2] * ui[k] + c * (uj[k] - dot * ui[k])
        grad_uj[k] += -b * ui[2] * uj[2] * uj[k] + c * (ui[k] - dot * uj[k])
    grad_ui[2] += b * uj[2]
    grad_uj[2] += b * ui[2]
    lap = -2.0 * (b * ui[2] * uj[2] + c * dot)
    return 0.0, lap, lap


def make_trial(a: float, b: float, c: float = 0.0) -> pigs.TrialWavefunction:
    return pigs.TrialWavefunction(
        _one_body,
        _one_body_derivs,
        _pair,
        _pair_derivs,
        params=np.array([a, b, c]),
        name="z-squared Jastrow",
    )


def log_trial(z1, z2, cos_dphi, a: float, b: float, c: float):
    """``ln Psi_T`` from ``z1, z2`` and the cosine of the relative azimuth."""
    n_dot = z1 * z2 + np.sqrt(1 - z1 * z1) * np.sqrt(1 - z2 * z2) * cos_dphi
    return a * (z1 * z1 + z2 * z2) + b * z1 * z2 + c * n_dot


def make_system(b_rot: float = B) -> pigs.System:
    return pigs.System(2, translation=pigs.Translation(3, 0.0), rotation=pigs.LinearRotor(B=b_rot))


# ------------------------------------------------------------ exact references


def sector_hamiltonian(b_rot: float, d: float, lmax: int):
    """``H`` in the total-``m = 0`` sector as in ``dipolar_rotor_pair_energies``; returns
    ``(H, a, b, lm)``: the matrix, the single-rotor indices of each basis state and the
    ``(l, m)`` list."""
    z, p = rotor_vector_matrices(lmax)
    lm = [(l, m) for l in range(lmax + 1) for m in range(-l, l + 1)]
    sector = np.array(
        [(i, j) for i, (_, m1) in enumerate(lm) for j, (_, m2) in enumerate(lm) if m1 + m2 == 0]
    )
    a, b = sector[:, 0], sector[:, 1]

    def pair(x, y):
        return x[np.ix_(a, a)] * y[np.ix_(b, b)]

    l_sq = np.array([l * (l + 1.0) for l, _ in lm])
    h = np.diag(b_rot * (l_sq[a] + l_sq[b])) + d * (
        0.5 * (pair(p, p.T) + pair(p.T, p)) - 2.0 * pair(z, z)
    )
    return h, a, b, lm


def expand_trial(trial: tuple[float, float, float], a, b, lm, n_z: int = 48, n_phi: int = 64):
    """Coefficients of ``Psi_T`` in the sector basis ``|l1 m> |l2 -m>`` (Condon-Shortley
    phases, as the reference matrices).

    ``Psi_T`` depends on ``z1, z2`` and ``dphi = phi1 - phi2``; its Fourier component
    ``F_m(z1, z2) = int d(dphi) e^{-i m dphi} Psi_T`` (even in ``dphi``, so real) gives
    ``<l1 m; l2 -m | Psi_T> = (-1)^m 2 pi int dz1 dz2 N P_l1^m(z1) N P_l2^m(z2) F_m``
    by Gauss-Legendre quadrature in ``z`` and the trapezoid rule in ``dphi``. Checked
    against ``3 + n1.n2`` (amplitudes ``3 * 4 pi`` and ``(-1)^m 4 pi / 3``) while writing.
    """
    x, w = np.polynomial.legendre.leggauss(n_z)
    cos_dphi = np.cos(2 * np.pi * np.arange(n_phi) / n_phi)
    psi = np.exp(log_trial(x[:, None, None], x[None, :, None], cos_dphi, *trial))
    f_m = np.fft.rfft(psi, axis=2).real * (2 * np.pi / n_phi)
    vec = np.zeros(len(a))
    for k, (i, j) in enumerate(zip(a, b, strict=True)):
        (l1, m), (l2, _) = lm[i], lm[j]
        m = abs(m)
        p1, p2 = (
            np.sqrt((2 * l + 1) / (4 * np.pi) * factorial(l - m) / factorial(l + m))
            * special.lpmv(m, l, x)
            for l in (l1, l2)
        )
        vec[k] = (-1) ** m * 2 * np.pi * ((p1 * w) @ f_m[:, :, m] @ (p2 * w))
    return vec


@cache
def exact_levels(b_rot: float = B, d: float = D) -> np.ndarray:
    return dipolar_rotor_pair_energies(B=b_rot, D=d, lmax=LMAX, n_levels=2)


@cache
def beta_bound(trial: tuple[float, float, float], beta: float) -> tuple[float, float, float, float]:
    """``(bound, <H>_T, c0^2, Delta)`` of the mixed-estimator beta error (module docstring);
    ``Delta`` is the gap of the whole ``M = 0`` sector."""
    h, a, b, lm = sector_hamiltonian(B, D, LMAX)
    values, vectors = linalg.eigh(h)
    e0, delta = values[0], values[1] - values[0]
    psi = expand_trial(trial, a, b, lm)
    norm = psi @ psi
    energy = psi @ h @ psi / norm
    c0_sq = (vectors[:, 0] @ psi) ** 2 / norm
    bound = np.exp(-beta * delta) * (energy - e0) / c0_sq
    return float(bound), float(energy), float(c0_sq), float(delta)


def zz_model(beta: float, n_slices: int, trial: tuple[float, float, float]) -> TransferMatrix:
    """Exact transfer matrix of the ``zz``-only analogue, potential ``-2 D z1 z2``, with the
    ``z`` part of the trial (``n1.n2 -> z1 z2``). ``E_L = V - B sum_i [(1 - z_i^2)
    (f_ii + f_i^2) - 2 z_i f_i]`` for ``f = ln Psi_T`` in the ``m = 0`` sector."""
    a_t, b_t = trial[0], trial[1] + trial[2]

    def potential(z1, z2):
        return -2.0 * D * z1 * z2

    def local_energy(z1, z2):
        total = potential(z1, z2)
        for z, other in ((z1, z2), (z2, z1)):
            f_z = 2 * a_t * z + b_t * other
            total = total - B * ((1 - z * z) * (2 * a_t + f_z**2) - 2 * z * f_z)
        return total

    return TransferMatrix.rotor_pair_m0(
        B=B,
        potential=potential,
        log_psi=lambda z1, z2: a_t * (z1 * z1 + z2 * z2) + b_t * z1 * z2,
        local_energy=local_energy,
        beta=beta,
        n_slices=n_slices,
        action=EXTRAPOLATED,
    )


@cache
def zz_exact() -> float:
    return float(coupled_rotors_m0_energies(B=B, alpha=-2.0 * D, field=0.0, lmax=24)[0])


# ----------------------------------------------------------------- simulations


@cache
def simulation(trial: tuple[float, float, float]) -> pigs.Simulation:
    return pigs.Simulation(
        make_system(),
        pigs.DipoleDipole(4 * np.pi * SEPARATION**3 * D),
        make_trial(*trial),
        pigs.TimeGrid(BETA, N_SLICES),
        moves=pigs.MoveSchedule(
            [(pigs.Bisection("rotation", levels=LEVELS), 1.0), (pigs.RigidMove("rotation"), 0.1)]
        ),
        observables=[pigs.MixedEnergy()],
        rng=SEED,
        initial=(INITIAL_X, np.tile([0.0, 0.0, 1.0], (2, 1))),
    )


@cache
def samples(trial: tuple[float, float, float]) -> np.ndarray:
    """Block means of the total ``E_mix`` (``MixedEnergy`` is per particle: x 2)."""
    sim = simulation(trial)
    sim.equilibrate(N_TUNE, tune=True)
    sim.equilibrate(N_BURN)
    return collect(sim, N_BLOCKS, SWEEPS_PER_BLOCK)["energy"][:, 2] * 2


def test_energy_matches_exact_ground_state():
    """E_mix = E_0 of the dipolar pair (diagonalisation), with the beta error bounded by
    the rigorous mixed-estimator bound and the tau error estimated from the zz-only
    analogue, both below 0.2 of the statistical error."""
    e_mix = samples(TRIAL)
    e0 = float(exact_levels()[0])
    result = assert_mean_close(e_mix, e0)
    bound, energy_t, c0_sq, delta = beta_bound(TRIAL, BETA)
    tau_estimate = zz_model(BETA, N_SLICES, TRIAL).energy()[2] - zz_exact()
    print(
        f"E0 {e0:.6f} mean {float(result.mean):.6f} SE {float(result.error):.2e} "
        f"({abs(float(result.error) / e0):.1e} |E0|) z {float(result.z):.2f}; "
        f"beta bound {bound:.2e} (<H>_T {energy_t:.4f}, c0^2 {c0_sq:.5f}, gap {delta:.4f}); "
        f"tau estimate {tau_estimate:.2e}"
    )
    assert bound < 0.2 * result.error
    assert abs(tau_estimate) < 0.2 * result.error  # an estimate, not a bound
    # Discriminating: B or D off by 5% is inconsistent with the samples.
    for b_rot, d in ((1.05 * B, D), (B, 1.05 * D)):
        other = dipolar_rotor_pair_energies(B=b_rot, D=d, lmax=LMAX)[0]
        z = (float(result.mean) - other) / float(result.error)
        print("sensitivity B, D =", b_rot, d, "z", z)
        assert abs(z) > 3.9


def test_positions_never_move():
    """With lam = 0 the worldlines stay exactly where they started."""
    samples(TRIAL)
    x = simulation(TRIAL).path.x
    np.testing.assert_array_equal(x, np.broadcast_to(INITIAL_X, x.shape))


def test_samples_are_inconsistent_with_the_zz_only_model():
    """The model without the x and y parts of n1.n2 has a different ground state energy
    (-0.4548 against -0.6228); the samples must reject it, which shows the transverse
    components matter."""
    e_mix = samples(TRIAL)
    result = assert_mean_close(e_mix, float(exact_levels()[0]))
    z = (float(result.mean) - zz_exact()) / float(result.error)
    print("zz-only E0", zz_exact(), "z", z)
    assert abs(z) > 3.9


def test_trial_derivatives_are_consistent():
    """The custom trial's gradients and Laplace-Beltrami operators agree with finite
    differences of its ln Psi."""
    check_trial(make_trial(*TRIAL), make_system(), np.random.default_rng(7))
