"""The exact reference solutions, each against an independent result.

Units: hbar = 1 and lambda = hbar^2 / 2m, so the harmonic oscillator V = k x^2 / 2 has
omega = sqrt(2 lambda k).
"""

import numpy as np
import pytest

from helpers.reference import (
    EXTRAPOLATED,
    PRIMITIVE,
    GaussianPath,
    TransferMatrix,
    ar1_binning_expectation,
    ar1_mean_variance,
    coupled_rotors_m0_energies,
    dipolar_rotor_pair_energies,
    free_rotor_correlation,
    grid_1d_energies,
    rotor_m0_energies,
)

LAM = 0.5  # m = 1


def quartic_tm(beta, n_slices, action, *, k=1.0, alpha=0.5, x_max=6.0):
    """1D quartic oscillator V = k x^4 with GaussianTrial(alpha)."""
    return TransferMatrix.translation_1d(
        lam=LAM,
        potential=lambda x: k * x**4,
        log_psi=lambda x: -alpha * x**2,
        local_energy=lambda x: LAM * (2 * alpha - 4 * alpha**2 * x**2) + k * x**4,
        beta=beta,
        n_slices=n_slices,
        action=action,
        x_max=x_max,
    )


def dipole_tm(beta, n_slices, action, *, B=1.0, u=2.0, a=1.0):
    """Single linear rotor, V = -u cos(theta), FieldAlignedRotorTrial(a)."""
    return TransferMatrix.rotor_m0(
        B=B,
        potential=lambda z: -u * z,
        log_psi=lambda z: a * z,
        local_energy=lambda z: B * (2 * a * z - a**2 * (1 - z**2)) - u * z,
        beta=beta,
        n_slices=n_slices,
        action=action,
    )


def coupled_rotors_tm(beta, n_slices, action, *, B=1.0, alpha=1.0, u=1.0, a=0.5):
    """Two rotors, alpha z1 z2 - u (z1 + z2), FieldAlignedRotorTrial(a) on each."""

    def single(z):
        return B * (2 * a * z - a * a * (1 - z * z))

    return TransferMatrix.rotor_pair_m0(
        B=B,
        potential=lambda z1, z2: alpha * z1 * z2 - u * (z1 + z2),
        log_psi=lambda z1, z2: a * (z1 + z2),
        local_energy=lambda z1, z2: single(z1) + single(z2) + alpha * z1 * z2 - u * (z1 + z2),
        beta=beta,
        n_slices=n_slices,
        action=action,
    )


# ------------------------------------------------------------- Gaussian path


def test_gaussian_path_continuum_limit_and_normal_modes():
    """tau -> 0, beta -> infinity: E = omega / 2 for a trial that is not the ground state; two
    coupled oscillators V = (x1^2 + x2^2) / 2 + gamma x1 x2 have E_0 = (sqrt(1 + gamma) +
    sqrt(1 - gamma)) / 2."""
    k = 2.0
    path = GaussianPath(beta=20.0, n_slices=801, lam=LAM, k=k, trial_alpha=0.3)
    assert path.energy()[2] == pytest.approx(np.sqrt(2 * LAM * k) / 2, rel=1e-3)
    gamma = 0.5
    coupled = np.array([[1.0, gamma], [gamma, 1.0]])
    path = GaussianPath(beta=30.0, n_slices=1201, lam=LAM, k=coupled, trial_alpha=0.5)
    exact = (np.sqrt(1 + gamma) + np.sqrt(1 - gamma)) / 2
    assert path.energy()[2] == pytest.approx(exact, rel=2e-4)


def test_transfer_matrix_matches_gaussian_path():
    """Primitive action at finite tau and beta: marginals, energies and correlations agree."""
    k, alpha, beta, n_slices = 1.0, 0.35, 4.0, 33
    tm = TransferMatrix.translation_1d(
        lam=LAM,
        potential=lambda x: 0.5 * k * x**2,
        log_psi=lambda x: -alpha * x**2,
        local_energy=lambda x: LAM * (2 * alpha - 4 * alpha**2 * x**2) + 0.5 * k * x**2,
        beta=beta,
        n_slices=n_slices,
        action=PRIMITIVE,
    )
    path = GaussianPath(beta=beta, n_slices=n_slices, lam=LAM, k=k, trial_alpha=alpha)
    x2_tm = [tm.expectation(tm.nodes**2, s) for s in range(n_slices)]
    x2_gauss = [path.slice_covariance(s)[0, 0] for s in range(n_slices)]
    np.testing.assert_allclose(x2_tm, x2_gauss, rtol=1e-10)
    np.testing.assert_allclose(tm.energy(), path.energy(), rtol=1e-10)
    for s, t in [(0, 32), (3, 8)]:
        assert tm.correlation(tm.nodes, tm.nodes, s, t) == pytest.approx(
            path.covariance[s, 0, t, 0], rel=1e-10
        )


# ---------------------------------------------- transfer matrix vs diagonalisation


def test_extrapolated_converges_to_exact_diagonalisation_as_tau6():
    """Quartic oscillator: the extrapolated transfer matrix converges to the exact E_0 as
    tau^6, the primitive one as tau^2."""
    e0 = grid_1d_energies(lambda x: x**4, lam=LAM, x_max=6.0, n_grid=301)[0]
    beta = 16.0

    def errors(action, links_list):
        return [
            quartic_tm(beta, links + 1, action, x_max=5.0).energy()[2] - e0 for links in links_list
        ]

    err6 = errors(EXTRAPOLATED, (256, 512, 1024))
    assert abs(err6[-1]) < 2e-8
    assert np.log2(abs(err6[1] / err6[2])) == pytest.approx(6.0, abs=0.3)
    err2 = errors(PRIMITIVE, (128, 256))
    assert np.log2(abs(err2[0] / err2[1])) == pytest.approx(2.0, abs=0.2)


def test_rotor_transfer_matrices_match_diagonalisation():
    """A dipole in a field (m = 0 transfer matrix, beta -> infinity), and two coupled rotors."""
    e0 = rotor_m0_energies(B=1.0, field=2.0, lmax=40)[0]
    tm = dipole_tm(beta=20.0, n_slices=641, action=EXTRAPOLATED)
    assert tm.energy()[2] == pytest.approx(e0, rel=1e-7)
    e0 = coupled_rotors_m0_energies(B=1.0, alpha=1.0, field=1.0, lmax=20)[0]
    assert coupled_rotors_tm(8.0, 65, EXTRAPOLATED).energy()[2] == pytest.approx(e0, abs=5e-6)


def test_free_rotor_correlations_from_transfer_matrix():
    """V = 0, Psi_T = 1: <z_s z_s'> = free_rotor_correlation(1, ...) / 3 for the m = 0 part."""
    B, n_slices = 1.0, 9
    tm = TransferMatrix.rotor_m0(
        B=B,
        potential=lambda z: 0 * z,
        log_psi=lambda z: 0 * z,
        local_energy=lambda z: 0 * z,
        beta=1.0,
        n_slices=n_slices,
        action=PRIMITIVE,
    )
    for s, t in [(0, 0), (0, 1), (2, 7), (0, 8)]:
        expected = free_rotor_correlation(1, B, tm.tau, t - s) / 3
        assert tm.correlation(tm.nodes, tm.nodes, s, t) == pytest.approx(expected, rel=1e-10)
    assert free_rotor_correlation(2, B, tm.tau, 3) == pytest.approx(np.exp(-6 * B * 3 * tm.tau))


# ------------------------------------------------------------ diagonalisations


def test_diagonalisations_against_analytic_limits():
    quartic = grid_1d_energies(lambda x: x**4, lam=LAM, x_max=8.0, n_grid=401, n_levels=4)
    assert quartic[0] == pytest.approx(0.667986259155777, rel=1e-12)  # literature value
    ho = grid_1d_energies(lambda x: 0.5 * x**2, lam=LAM, x_max=10.0, n_grid=201, n_levels=3)
    np.testing.assert_allclose(ho, [0.5, 1.5, 2.5], rtol=1e-12)
    np.testing.assert_allclose(  # free rotor: E = B l (l + 1)
        rotor_m0_energies(B=1.5, field=0.0, lmax=5),
        1.5 * np.arange(6) * np.arange(1, 7),
        atol=1e-12,
    )
    u = 1e-2  # weak field: E_0 = -u^2 / (6 B)
    assert rotor_m0_energies(B=1.0, field=u, lmax=10)[0] == pytest.approx(-(u**2) / 6, rel=1e-4)
    single = rotor_m0_energies(B=1.0, field=1.0, lmax=30)[0]
    uncoupled = coupled_rotors_m0_energies(B=1.0, alpha=0.0, field=1.0, lmax=20)[0]
    assert uncoupled == pytest.approx(2 * single, rel=1e-12)
    d = 1e-2  # weak dipolar coupling: E_0 = -<V^2> / (4 B) = -d^2 / 6
    assert dipolar_rotor_pair_energies(B=1.0, D=d, lmax=6)[0] == pytest.approx(
        -(d**2) / 6, rel=1e-3
    )


def test_ar1_formulas_match_brute_force():
    n, rho, b = 37, 0.7, 4
    idx = np.arange(n)
    cov = rho ** np.abs(idx[:, None] - idx[None, :])
    assert ar1_mean_variance(n, rho) == pytest.approx(cov.sum() / n**2, rel=1e-12)
    m = n // b  # bin means by quadratic forms, the trailing samples dropped
    avg = np.kron(np.eye(m), np.full((1, b), 1.0 / b))
    q = avg.T @ (np.eye(m) - 1.0 / m) @ avg
    expected = np.trace(q @ cov[: m * b, : m * b]) / (m - 1) / m
    assert ar1_binning_expectation(n, rho, b) == pytest.approx(expected, rel=1e-12)
