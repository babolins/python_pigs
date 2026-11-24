"""Tests for the exact reference solutions (IMPLEMENTATION_PLAN §0.3, step 0.4).

Units: hbar = 1 and lambda = hbar^2 / 2m, so the harmonic oscillator V = k x^2 / 2 has
omega = sqrt(2 lambda k).
"""

import time

import numpy as np
import pytest

from helpers.reference import (
    EXTRAPOLATED,
    PRIMITIVE,
    GaussianPath,
    TransferMatrix,
    ar1_binning_expectation,
    ar1_mean_variance,
    ar1_series,
    ar1_tau_int,
    coupled_rotors_m0_energies,
    dipolar_rotor_pair_energies,
    free_rotor_correlation,
    grid_1d_energies,
    rotor_kernel_m0,
    rotor_m0_energies,
    rotor_vector_matrices,
)
from helpers.stats import z_critical

LAM = 0.5  # m = 1


def ho_omega(k, lam=LAM):
    return np.sqrt(2 * lam * k)


def quartic_tm(beta, n_slices, action, *, k=1.0, alpha=0.5, x_max=6.0, n_grid=None):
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
        n_grid=n_grid,
    )


def dipole_tm(beta, n_slices, action, *, B=1.0, u=2.0, a=1.0, n_nodes=None):
    """Single linear rotor, V = -u cos(theta), FieldAlignedRotorTrial(a)."""
    return TransferMatrix.rotor_m0(
        B=B,
        potential=lambda z: -u * z,
        log_psi=lambda z: a * z,
        local_energy=lambda z: B * (2 * a * z - a**2 * (1 - z**2)) - u * z,
        beta=beta,
        n_slices=n_slices,
        action=action,
        n_nodes=n_nodes,
    )


def order_of_convergence(taus, errors):
    return np.polyfit(np.log(taus), np.log(np.abs(errors)), 1)[0]


# ------------------------------------------------------------- Gaussian path


def test_gaussian_path_continuum_limit():
    """tau -> 0 and beta -> infinity: E = omega/2 and <x^2> = 1/(2 m omega), for a trial
    function that is not the ground state. The primitive error is O(tau^2)."""
    k, alpha = 2.0, 0.3  # not exact: the ground state has alpha = m omega / 2 ~ 0.71
    omega = ho_omega(k)
    exact = {"E": omega / 2, "x2": LAM / omega, "V_c": omega / 4}  # <x^2> = 1/(2 m omega)
    taus: list[float] = []
    values: dict[str, list[float]] = {name: [] for name in exact}
    for n_slices in (201, 401, 801):
        path = GaussianPath(beta=20.0, n_slices=n_slices, lam=LAM, k=k, trial_alpha=alpha)
        v_c, t, e = path.energy()
        assert t == pytest.approx(e - v_c)
        taus.append(path.tau)
        values["E"].append(e)
        values["x2"].append(path.slice_covariance(path.center)[0, 0])
        values["V_c"].append(v_c)
    for name, v in values.items():
        assert v[-1] == pytest.approx(exact[name], rel=1e-3)
        errors = np.array(v) - exact[name]
        assert order_of_convergence(taus, errors) == pytest.approx(2.0, abs=0.05)
        # Richardson extrapolation of the tau^2 error recovers the continuum value.
        assert (4 * v[-1] - v[-2]) / 3 == pytest.approx(exact[name], rel=1e-5)


def test_gaussian_path_exact_trial_gives_constant_local_energy():
    """With Psi_T = psi_0 the local energy is omega/2 everywhere, at any tau."""
    k = 1.0
    omega = ho_omega(k)
    path = GaussianPath(beta=3.0, n_slices=7, lam=LAM, k=k, trial_alpha=omega / (4 * LAM))
    assert path.energy()[2] == pytest.approx(omega / 2, rel=1e-13)


def test_gaussian_path_normal_modes():
    """Two coupled 1D oscillators (10.3): V = (x1^2 + x2^2)/2 + gamma x1 x2 has
    E_0 = (sqrt(1 + gamma) + sqrt(1 - gamma)) / 2 for m = 1."""
    gamma = 0.5
    K = np.array([[1.0, gamma], [gamma, 1.0]])
    path = GaussianPath(beta=30.0, n_slices=1201, lam=LAM, k=K, trial_alpha=0.5)
    exact = (np.sqrt(1 + gamma) + np.sqrt(1 - gamma)) / 2
    assert path.energy()[2] == pytest.approx(exact, rel=2e-4)


def test_gaussian_path_per_coordinate_lambda():
    """A mixture: independent coordinates with different lambda give additive energies."""
    lam = np.array([0.5, 0.25])
    path = GaussianPath(beta=30.0, n_slices=801, lam=lam, k=1.0, trial_alpha=0.4)
    e = path.energy()[2]
    singles = [
        GaussianPath(beta=30.0, n_slices=801, lam=l, k=1.0, trial_alpha=0.4).energy()[2]
        for l in lam
    ]
    assert e == pytest.approx(sum(singles), rel=1e-12)
    assert e == pytest.approx(sum(np.sqrt(2 * lam) / 2), rel=1e-3)


def test_gaussian_path_validates_input():
    with pytest.raises(ValueError, match="odd"):
        GaussianPath(beta=1.0, n_slices=4, lam=LAM, k=1.0, trial_alpha=0.5)
    with pytest.raises(ValueError, match="positive definite"):
        GaussianPath(beta=1.0, n_slices=5, lam=LAM, k=0.0, trial_alpha=0.0)


# ----------------------------------------------------------- transfer matrix


def test_transfer_matrix_matches_gaussian_path():
    """Primitive transfer matrix on a grid == Gaussian path covariance, to grid accuracy,
    at finite tau and beta, for every slice."""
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
    x2_tm = np.array([tm.expectation(tm.nodes**2, s) for s in range(n_slices)])
    x2_gauss = np.array([path.slice_covariance(s)[0, 0] for s in range(n_slices)])
    np.testing.assert_allclose(x2_tm, x2_gauss, rtol=1e-10)
    np.testing.assert_allclose(tm.energy(), path.energy(), rtol=1e-10)


def test_marginals_are_normalised_and_symmetric():
    tm = quartic_tm(beta=2.0, n_slices=17, action=EXTRAPOLATED)
    for s in range(tm.n_slices):
        p = tm.marginal(s)
        assert p.sum() == pytest.approx(1.0, rel=1e-13)
        np.testing.assert_allclose(p, tm.marginal(tm.n_slices - 1 - s), atol=1e-13)
        np.testing.assert_allclose(p, p[::-1], atol=1e-13)  # V and Psi_T are even


def test_marginals_agree_with_insertion_sweep():
    """The forward/backward marginals (with partial products inside extrapolated blocks)
    agree with the independent insertion sweep used for correlations, at every slice."""
    tm = quartic_tm(beta=2.0, n_slices=17, action=EXTRAPOLATED)
    ones = np.ones_like(tm.nodes)
    f = tm.nodes**2  # varies with s, since Psi_T is not the ground state
    for s in range(tm.n_slices):
        assert tm.expectation(f, s) == pytest.approx(tm.correlation(f, ones, s, 0), rel=1e-11)


def test_extrapolated_constant_potential_block_weight():
    """For constant V the extrapolated block weight is exactly exp(-4 tau V)."""
    for action in (PRIMITIVE, EXTRAPOLATED):
        weight = sum(c * np.exp(-0.3 * 1.7 * np.sum(a)) for c, a in action.terms)
        assert weight == pytest.approx(np.exp(-0.3 * 1.7 * action.links), rel=1e-14)


def test_extrapolated_converges_to_exact_diagonalisation_as_tau6():
    """Quartic oscillator: the extrapolated transfer matrix converges to the exact E_0 as
    tau^6; the primitive one as tau^2.

    The tau^6 regime only starts at small tau: the extrapolation combines steps up to
    4 tau, and the commutators of x^4 grow quickly. The local order is ~4.5 at tau = 1/8,
    ~5.4 at 1/32 and ~5.9 at 1/64 (the block operator's eigenvalue behaves the same way,
    so this is the method, not the sweep).
    """
    e0 = grid_1d_energies(lambda x: x**4, lam=LAM, x_max=6.0, n_grid=301)[0]
    beta = 16.0

    def errors(action, links_list):
        taus = [beta / links for links in links_list]
        errs = [
            quartic_tm(beta, links + 1, action, x_max=5.0).energy()[2] - e0 for links in links_list
        ]
        return taus, errs

    taus, err6 = errors(EXTRAPOLATED, (128, 256, 512, 1024))
    assert np.all(np.diff(np.abs(err6)) < 0)
    assert abs(err6[-1]) < 2e-8
    local_orders = np.diff(np.log(np.abs(err6))) / np.diff(np.log(taus))
    assert np.all(np.diff(local_orders) > 0)  # approaching the asymptotic order from below
    assert local_orders[-1] == pytest.approx(6.0, abs=0.2)

    taus, err2 = errors(PRIMITIVE, (128, 256, 512))
    assert order_of_convergence(taus, err2) == pytest.approx(2.0, abs=0.1)
    assert abs(err6[1]) < abs(err2[1]) / 50  # tau = 1/16


def test_rotor_transfer_matrix_matches_diagonalisation():
    """Single dipole in a field: the m = 0 transfer matrix converges to the exact ground
    state as beta -> infinity."""
    B, u = 1.0, 2.0
    e0 = rotor_m0_energies(B=B, field=u, lmax=40)[0]
    tm = dipole_tm(beta=20.0, n_slices=641, action=EXTRAPOLATED, B=B, u=u)
    assert tm.energy()[2] == pytest.approx(e0, rel=1e-7)
    # Primitive at the same tau is visibly worse, but close.
    prim = dipole_tm(beta=20.0, n_slices=641, action=PRIMITIVE, B=B, u=u)
    assert abs(prim.energy()[2] - e0) > 100 * abs(tm.energy()[2] - e0)
    assert prim.energy()[2] == pytest.approx(e0, rel=1e-2)


def test_rotor_kernel_is_a_conditional_density():
    """The azimuth-integrated free-rotor link integrates to 1 over z' and is symmetric."""
    nodes, weights = np.polynomial.legendre.leggauss(80)
    kern = rotor_kernel_m0(nodes, B_tau=0.05)
    np.testing.assert_allclose(kern @ weights, 1.0, rtol=1e-12)
    np.testing.assert_allclose(kern, kern.T, rtol=1e-12, atol=1e-14)


def test_rotor_kernel_composes():
    """rho(2 tau) = rho(tau) * rho(tau): the exact propagator composes."""
    nodes, weights = np.polynomial.legendre.leggauss(80)
    k1 = rotor_kernel_m0(nodes, B_tau=0.05)
    k2 = rotor_kernel_m0(nodes, B_tau=0.10)
    np.testing.assert_allclose((k1 * weights) @ k1, k2, rtol=1e-10, atol=1e-12)


def test_free_rotor_correlations_from_transfer_matrix():
    """With V = 0 and Psi_T = 1: <P_1(z_s) P_1(z_s')> = <z_s z_s'> = exp(-2 B tau |s-s'|)/3,
    i.e. free_rotor_correlation(1, ...) / 3 for the m = 0 projection."""
    B, beta, n_slices = 1.0, 1.0, 9
    tm = TransferMatrix.rotor_m0(
        B=B,
        potential=lambda z: 0 * z,
        log_psi=lambda z: 0 * z,
        local_energy=lambda z: 0 * z,
        beta=beta,
        n_slices=n_slices,
        action=PRIMITIVE,
    )
    tau = tm.tau
    for s, t in [(0, 0), (0, 1), (2, 7), (0, 8)]:
        expected = free_rotor_correlation(1, B, tau, t - s) / 3
        assert tm.correlation(tm.nodes, tm.nodes, s, t) == pytest.approx(expected, rel=1e-10)
    assert free_rotor_correlation(2, B, tau, 3) == pytest.approx(np.exp(-6 * B * 3 * tau))
    assert free_rotor_correlation(0, B, tau, 5) == 1.0


def test_correlation_matches_gaussian_covariance():
    k, alpha, beta, n_slices = 1.0, 0.35, 2.0, 17
    tm = TransferMatrix.translation_1d(
        lam=LAM,
        potential=lambda x: 0.5 * k * x**2,
        log_psi=lambda x: -alpha * x**2,
        local_energy=lambda x: 0 * x,
        beta=beta,
        n_slices=n_slices,
        action=PRIMITIVE,
    )
    path = GaussianPath(beta=beta, n_slices=n_slices, lam=LAM, k=k, trial_alpha=alpha)
    for s, t in [(0, 16), (3, 8), (8, 8)]:
        assert tm.correlation(tm.nodes, tm.nodes, s, t) == pytest.approx(
            path.covariance[s, 0, t, 0], rel=1e-10
        )


# ---------------------------------------------------- grid / basis convergence


def test_transfer_matrix_grid_is_converged():
    """Edge case: refining the grid and extending its range changes the results by far
    less than 1e-6 relative."""
    base = quartic_tm(beta=8.0, n_slices=65, action=EXTRAPOLATED)
    finer = quartic_tm(beta=8.0, n_slices=65, action=EXTRAPOLATED, n_grid=2 * base.nodes.size)
    wider = quartic_tm(
        beta=8.0, n_slices=65, action=EXTRAPOLATED, x_max=9.0, n_grid=int(base.nodes.size * 1.5)
    )
    for other in (finer, wider):
        np.testing.assert_allclose(other.energy(), base.energy(), rtol=1e-9)
        c = base.center
        assert other.expectation(other.nodes**2, c) == pytest.approx(
            base.expectation(base.nodes**2, c), rel=1e-9
        )


def test_transfer_matrix_rejects_unconverged_grids():
    """The builder checks its own grid: too coarse for the link width, or too narrow for
    the density."""
    with pytest.raises(ValueError, match="spacing"):
        quartic_tm(beta=8.0, n_slices=65, action=EXTRAPOLATED, n_grid=41)
    with pytest.raises(ValueError, match="range"):
        quartic_tm(beta=8.0, n_slices=65, action=EXTRAPOLATED, x_max=1.5)


def test_rotor_transfer_matrix_nodes_are_converged():
    base = dipole_tm(beta=8.0, n_slices=65, action=EXTRAPOLATED)
    finer = dipole_tm(beta=8.0, n_slices=65, action=EXTRAPOLATED, n_nodes=2 * base.nodes.size)
    np.testing.assert_allclose(finer.energy(), base.energy(), rtol=1e-10)


def test_transfer_matrix_validates_slices():
    with pytest.raises(ValueError, match="multiple of 8"):
        quartic_tm(beta=1.0, n_slices=11, action=EXTRAPOLATED)
    with pytest.raises(ValueError, match="odd"):
        quartic_tm(beta=1.0, n_slices=10, action=PRIMITIVE)


def test_grid_diagonalisation_converges():
    """Sinc-DVR converges exponentially; the quartic E_0 matches the literature value for
    H = p^2/2 + x^4."""
    coarse = grid_1d_energies(lambda x: x**4, lam=LAM, x_max=6.0, n_grid=121, n_levels=4)
    fine = grid_1d_energies(lambda x: x**4, lam=LAM, x_max=8.0, n_grid=401, n_levels=4)
    np.testing.assert_allclose(coarse, fine, rtol=1e-10)
    assert fine[0] == pytest.approx(0.667986259155777, rel=1e-12)
    ho = grid_1d_energies(lambda x: 0.5 * x**2, lam=LAM, x_max=10.0, n_grid=201, n_levels=3)
    np.testing.assert_allclose(ho, [0.5, 1.5, 2.5], rtol=1e-12)


def test_rotor_diagonalisation_converges():
    a = rotor_m0_energies(B=1.0, field=2.0, lmax=15)
    b = rotor_m0_energies(B=1.0, field=2.0, lmax=60)
    np.testing.assert_allclose(a[:3], b[:3], rtol=1e-12)
    # Free rotor: E = B l (l + 1).
    np.testing.assert_allclose(
        rotor_m0_energies(B=1.5, field=0.0, lmax=5),
        1.5 * np.arange(6) * np.arange(1, 7),
        atol=1e-12,
    )
    # Weak field: E_0 = -u^2 / (6 B) + O(u^4).
    u = 1e-2
    assert rotor_m0_energies(B=1.0, field=u, lmax=10)[0] == pytest.approx(-(u**2) / 6, rel=1e-4)


def test_coupled_rotors_diagonalisation():
    single = rotor_m0_energies(B=1.0, field=1.0, lmax=30)[0]
    uncoupled = coupled_rotors_m0_energies(B=1.0, alpha=0.0, field=1.0, lmax=20)[0]
    assert uncoupled == pytest.approx(2 * single, rel=1e-12)
    a = coupled_rotors_m0_energies(B=1.0, alpha=1.0, field=1.0, lmax=12)
    b = coupled_rotors_m0_energies(B=1.0, alpha=1.0, field=1.0, lmax=24)
    np.testing.assert_allclose(a[:3], b[:3], rtol=1e-11)
    # Weak coupling: first order is alpha <z>_0^2 > 0 for aligned rotors.
    weak = coupled_rotors_m0_energies(B=1.0, alpha=1e-4, field=1.0, lmax=20)[0]
    assert weak > uncoupled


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


def test_rotor_pair_transfer_matrix_matches_diagonalisation():
    e0 = coupled_rotors_m0_energies(B=1.0, alpha=1.0, field=1.0, lmax=20)[0]
    ext = coupled_rotors_tm(8.0, 65, EXTRAPOLATED).energy()[2]
    assert ext == pytest.approx(e0, abs=5e-6)
    # Primitive: tau^2 error, visible at tau = 1/8 and down by ~4 at 1/16.
    err = [coupled_rotors_tm(8.0, m, PRIMITIVE).energy()[2] - e0 for m in (65, 129)]
    assert abs(err[0]) > 50 * abs(ext - e0)
    assert err[0] / err[1] == pytest.approx(4.0, rel=0.1)


def test_rotor_pair_transfer_matrix_factorises_without_coupling():
    """alpha = 0: the pair is two independent single-rotor problems. Only with the
    primitive action: the extrapolated block weight sum_k c_k exp(-tau a_k (V1 + V2)) is
    not a product of single-rotor weights."""
    pair = coupled_rotors_tm(4.0, 33, PRIMITIVE, alpha=0.0)
    single = dipole_tm(4.0, 33, PRIMITIVE, B=1.0, u=1.0, a=0.5)
    np.testing.assert_allclose(pair.energy(), 2 * np.array(single.energy()), rtol=1e-10)
    np.testing.assert_allclose(
        pair.expectation(pair.z1, pair.center), single.expectation(single.nodes, single.center)
    )


def test_rotor_vector_matrices_are_a_unit_vector_operator():
    lmax = 8
    z, p = rotor_vector_matrices(lmax)
    inner, deeper = lmax**2, (lmax - 1) ** 2  # states with l <= lmax - 1, lmax - 2
    n_sq = z @ z + 0.5 * (p @ p.T + p.T @ p)
    np.testing.assert_allclose(n_sq[:inner, :inner], np.eye(inner), atol=1e-14)
    for a, b in ((z, p), (p, p.T)):  # the components commute
        np.testing.assert_allclose((a @ b - b @ a)[:deeper, :deeper], 0.0, atol=1e-14)


def test_dipolar_rotor_pair_diagonalisation():
    # Converged in lmax, ground state in total M = 0.
    a = dipolar_rotor_pair_energies(B=1.0, D=2.0, lmax=8, n_levels=3)
    b = dipolar_rotor_pair_energies(B=1.0, D=2.0, lmax=12, n_levels=3)
    np.testing.assert_allclose(a, b, rtol=1e-10)
    assert dipolar_rotor_pair_energies(B=1.0, D=2.0, lmax=12, total_m=1)[0] > b[0]
    # Weak coupling: E_0 = -<V^2> / (4 B) with <V^2> = 2 D^2 / 3 over isotropic rotors.
    d = 1e-2
    assert dipolar_rotor_pair_energies(B=1.0, D=d, lmax=6)[0] == pytest.approx(
        -(d**2) / 6, rel=1e-3
    )
    # Only the -2 D z1 z2 part: the m1 = m2 = 0 sector of coupled_rotors_m0_energies.
    lmax = 8
    z, _ = rotor_vector_matrices(lmax)
    m0 = [l * l + l for l in range(lmax + 1)]
    l_sq = np.array([l * (l + 1.0) for l in range(lmax + 1)])
    h = np.diag(np.add.outer(l_sq, l_sq).ravel()) - 4.0 * np.kron(
        z[np.ix_(m0, m0)], z[np.ix_(m0, m0)]
    )
    assert np.linalg.eigvalsh(h)[0] == pytest.approx(
        coupled_rotors_m0_energies(B=1.0, alpha=-4.0, field=0.0, lmax=lmax)[0], rel=1e-12
    )


# ------------------------------------------------------------------- AR(1)


def test_ar1_mean_variance_matches_double_sum():
    for rho in (0.0, 0.5, 0.9, -0.3):
        for n in (1, 2, 7, 50):
            lag = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :])
            assert ar1_mean_variance(n, rho) == pytest.approx(np.sum(rho**lag) / n**2, rel=1e-12)
    # Long series: n Var(mean) -> 2 tau_int.
    assert 1e6 * ar1_mean_variance(10**6, 0.9) == pytest.approx(2 * ar1_tau_int(0.9), rel=1e-4)


def test_ar1_binning_expectation_matches_brute_force():
    """Against the exact covariance of the bin means, by direct quadratic forms."""
    n, rho, b = 37, 0.7, 4
    m = n // b
    idx = np.arange(m * b)
    cov = rho ** np.abs(idx[:, None] - idx[None, :])
    avg = np.kron(np.eye(m), np.full((1, b), 1.0 / b))  # bin means = avg @ x
    centre = np.eye(m) - 1.0 / m  # deviations from the mean of bins
    q = avg.T @ centre @ avg
    expected = np.trace(q @ cov) / (m - 1) / m
    assert ar1_binning_expectation(n, rho, b) == pytest.approx(expected, rel=1e-12)


def test_ar1_series_is_stationary_with_unit_variance(rng):
    rho = 0.8
    x = ar1_series(rng, 64, rho, size=(20_000,))
    # Independent columns: z-tests across them at three times and on the lag-1 covariance.
    z = z_critical(1e-4 / 4)
    for t in (0, 1, 63):
        var = x[t].var()
        assert abs(var - 1.0) < z * np.sqrt(2.0 / x.shape[1])
    lag1 = x[10] * x[11]
    assert abs(lag1.mean() - rho) < z * lag1.std() / np.sqrt(lag1.size)


# ------------------------------------------------------ product grids (step 11.1)


def oscillator_rotor_tm(
    beta, n_slices, action, *, k=1.0, g=0.5, u=1.0, alpha=0.4, a=0.5, B=1.0, **grid
):
    """One particle with a 1D translation and a rotor: V = k x^2 / 2 - g x z - u z, trial
    exp(-alpha x^2 + a z) (GaussianTrial times FieldAlignedRotorTrial)."""

    def potential(x, z):
        return 0.5 * k * x * x - g * x * z - u * z

    def local(x, z):
        kin_x = LAM * (2 * alpha - 4 * alpha**2 * x * x)
        kin_z = B * (2 * a * z - a * a * (1 - z * z))
        return kin_x + kin_z + potential(x, z)

    return TransferMatrix.translation_rotor_m0(
        lam=LAM,
        B=B,
        potential=potential,
        log_psi=lambda x, z: -alpha * x * x + a * z,
        local_energy=local,
        beta=beta,
        n_slices=n_slices,
        action=action,
        **grid,
    )


def rotor_chain_tm(beta, n_slices, action, alpha, *, B=1.0, u=1.0, a=0.5, n_nodes=None):
    """``len(alpha)`` rotors, V = sum_{i<j} alpha_ij z_i z_j - u sum_i z_i, trial
    exp(a sum_i z_i)."""
    alpha = np.triu(np.asarray(alpha, dtype=float), 1)

    def potential(z):
        return np.einsum("ij,in,jn->n", alpha, z, z) - u * z.sum(0)

    def local(z):
        return (B * (2 * a * z - a * a * (1 - z * z))).sum(0) + potential(z)

    return TransferMatrix.rotors_m0(
        len(alpha),
        B=B,
        potential=potential,
        log_psi=lambda z: a * z.sum(0),
        local_energy=local,
        beta=beta,
        n_slices=n_slices,
        action=action,
        n_nodes=n_nodes,
    )


def regrouped(tm, kernel):
    """The same problem as ``tm`` with the link kernel given differently."""
    return TransferMatrix(
        tm.weights,
        kernel,
        tm.potential,
        np.log(tm.psi),
        tm.local_energy,
        beta=tm.beta,
        n_slices=tm.n_slices,
        action=tm.action,
    )


def assert_same_chain(a, b, f, g, rtol=1e-10):
    np.testing.assert_allclose(a.energy(), b.energy(), rtol=rtol)
    for s in (0, 1, a.center, a.n_slices - 1):
        np.testing.assert_allclose(a.marginal(s), b.marginal(s), rtol=rtol, atol=1e-16)
    assert a.correlation(f, g, 0, a.center) == pytest.approx(
        b.correlation(f, g, 0, b.center), rel=rtol
    )


@pytest.mark.parametrize("action", [PRIMITIVE, EXTRAPOLATED], ids=lambda a: a.name)
def test_factored_kernel_matches_dense_kron(action):
    """Factors of different sizes (x grid, rotor nodes) applied one at a time give the
    same chain as the dense Kronecker product."""
    tm = oscillator_rotor_tm(2.0, 9, action, x_max=6.5, n_grid=53)
    kx, kz = tm.kernel
    assert kx.shape[0] != kz.shape[0]
    assert_same_chain(tm, regrouped(tm, np.kron(kx, kz)), tm.x, tm.z)


def test_three_factor_kernel_matches_regrouped_factors():
    """Three rotor factors against the same kernel grouped as (k, k ⊗ k)."""
    tm = rotor_chain_tm(2.0, 9, EXTRAPOLATED, [[0, 1.0, -0.5], [0, 0, 0.7], [0, 0, 0]])
    k = tm.kernel[0]
    assert len(tm.kernel) == 3
    assert_same_chain(tm, regrouped(tm, (k, np.kron(k, k))), tm.z[0], tm.z[2])


def test_product_grid_factorises_without_coupling():
    """g = 0: translation and rotor are independent, so (primitive action only) the
    energies add and the marginals are the single-DOF ones on the same grids."""
    tm = oscillator_rotor_tm(4.0, 33, PRIMITIVE, g=0.0, x_max=6.0)
    n_x, n_z = tm.shape
    trans = TransferMatrix.translation_1d(
        lam=LAM,
        potential=lambda x: 0.5 * x * x,
        log_psi=lambda x: -0.4 * x * x,
        local_energy=lambda x: LAM * (2 * 0.4 - 4 * 0.4**2 * x * x) + 0.5 * x * x,
        beta=4.0,
        n_slices=33,
        action=PRIMITIVE,
        x_max=6.0,
        n_grid=n_x,
    )
    rotor = dipole_tm(4.0, 33, PRIMITIVE, u=1.0, a=0.5, n_nodes=n_z)
    np.testing.assert_allclose(
        tm.energy(), np.add(trans.energy(), rotor.energy()), rtol=1e-10, atol=1e-12
    )
    c = tm.center
    assert tm.expectation(tm.x**2, c) == pytest.approx(trans.expectation(trans.nodes**2, c))
    assert tm.expectation(tm.z, c) == pytest.approx(rotor.expectation(rotor.nodes, c))
    assert tm.correlation(tm.x**2, tm.z, 0, c) == pytest.approx(
        trans.expectation(trans.nodes**2, 0) * rotor.expectation(rotor.nodes, c)
    )


def test_rotor_product_factorises_without_coupling():
    tm = rotor_chain_tm(2.0, 17, PRIMITIVE, np.zeros((3, 3)))
    single = dipole_tm(2.0, 17, PRIMITIVE, u=1.0, a=0.5, n_nodes=tm.shape[0])
    np.testing.assert_allclose(tm.energy(), 3 * np.array(single.energy()), rtol=1e-10)
    for i in range(3):
        assert tm.expectation(tm.z[i], tm.center) == pytest.approx(
            single.expectation(single.nodes, single.center), rel=1e-10
        )


@pytest.mark.parametrize(
    ("action", "n_slices", "expected"),
    [
        # Values from the dense np.kron kernel, before step 11.1.
        (
            EXTRAPOLATED,
            17,
            (
                -0.45904644067620015,
                0.19551047411352623,
                -0.2635359665626739,
                0.23886349245846014,
                0.05317598837524677,
            ),
        ),
        (
            PRIMITIVE,
            9,
            (
                -0.467665701409162,
                0.2035539169264663,
                -0.26411178448269573,
                0.2421090709212463,
                0.05424134334449034,
            ),
        ),
    ],
    ids=["extrapolated", "primitive"],
)
def test_rotor_pair_results_unchanged(action, n_slices, expected):
    tm = coupled_rotors_tm(2.0, n_slices, action)
    got = [
        *tm.energy(),
        tm.expectation(tm.z1, tm.center),
        tm.correlation(tm.z1, tm.z2, 0, tm.center),
    ]
    np.testing.assert_allclose(got, expected, rtol=1e-11)


def test_product_grid_is_converged():
    base = oscillator_rotor_tm(4.0, 33, EXTRAPOLATED)
    n_x, n_z = base.shape
    finer = oscillator_rotor_tm(4.0, 33, EXTRAPOLATED, x_max=9.0, n_grid=2 * n_x, n_nodes=2 * n_z)
    np.testing.assert_allclose(base.energy(), finer.energy(), rtol=1e-9)
    xz = [tm.expectation(tm.x * tm.z, tm.center) for tm in (base, finer)]
    assert xz[0] == pytest.approx(xz[1], rel=1e-9)
    assert abs(xz[0]) > 0.05  # the coupling is visible


def test_product_grid_rejects_unconverged_grids():
    with pytest.raises(ValueError, match="too coarse"):
        oscillator_rotor_tm(4.0, 33, PRIMITIVE, n_grid=20)
    with pytest.raises(ValueError, match="too narrow"):
        oscillator_rotor_tm(4.0, 33, PRIMITIVE, x_max=2.0)
    with pytest.raises(ValueError, match="n_nodes"):
        oscillator_rotor_tm(4.0, 33, PRIMITIVE, n_nodes=10)
    with pytest.raises(ValueError, match="n_nodes"):
        rotor_chain_tm(4.0, 33, PRIMITIVE, np.zeros((3, 3)), n_nodes=10)


def test_four_rotor_reference_is_fast():
    """The step 11.3 reference size: 4 coupled rotors at B tau = 1/8 (34^4 ≈ 1.3e6 states),
    energy and the centre marginal within a few seconds."""
    alpha = [[0, 0.6, -0.4, 0.3], [0, 0, 0.5, -0.2], [0, 0, 0, 0.4], [0, 0, 0, 0]]
    start = time.perf_counter()
    tm = rotor_chain_tm(1.0, 9, EXTRAPOLATED, alpha)
    tm.energy()
    p = tm.marginal(tm.center)
    elapsed = time.perf_counter() - start
    assert tm.shape == (34,) * 4
    assert p.sum() == pytest.approx(1.0)
    assert elapsed < 20.0, elapsed  # a few seconds on the dev machine; generous for CI
