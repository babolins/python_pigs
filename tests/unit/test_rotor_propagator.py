"""The C++ free-rotor propagator table (``pigs._core``) against closed forms.

    rho(cos g; B tau) = sum_l (2l + 1) / (4 pi) P_l(cos g) exp(-B tau l (l + 1))

is a density on the sphere. The tests check its normalisation, the Legendre moments (the
free-rotor eigenvalues), the composition rule, a plain 16667-term series, and that the
series and the integral form that covers its cancelling tails agree where both are valid.
"""

import importlib
import math
from typing import Any

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss
from scipy.special import eval_legendre

pigs_core: Any = importlib.import_module("pigs._core")
core: Any = pigs_core.testing
CUTOFF = 40.0


def sphere_quadrature(B_tau, n=400):
    """Nodes ``gamma`` and weights for ``int f dOmega = 2 pi int f(gamma) sin(gamma) dgamma``,
    with the interval split at a few peak widths so the peak is resolved."""
    x, w = leggauss(n)
    split = 12 * math.sqrt(B_tau)
    pieces = [(0.0, split), (split, math.pi)] if split < math.pi else [(0.0, math.pi)]
    nodes, weights = [], []
    for lo, hi in pieces:
        g = 0.5 * (hi - lo) * x + 0.5 * (hi + lo)
        nodes.append(g)
        weights.append(0.5 * (hi - lo) * w * 2 * np.pi * np.sin(g))
    return np.concatenate(nodes), np.concatenate(weights)


def density(cos_gamma, B_tau):
    return np.exp(core.log_density(np.asarray(cos_gamma, dtype=float), B_tau))


@pytest.mark.parametrize("B_tau", [1e-6, 1e-4, 1e-2, 0.3, 1.0, 20.0])
def test_required_lmax_is_smallest_sufficient(B_tau):
    """required_lmax is the smallest l with B tau l(l+1) >= cutoff (~ sqrt(cutoff / B tau)),
    and the dropped terms are below exp(-cutoff) of the series."""
    l = core.required_lmax(B_tau)
    assert B_tau * l * (l + 1) >= CUTOFF > B_tau * (l - 1) * l
    k = np.arange(0, 4 * l + 10)
    terms = (2 * k + 1) * np.exp(-B_tau * k * (k + 1))
    assert terms[l + 1 :].sum() / terms.sum() < math.exp(-CUTOFF)


def test_invalid_arguments_raise():
    for bad in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="B_tau"):
            core.required_lmax(bad)
        with pytest.raises(ValueError, match="cutoff"):
            core.required_lmax(0.1, bad)
    for bad in ([], [0.1, 0.0], [0.1, -1.0], [math.nan], [math.inf]):
        with pytest.raises(ValueError, match="B_tau"):
            pigs_core.rotor_propagator_table(np.array(bad, dtype=np.float64), 10)
    with pytest.raises(ValueError, match="n_bins"):
        pigs_core.rotor_propagator_table(np.array([0.1]), 1)


@pytest.mark.parametrize("B_tau", [1e-4, 1e-2, 1.0, 10.0])
def test_normalised_and_legendre_moments(B_tau):
    """int rho dOmega = 1 and int P_l rho dOmega = exp(-B tau l(l+1)) for l = 1, 2, 3."""
    g, w = sphere_quadrature(B_tau)
    rho = density(np.cos(g), B_tau)
    assert np.sum(w * rho) == pytest.approx(1.0, abs=1e-8)
    for l in (1, 2, 3):
        moment = np.sum(w * eval_legendre(l, np.cos(g)) * rho)
        assert moment == pytest.approx(math.exp(-B_tau * l * (l + 1)), abs=1e-8)


@pytest.mark.parametrize("B_tau", [0.005, 0.05])
def test_composition(B_tau):
    """rho(2 tau) is rho(tau) convolved with rho(tau) on the sphere. At B tau = 0.005 the
    tails come from the integral form and the peak from the series, so the check also
    covers the hand-over between them."""
    x, wx = leggauss(240)
    theta = 0.5 * np.pi * (x + 1)
    w_theta = 0.5 * np.pi * wx * np.sin(theta)
    n_phi = 240
    phi = 2 * np.pi * np.arange(n_phi) / n_phi
    st, ct = np.sin(theta)[:, None], np.cos(theta)[:, None]
    w = np.stack([st * np.cos(phi), st * np.sin(phi), np.broadcast_to(ct, (theta.size, n_phi))], -1)
    weights = w_theta[:, None] * (2 * np.pi / n_phi)
    rho_z = density(w[..., 2], B_tau)
    for gamma in [0.0, 0.3, 0.7, 1.2]:
        v = np.array([math.sin(gamma), 0.0, math.cos(gamma)])
        convolved = np.sum(weights * rho_z * density(w @ v, B_tau))
        expected = density(np.array([math.cos(gamma)]), 2 * B_tau)[0]
        assert convolved == pytest.approx(expected, rel=1e-8), gamma


@pytest.mark.parametrize("B_tau", [1e-5, 1e-3, 1e-2, 0.1, 1.0, 10.0, 20.0])
def test_table_is_finite_and_monotone(B_tau):
    """The table is finite everywhere (also where rho underflows) and decreases with the
    angle; rounding noise from a series summed too far would make it non-monotone."""
    table = pigs_core.rotor_propagator_table(np.array([B_tau]), 2000)[0]
    assert np.all(np.isfinite(table))
    assert np.all(np.diff(table) >= -1e-14 * np.abs(table[1:]))
    if B_tau == 20.0:  # every l > 0 term is below exp(-40): uniform
        np.testing.assert_allclose(table, -math.log(4 * math.pi), rtol=0, atol=1e-14)


@pytest.mark.parametrize("B_tau", [1e-4, 1e-3, 1e-2, 0.1, 1.0])
def test_series_and_integral_agree_where_both_valid(B_tau):
    """The series reports NaN where it cancels (the antipode at small B tau); elsewhere it
    agrees with the exact integral form, which is finite everywhere; both clamp |cos| > 1."""
    c = np.concatenate([np.linspace(-1, 1, 801), 1 - 2 * B_tau * np.linspace(0, 25, 101)])
    lmax = core.required_lmax(B_tau)
    series = core.log_density_series(c, B_tau, lmax)
    integral = core.log_density_integral(c, B_tau)
    valid = np.isfinite(series)
    assert valid.sum() >= 3
    np.testing.assert_allclose(integral[valid], series[valid], rtol=0, atol=1e-10)
    assert np.all(np.isfinite(integral))
    if B_tau == 1e-3:
        assert np.isnan(series[0]) and np.isfinite(series[800])
    ends = np.array([-1.0 - 1e-9, -1.0, 1.0, 1.0 + 1e-9])
    for f in (lambda a: core.log_density_integral(a, B_tau), lambda a: core.log_density(a, B_tau)):
        out = f(ends)
        assert out[0] == out[1] and out[2] == out[3]


def test_table_rows_and_interpolation(rng):
    """Row k of the table is log_density on linspace(-1, 1, n_bins); interpolate is exact at
    the nodes, linear between them, clamps |cos gamma| > 1, propagates NaN, and follows the
    density to the linear-interpolation error bound h^2/8 max|f''|."""
    n_bins, B_tau = 500, 0.01
    y = pigs_core.rotor_propagator_table(np.array([B_tau, 2 * B_tau]), n_bins)
    c = np.linspace(-1, 1, n_bins)
    h = c[1] - c[0]
    for k, bt in enumerate((B_tau, 2 * B_tau)):
        np.testing.assert_allclose(y[k], core.log_density(c, bt), rtol=1e-12, atol=1e-12)
        at_nodes = np.array([core.interpolate(y[k], ci) for ci in c])
        np.testing.assert_allclose(at_nodes, y[k], rtol=0, atol=1e-12)
        mids = np.array([core.interpolate(y[k], m) for m in 0.5 * (c[:-1] + c[1:])])
        np.testing.assert_allclose(mids, 0.5 * (y[k, :-1] + y[k, 1:]), rtol=0, atol=1e-12)
        assert core.interpolate(y[k], 1.0 + 1e-12) == core.interpolate(y[k], 7.0) == y[k, -1]
        assert core.interpolate(y[k], -1.0 - 1e-12) == core.interpolate(y[k], -7.0) == y[k, 0]
    assert math.isnan(core.interpolate(y[0], math.nan))
    # away from the antipode, where ln rho has a square-root singularity in cos gamma
    points = rng.uniform(-0.9, 1.0, 400)
    got = np.array([core.interpolate(y[0], p) for p in points])
    second = np.abs(np.diff(y[0], 2)) / h**2
    bins = np.clip(((points + 1) / h).astype(int), 1, 497)
    bound = h**2 / 8 * np.maximum(second[bins - 1], second[np.minimum(bins, 497)]) * 1.5
    assert np.all(np.abs(got - core.log_density(points, B_tau)) <= bound + 1e-12)
    two = pigs_core.rotor_propagator_table(np.array([0.5]), 2)[0]  # n_bins = 2: the end points
    assert core.interpolate(two, 0.0) == pytest.approx(two.mean(), abs=1e-15)
