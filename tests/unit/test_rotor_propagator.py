"""Tests for pigs.dof.rotor_propagator (IMPLEMENTATION_PLAN step 2.1)."""

import math
import time

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss
from scipy.special import eval_legendre

from pigs.dof.rotor_propagator import (
    DEFAULT_EXPONENT_CUTOFF,
    RotorPropagatorTable,
    interpolate,
    log_density,
    log_density_integral,
    log_density_series,
    required_lmax,
)

#: B tau values the plan requires the density to be normalised for.
NORMALISATION_B_TAUS = [1e-4, 1e-2, 1.0, 10.0]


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
    return np.exp(log_density(cos_gamma, B_tau))


# ------------------------------------------------------------------------- lmax


@pytest.mark.parametrize("B_tau", np.logspace(-6, 1.5, 16))
def test_required_lmax_is_smallest_sufficient(B_tau):
    """required_lmax is the smallest l with B tau l(l+1) >= cutoff."""
    l = required_lmax(B_tau)
    assert B_tau * l * (l + 1) >= DEFAULT_EXPONENT_CUTOFF
    assert B_tau * (l - 1) * l < DEFAULT_EXPONENT_CUTOFF


def test_required_lmax_scales_as_inverse_sqrt():
    """required_lmax ~ sqrt(cutoff / (B tau)), not cutoff / (B tau) (legacy N1)."""
    for B_tau in [1e-6, 1e-4, 1e-2]:
        l = required_lmax(B_tau)
        assert l == pytest.approx(math.sqrt(DEFAULT_EXPONENT_CUTOFF / B_tau), rel=0.01)
        assert l < 0.01 * math.ceil(500 / B_tau)  # the legacy count (N1)


@pytest.mark.parametrize("B_tau", [1e-5, 1e-3, 0.1, 1.0, 20.0])
def test_dropped_terms_are_negligible(B_tau):
    """The terms beyond lmax sum to below exp(-cutoff) of the whole series at its peak."""
    lmax = required_lmax(B_tau)
    l = np.arange(0, 4 * lmax + 10)
    terms = (2 * l + 1) * np.exp(-B_tau * l * (l + 1))
    assert terms[lmax + 1 :].sum() / terms.sum() < math.exp(-DEFAULT_EXPONENT_CUTOFF)


@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan, np.inf])
def test_required_lmax_rejects_invalid(bad):
    with pytest.raises(ValueError, match="B_tau"):
        required_lmax(bad)
    with pytest.raises(ValueError, match="cutoff"):
        required_lmax(0.1, cutoff=bad)


# --------------------------------------------------------------- density values


@pytest.mark.parametrize("B_tau", NORMALISATION_B_TAUS)
def test_density_normalized_on_sphere(B_tau):
    """The integral of rho over the sphere is 1 for a range of B tau."""
    g, w = sphere_quadrature(B_tau)
    assert np.sum(w * density(np.cos(g), B_tau)) == pytest.approx(1.0, abs=1e-8)


@pytest.mark.parametrize("B_tau", NORMALISATION_B_TAUS)
@pytest.mark.parametrize("l", [1, 2, 3])
def test_legendre_moments(B_tau, l):
    """int P_l(cos gamma) rho dOmega = exp(-B tau l(l+1)): the free-rotor eigenvalues."""
    g, w = sphere_quadrature(B_tau)
    moment = np.sum(w * eval_legendre(l, np.cos(g)) * density(np.cos(g), B_tau))
    assert moment == pytest.approx(math.exp(-B_tau * l * (l + 1)), abs=1e-8)


@pytest.mark.parametrize("B_tau", [0.005, 0.05])
def test_composition(B_tau):
    """rho(2 tau) equals rho(tau) convolved with rho(tau) on the sphere.

    At B tau = 0.005 the tails come from the integral form and the peak from the series,
    so the check also covers the hand-over between them.
    """
    x, wx = leggauss(240)
    theta = 0.5 * np.pi * (x + 1)
    w_theta = 0.5 * np.pi * wx * np.sin(theta)
    n_phi = 240
    phi = 2 * np.pi * np.arange(n_phi) / n_phi
    st, ct = np.sin(theta)[:, None], np.cos(theta)[:, None]
    w = np.stack([st * np.cos(phi), st * np.sin(phi), np.broadcast_to(ct, (theta.size, n_phi))], -1)
    weights = w_theta[:, None] * (2 * np.pi / n_phi)
    rho_z = density(w[..., 2], B_tau)  # rho(z . w)
    for gamma in [0.0, 0.3, 0.7, 1.2]:
        v = np.array([math.sin(gamma), 0.0, math.cos(gamma)])
        convolved = np.sum(weights * rho_z * density(w @ v, B_tau))
        expected = density(np.array([math.cos(gamma)]), 2 * B_tau)[0]
        assert convolved == pytest.approx(expected, rel=1e-8), gamma


@pytest.mark.parametrize("B_tau", [1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 20.0])
def test_positive_everywhere(B_tau):
    """The table is finite everywhere and rho decreases monotonically with the angle.

    The legacy table took ``log(abs(.))`` of a series that is pure rounding noise in the
    tails at small B tau (N1); noise would show up here as a non-monotone table.
    """
    table = RotorPropagatorTable(1.0, [B_tau]).table[0]
    assert np.all(np.isfinite(table))
    assert np.all(np.diff(table) >= -1e-14 * np.abs(table[1:]))


def test_series_is_unreliable_in_small_tau_tails():
    """The series alone reports NaN where it cancels, so the fallback is really needed."""
    c = np.linspace(-1, 1, 201)
    series = log_density_series(c, 1e-3, required_lmax(1e-3))
    assert np.isnan(series[0])  # the antipode: rho ~ exp(-pi^2 / 4 B tau) ~ 1e-1000
    assert np.isfinite(series[-1])
    assert np.all(np.isfinite(log_density(c, 1e-3)))


@pytest.mark.parametrize("B_tau", [1e-4, 1e-3, 1e-2, 0.1, 1.0])
def test_series_and_integral_agree_where_both_valid(B_tau):
    """Wherever the series is reliable it agrees with the exact integral form."""
    # An even grid plus points across the peak, whose width in cos(gamma) is ~ 2 B tau.
    c = np.concatenate([np.linspace(-1, 1, 801), 1 - 2 * B_tau * np.linspace(0, 25, 101)])
    series = log_density_series(c, B_tau, required_lmax(B_tau))
    integral = log_density_integral(c, B_tau)
    valid = np.isfinite(series)
    assert valid.sum() >= 3
    np.testing.assert_allclose(integral[valid], series[valid], rtol=0, atol=1e-10)
    assert np.all(np.isfinite(integral))


def test_log_density_clamps_cos_gamma():
    """|cos gamma| > 1 (from rounding) is clamped to the end points."""
    for f in (lambda c: log_density(c, 0.1), lambda c: log_density_integral(c, 0.1)):
        out = f(np.array([-1.0 - 1e-12, -1.0, 1.0, 1.0 + 1e-12]))
        assert out[0] == out[1] and out[2] == out[3]
    lmax = required_lmax(0.1)
    out = log_density_series(np.array([1.0, 1.0 + 1e-12]), 0.1, lmax)
    assert out[0] == out[1]


def test_large_B_tau_is_uniform():
    """For B tau = 20 every l > 0 term is below exp(-40): rho = 1/4pi to rounding."""
    table = RotorPropagatorTable(1.0, [20.0]).table[0]
    np.testing.assert_allclose(table, -math.log(4 * math.pi), rtol=0, atol=1e-14)


def test_small_B_tau_build_is_fast():
    """B tau = 1e-5 needs lmax ~ 2000 (the legacy used 5e7): four levels build in < 1 s."""
    RotorPropagatorTable(1.0, [0.01], n_bins=16)  # compile outside the timing
    start = time.perf_counter()
    table = RotorPropagatorTable(1.0, 1e-5 * 2.0 ** np.arange(4)).table
    assert time.perf_counter() - start < 1.0
    assert np.all(np.isfinite(table))


def legacy_init_rot_gfn(cos_gamma, B_tau):
    """``greens_function.f90:218-253`` for one level, with its lmax = ceil(500 / (B tau))."""
    lmax = math.ceil(500.0 / B_tau)
    x = np.asarray(cos_gamma, dtype=float)
    plm1, pl = np.ones_like(x), x.copy()
    total = plm1.copy()
    for l in range(1, lmax):
        total += (2 * l + 1) * pl * math.exp(-B_tau * l * (l + 1))
        plm1, pl = pl, ((2 * l + 1) * x * pl - l * plm1) / (l + 1)
    total += (2 * lmax + 1) * pl * math.exp(-B_tau * lmax * (lmax + 1))
    return np.log(np.abs(total / (4 * math.pi)))


def test_matches_legacy_formula_near_peak():
    """For B tau = 0.03 the table matches the legacy series (16667 terms) to 1e-10 near the
    peak, on the legacy grid (2000 evenly spaced points including both ends)."""
    B_tau = 0.03
    table = RotorPropagatorTable(1.0, [B_tau], n_bins=2000)
    near_peak = table.cos_gamma >= 0.5
    legacy = legacy_init_rot_gfn(table.cos_gamma[near_peak], B_tau)
    np.testing.assert_allclose(table.table[0, near_peak], legacy, rtol=0, atol=1e-10)


# ----------------------------------------------------------------- table, lookup


def test_table_shape_grid_and_read_only():
    taus = np.array([0.01, 0.02, 0.04])
    t = RotorPropagatorTable(2.0, taus, n_bins=101)
    assert t.table.shape == (3, 101)
    np.testing.assert_array_equal(t.cos_gamma, np.linspace(-1, 1, 101))
    np.testing.assert_array_equal(t.taus, taus)
    for k, tau in enumerate(taus):
        np.testing.assert_allclose(t.table[k], log_density(t.cos_gamma, 2.0 * tau), atol=1e-15)
    for arr in (t.table, t.cos_gamma, t.taus):
        assert not arr.flags.writeable


def test_lookup_interpolation_and_clamping(rng):
    """lookup interpolates linearly and clamps |cos gamma| > 1."""
    B_tau = 0.01
    t = RotorPropagatorTable(1.0, [B_tau, 2 * B_tau], n_bins=500)
    lookup = t.build_lookup()
    c, y = t.cos_gamma, t.table
    h = c[1] - c[0]
    for k in (0, 1):
        # The table values at the nodes, linear between them.
        at_nodes = np.array([lookup(c[i], k) for i in range(500)])
        np.testing.assert_allclose(at_nodes, y[k], rtol=0, atol=1e-12)
        mids = 0.5 * (c[:-1] + c[1:])
        got = np.array([lookup(m, k) for m in mids])
        np.testing.assert_allclose(got, 0.5 * (y[k, :-1] + y[k, 1:]), rtol=0, atol=1e-12)
        # Clamping.
        assert lookup(1.0 + 1e-12, k) == lookup(1.0, k) == y[k, -1]
        assert lookup(-1.0 - 1e-12, k) == lookup(-1.0, k) == y[k, 0]
        assert lookup(7.0, k) == y[k, -1]
    assert math.isnan(lookup(math.nan, 0))

    # Agreement with the direct density to the linear-interpolation error bound
    # h^2/8 max|f''|, with f'' from the table's second differences (away from the antipode,
    # where ln rho has a square-root singularity in cos gamma).
    points = rng.uniform(-0.9, 1.0, 400)
    direct = log_density(points, B_tau)
    got = np.array([lookup(p, 0) for p in points])
    second = np.abs(np.diff(y[0], 2)) / h**2
    bins = np.clip(((points + 1) / h).astype(int), 1, 497)
    bound = h**2 / 8 * np.maximum(second[bins - 1], second[np.minimum(bins, 497)]) * 1.5
    assert np.all(np.abs(got - direct) <= bound + 1e-12)


def test_interpolate_kernel_matches_lookup():
    """The shared ``interpolate`` kernel is what the lookup uses."""
    t = RotorPropagatorTable(1.0, [0.1], n_bins=50)
    lookup = t.build_lookup()
    for cg in np.linspace(-1.2, 1.2, 31):
        assert interpolate(t.table[0], cg) == lookup(cg, 0)


def test_two_bins():
    """n_bins = 2: the table holds the two end points and interpolates between them."""
    t = RotorPropagatorTable(1.0, [0.5], n_bins=2)
    np.testing.assert_allclose(t.table[0], log_density(np.array([-1.0, 1.0]), 0.5))
    lookup = t.build_lookup()
    assert lookup(0.0, 0) == pytest.approx(t.table[0].mean(), abs=1e-15)


@pytest.mark.parametrize(
    ("args", "match"),
    [
        ((0.0, [0.1]), "B"),
        ((-1.0, [0.1]), "B"),
        ((math.nan, [0.1]), "B"),
        ((1.0, []), "taus"),
        ((1.0, [0.1, 0.0]), "taus"),
        ((1.0, [[0.1]]), "taus"),
        ((1.0, [math.inf]), "taus"),
    ],
)
def test_table_rejects_invalid(args, match):
    """B must be > 0 (B = 0 has no table: LinearRotor handles it as a delta link)."""
    with pytest.raises(ValueError, match=match):
        RotorPropagatorTable(*args)


def test_table_rejects_too_few_bins():
    with pytest.raises(ValueError, match="n_bins"):
        RotorPropagatorTable(1.0, [0.1], n_bins=1)
