"""Tests for pigs.dof.rotor_propagator, in Numba and in C++ (``pigs._core.testing``).

Binding API of the C++ port (``rotor_propagator.h/.cpp``, bound in ``cpp/bind_rotor.cpp``),
free functions in ``pigs._core.testing`` mirroring the Python names and semantics, with
``B_tau = B * tau`` already multiplied and arrays 1-D float64 (C++ owns the result, which
is returned as a new NumPy array):

- ``required_lmax(B_tau, cutoff=40.0) -> int``; ValueError mentioning ``B_tau`` / ``cutoff``
  for non-finite or non-positive arguments.
- ``log_density_series(cos_gamma, B_tau, lmax) -> ndarray`` (shape of ``cos_gamma``; NaN where
  the sum is below the rounding floor; ``cos_gamma`` clamped to [-1, 1]).
- ``log_density_integral(cos_gamma, B_tau) -> ndarray`` (same conventions).
- ``log_density(cos_gamma, B_tau, cutoff=40.0) -> ndarray``: the series, with the integral where
  the series is NaN.
- ``rotor_propagator_table(B_tau_values, n_bins) -> ndarray (len(B_tau_values), n_bins)``:
  row ``k`` is ``log_density(np.linspace(-1, 1, n_bins), B_tau_values[k])``, i.e. what
  ``RotorPropagatorTable(B, taus, n_bins).table`` holds for ``B_tau_values = B * taus``.
  ValueError mentioning ``B_tau`` unless all values are finite and > 0 (and a non-empty
  1-D array), mentioning ``n_bins`` if ``n_bins < 2``.
- ``interpolate(row, cos_gamma) -> float`` with the semantics of the Numba ``interpolate``
  (linear, clamped to the end values, NaN gives NaN, ``row`` 1-D float64 with >= 2 entries).
"""

import importlib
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

#: Both implementations; the cpp cases fail until ``pigs._core.testing`` has the bindings.
backends = pytest.mark.parametrize("backend", ["numba", "cpp"])


def _core():
    return importlib.import_module("pigs._core").testing


def table_of(backend, B, taus, n_bins=2000):
    """ln rho table (len(taus), n_bins) of ``B`` at ``taus``, from the chosen backend."""
    if backend == "numba":
        return RotorPropagatorTable(B, taus, n_bins).table
    return _core().rotor_propagator_table(B * np.asarray(taus, dtype=np.float64), n_bins)


def interp_of(backend):
    """``interp(row, cos_gamma) -> float`` of the chosen backend."""
    return interpolate if backend == "numba" else _core().interpolate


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
    """required_lmax ~ sqrt(cutoff / (B tau)), not cutoff / (B tau)."""
    for B_tau in [1e-6, 1e-4, 1e-2]:
        l = required_lmax(B_tau)
        assert l == pytest.approx(math.sqrt(DEFAULT_EXPONENT_CUTOFF / B_tau), rel=0.01)
        assert l < 0.01 * math.ceil(500 / B_tau)  # the linear-in-1/(B tau) count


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


@backends
@pytest.mark.parametrize("B_tau", [1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 20.0])
def test_positive_everywhere(backend, B_tau):
    """The table is finite everywhere and rho decreases monotonically with the angle.

    A series summed with too many terms is pure rounding noise in the tails at small B tau;
    noise would show up here as a non-monotone table.
    """
    table = table_of(backend, 1.0, [B_tau])[0]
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


@backends
def test_large_B_tau_is_uniform(backend):
    """For B tau = 20 every l > 0 term is below exp(-40): rho = 1/4pi to rounding."""
    table = table_of(backend, 1.0, [20.0])[0]
    np.testing.assert_allclose(table, -math.log(4 * math.pi), rtol=0, atol=1e-14)


def test_small_B_tau_build_is_fast():
    """B tau = 1e-5 needs lmax ~ 2000 (a count linear in 1/(B tau) would be 5e7): four levels
    build in < 1 s."""
    RotorPropagatorTable(1.0, [0.01], n_bins=16)  # compile outside the timing
    start = time.perf_counter()
    table = RotorPropagatorTable(1.0, 1e-5 * 2.0 ** np.arange(4)).table
    assert time.perf_counter() - start < 1.0
    assert np.all(np.isfinite(table))


def naive_rotor_series(cos_gamma, B_tau):
    """The Legendre series for one level with lmax = ceil(500 / (B tau)) terms."""
    lmax = math.ceil(500.0 / B_tau)
    x = np.asarray(cos_gamma, dtype=float)
    plm1, pl = np.ones_like(x), x.copy()
    total = plm1.copy()
    for l in range(1, lmax):
        total += (2 * l + 1) * pl * math.exp(-B_tau * l * (l + 1))
        plm1, pl = pl, ((2 * l + 1) * x * pl - l * plm1) / (l + 1)
    total += (2 * lmax + 1) * pl * math.exp(-B_tau * lmax * (lmax + 1))
    return np.log(np.abs(total / (4 * math.pi)))


@backends
def test_matches_naive_series_near_peak(backend):
    """For B tau = 0.03 the table matches the plain Legendre series (16667 terms) to 1e-10 near
    the peak, on a grid of 2000 evenly spaced points including both ends."""
    B_tau = 0.03
    table = table_of(backend, 1.0, [B_tau], n_bins=2000)
    cos_gamma = np.linspace(-1, 1, 2000)
    near_peak = cos_gamma >= 0.5
    naive = naive_rotor_series(cos_gamma[near_peak], B_tau)
    np.testing.assert_allclose(table[0, near_peak], naive, rtol=0, atol=1e-10)


# ----------------------------------------------------------------- table, lookup


@backends
def test_table_shape_and_rows(backend):
    taus = np.array([0.01, 0.02, 0.04])
    table = table_of(backend, 2.0, taus, n_bins=101)
    assert table.shape == (3, 101)
    grid = np.linspace(-1, 1, 101)
    for k, tau in enumerate(taus):
        np.testing.assert_allclose(table[k], log_density(grid, 2.0 * tau), rtol=1e-12, atol=1e-12)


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


@backends
def test_lookup_interpolation_and_clamping(backend, rng):
    """interpolate is linear between the nodes and clamps |cos gamma| > 1."""
    B_tau = 0.01
    n_bins = 500
    y = table_of(backend, 1.0, [B_tau, 2 * B_tau], n_bins)
    interp = interp_of(backend)
    c = np.linspace(-1, 1, n_bins)
    h = c[1] - c[0]
    for k in (0, 1):
        # The table values at the nodes, linear between them.
        at_nodes = np.array([interp(y[k], c[i]) for i in range(n_bins)])
        np.testing.assert_allclose(at_nodes, y[k], rtol=0, atol=1e-12)
        mids = 0.5 * (c[:-1] + c[1:])
        got = np.array([interp(y[k], m) for m in mids])
        np.testing.assert_allclose(got, 0.5 * (y[k, :-1] + y[k, 1:]), rtol=0, atol=1e-12)
        # Clamping.
        assert interp(y[k], 1.0 + 1e-12) == interp(y[k], 1.0) == y[k, -1]
        assert interp(y[k], -1.0 - 1e-12) == interp(y[k], -1.0) == y[k, 0]
        assert interp(y[k], 7.0) == y[k, -1]
        assert interp(y[k], -7.0) == y[k, 0]
    assert math.isnan(interp(y[0], math.nan))

    # Agreement with the direct density to the linear-interpolation error bound
    # h^2/8 max|f''|, with f'' from the table's second differences (away from the antipode,
    # where ln rho has a square-root singularity in cos gamma).
    points = rng.uniform(-0.9, 1.0, 400)
    direct = log_density(points, B_tau)
    got = np.array([interp(y[0], p) for p in points])
    second = np.abs(np.diff(y[0], 2)) / h**2
    bins = np.clip(((points + 1) / h).astype(int), 1, 497)
    bound = h**2 / 8 * np.maximum(second[bins - 1], second[np.minimum(bins, 497)]) * 1.5
    assert np.all(np.abs(got - direct) <= bound + 1e-12)


@backends
def test_interpolate_matches_numba_lookup(backend, rng):
    """interpolate on a table row is what the Numba lookup returns, including the clamp and
    NaN behaviour, for every n_bins down to 2."""
    for n_bins in (2, 3, 50):
        t = RotorPropagatorTable(1.0, [0.1, 0.2], n_bins=n_bins)
        lookup = t.build_lookup()
        interp = interp_of(backend)
        points = np.concatenate([rng.uniform(-1.3, 1.3, 60), [-1.0, 1.0, 0.0, np.nan, np.inf]])
        for k in (0, 1):
            for cg in points:
                got, want = interp(t.table[k], cg), lookup(cg, k)
                assert (math.isnan(got) and math.isnan(want)) or got == pytest.approx(
                    want, rel=1e-14, abs=1e-14
                )


def test_interpolate_kernel_matches_lookup():
    """The shared ``interpolate`` kernel is what the lookup uses."""
    t = RotorPropagatorTable(1.0, [0.1], n_bins=50)
    lookup = t.build_lookup()
    for cg in np.linspace(-1.2, 1.2, 31):
        assert interpolate(t.table[0], cg) == lookup(cg, 0)


@backends
def test_two_bins(backend):
    """n_bins = 2: the table holds the two end points and interpolates between them."""
    table = table_of(backend, 1.0, [0.5], n_bins=2)
    np.testing.assert_allclose(table[0], log_density(np.array([-1.0, 1.0]), 0.5), rtol=1e-12)
    assert interp_of(backend)(table[0], 0.0) == pytest.approx(table[0].mean(), abs=1e-15)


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


# ------------------------------------------------------- C++ against Numba


def _grid(B_tau):
    """Even grid, points across the peak (width ~ 2 B tau in cos gamma) and both ends."""
    return np.concatenate(
        [np.linspace(-1, 1, 801), 1 - 2 * B_tau * np.linspace(0, 25, 101), [-1.0, 1.0]]
    ).clip(-1, 1)


def test_cpp_required_lmax_matches():
    core = _core()
    for B_tau in np.logspace(-6, 1.5, 40):
        assert core.required_lmax(B_tau) == required_lmax(B_tau)
    for cutoff in (1.0, 10.0, 40.0, 100.0):
        assert core.required_lmax(0.03, cutoff) == required_lmax(0.03, cutoff)
    for bad in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="B_tau"):
            core.required_lmax(bad)
        with pytest.raises(ValueError, match="cutoff"):
            core.required_lmax(0.1, bad)


@pytest.mark.parametrize("B_tau", [1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0])
def test_cpp_series_and_integral_match_numba(B_tau):
    """The series agrees with Numba in log domain to 1e-12 relative where the series is
    accurate (it agrees with the exact integral to 1e-12 absolute) and to 1e-8 elsewhere;
    the NaN pattern is identical; the integral agrees to 1e-12 relative everywhere."""
    core = _core()
    c = _grid(B_tau)
    lmax = required_lmax(B_tau)
    ref = log_density_series(c, B_tau, lmax)
    got = core.log_density_series(c, B_tau, lmax)
    assert got.shape == c.shape
    np.testing.assert_array_equal(np.isnan(got), np.isnan(ref))
    ok = np.isfinite(ref)
    assert ok.sum() >= 3
    exact = log_density_integral(c, B_tau)
    accurate = ok & (np.abs(ref - exact) < 1e-12)
    np.testing.assert_allclose(got[accurate], ref[accurate], rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(got[ok], ref[ok], rtol=1e-8, atol=1e-10)
    got_int = core.log_density_integral(c, B_tau)
    np.testing.assert_allclose(got_int, exact, rtol=1e-12, atol=1e-13)
    # Both forms clamp |cos gamma| > 1.
    out = core.log_density_integral(np.array([-1.0 - 1e-9, -1.0, 1.0, 1.0 + 1e-9]), B_tau)
    assert out[0] == out[1] and out[2] == out[3]
    out = core.log_density_series(np.array([1.0, 1.0 + 1e-9]), B_tau, lmax)
    assert out[0] == out[1]


@pytest.mark.parametrize("B_tau", [1e-5, 1e-3, 0.03, 1.0, 20.0])
def test_cpp_log_density_matches_numba(B_tau):
    """The series/integral combination agrees with Numba to 1e-12 relative in the log
    domain (the table values are finite everywhere, also where rho underflows)."""
    core = _core()
    c = _grid(B_tau)
    got = core.log_density(c, B_tau)
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, log_density(c, B_tau), rtol=1e-12, atol=1e-13)


def test_cpp_table_matches_numba_for_several_B_tau():
    """rotor_propagator_table equals RotorPropagatorTable for a bisection ladder of taus,
    with the same NaN-free finite values, to 1e-12 relative."""
    core = _core()
    taus = 0.004 * 2.0 ** np.arange(5)
    for B in (0.5, 3.0):
        ref = RotorPropagatorTable(B, taus, n_bins=301).table
        got = core.rotor_propagator_table(B * taus, 301)
        assert got.shape == ref.shape
        np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-13)


def test_cpp_table_rejects_invalid():
    core = _core()
    for bad in ([], [0.1, 0.0], [0.1, -1.0], [math.nan], [math.inf]):
        with pytest.raises(ValueError, match="B_tau"):
            core.rotor_propagator_table(np.array(bad, dtype=np.float64), 10)
    with pytest.raises(ValueError, match="n_bins"):
        core.rotor_propagator_table(np.array([0.1]), 1)
