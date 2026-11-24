"""Tests for the built-in observables (hand-made paths, no compilation)."""

import math
from typing import Any, cast

import numpy as np
import pytest
from scipy import stats as sps

import pigs
from helpers.stats import DEFAULT_ALPHA, holm


def make_path(n=3, m=5, ndim=3, boundary=None, rotation=False, translation=True):
    """A bound-ready (path, system, grid) triple built by hand."""
    system = pigs.System(
        n,
        translation=pigs.Translation(ndim, 0.5, boundary or pigs.OpenBoundary())
        if translation
        else None,
        rotation=pigs.LinearRotor(1.0) if rotation else None,
    )
    grid = pigs.TimeGrid(1.0, m)
    return pigs.Path(grid, system), system, grid


def do_bind(obs, system, grid):
    """Observables other than MixedEnergy ignore the simulation argument."""
    obs.bind(cast(Any, None), system, grid)


def bound(obs, path):
    do_bind(obs, path.system, path.grid)
    return obs


def ball(d, r):
    return math.pi ** (d / 2) / math.gamma(d / 2 + 1) * r**d


def shells(d, r_max, n_bins):
    edges = np.linspace(0.0, r_max, n_bins + 1)
    return ball(d, edges[1:]) - ball(d, edges[:-1])


# ---------------------------------------------------------------- CenterPotential


def test_center_potential_window():
    """window = 0 is v_slice[c] / N; window = w averages the 2w + 1 central slices."""
    path, _, _ = make_path(n=4, m=9)
    path.v_slice[:] = np.arange(9.0) ** 2
    c = path.grid.center_slice
    v = path.view()
    assert bound(pigs.CenterPotential(), path).measure(v) == pytest.approx(path.v_slice[c] / 4)
    got = bound(pigs.CenterPotential(window=2), path).measure(v)
    assert got == pytest.approx(path.v_slice[c - 2 : c + 3].mean() / 4)


def test_center_potential_validation():
    _, system, grid = make_path(m=5)
    with pytest.raises(ValueError, match="window"):
        pigs.CenterPotential(window=-1)
    with pytest.raises(TypeError):
        pigs.CenterPotential(window=1.5)  # type: ignore[arg-type]  # deliberately wrong type
    with pytest.raises(ValueError):
        do_bind(pigs.CenterPotential(window=3), system, grid)  # 7 > 5 slices
    do_bind(pigs.CenterPotential(window=2), system, grid)  # 5 slices: fits


# ---------------------------------------------------------------- PairCorrelation

# Three particles on the x axis: distances 0.5, 3.2 and 2.7 (bins 0, 3, 2 of 4 on [0, 4]).
LINE = np.array([[0.0, 0, 0], [0.5, 0, 0], [3.2, 0, 0]])
LINE_COUNTS = np.array([1.0, 0.0, 1.0, 1.0])


def test_pair_correlation_edges():
    obs = pigs.PairCorrelation(r_max=4.0, n_bins=4)
    np.testing.assert_allclose(obs.bin_edges, [0, 1, 2, 3, 4])
    obs.bin_edges[:] = 7.0  # a copy: must not alter the observable
    np.testing.assert_allclose(obs.bin_edges, [0, 1, 2, 3, 4])


def test_pair_correlation_exact_counts_open_and_periodic():
    """Each pair counted once; open: counts / (n_pairs shell); periodic: times V."""
    shell = shells(3, 4.0, 4)
    path, _, _ = make_path(m=3)
    path.x[1] = LINE
    g = bound(pigs.PairCorrelation(4.0, n_bins=4), path).measure(path.view())
    assert g.shape == (4,)
    np.testing.assert_allclose(g, LINE_COUNTS / (3 * shell))
    assert np.sum(g * shell) == pytest.approx(1.0)

    path, _, _ = make_path(m=3, boundary=pigs.PeriodicBox(10.0))
    path.x[1] = LINE
    g = bound(pigs.PairCorrelation(4.0, n_bins=4), path).measure(path.view())
    np.testing.assert_allclose(g, LINE_COUNTS / (3 * shell / 1000.0))


def test_pair_correlation_open_fraction_within_r_max():
    """sum(g * shell) is the fraction of pairs closer than r_max."""
    path, _, _ = make_path(n=6, m=3)
    path.x[1] = np.random.default_rng(1).normal(size=(6, 3))
    d = np.linalg.norm(path.x[1][:, None] - path.x[1][None], axis=-1)[np.triu_indices(6, 1)]
    r_max = 1.5
    obs = bound(pigs.PairCorrelation(r_max, n_bins=10), path)
    g = obs.measure(path.view())
    assert 0 < np.mean(d < r_max) < 1
    assert np.sum(g * shells(3, r_max, 10)) == pytest.approx(np.mean(d < r_max))
    all_in = bound(pigs.PairCorrelation(100.0, n_bins=10), path).measure(path.view())
    assert np.sum(all_in * shells(3, 100.0, 10)) == pytest.approx(1.0)


def test_pair_correlation_window_averages_slices():
    """Two particles at distance 0.5 / 1.5 / 2.5 in slices 1 / 2 / 3: window 1 averages."""
    path, _, _ = make_path(n=2, m=5)
    for s, d in ((1, 0.5), (2, 1.5), (3, 2.5)):
        path.x[s, 1, 0] = d
    shell = shells(3, 3.0, 3)
    v = path.view()
    np.testing.assert_allclose(
        bound(pigs.PairCorrelation(3.0, 3, window=0), path).measure(v), [0, 1, 0] / shell
    )
    np.testing.assert_allclose(
        bound(pigs.PairCorrelation(3.0, 3, window=1), path).measure(v), [1, 1, 1] / shell / 3
    )


def test_pair_correlation_ideal_gas():
    """Uniform random points in a periodic box: g -> 1 in every bin. A bin with a 10%
    bias (e.g. a missing factor in the normalisation) is ~13 standard errors off."""
    n, n_configs, n_bins = 10, 5000, 4
    path, _, _ = make_path(n=n, m=3, boundary=pigs.PeriodicBox(4.0))
    obs = bound(pigs.PairCorrelation(2.0, n_bins=n_bins), path)
    rng = np.random.default_rng(20240607)
    samples = np.empty((n_configs, n_bins))
    for k in range(n_configs):
        path.x[1] = rng.uniform(0.0, 4.0, size=(n, 3))
        samples[k] = obs.measure(path.view())
    z = (samples.mean(axis=0) - 1.0) / (samples.std(axis=0, ddof=1) / math.sqrt(n_configs))
    reject = holm(2 * sps.norm.sf(np.abs(z)), DEFAULT_ALPHA)
    assert not reject.any(), f"z = {z}"


def test_pair_correlation_bind_checks():
    _, system, grid = make_path(boundary=pigs.PeriodicBox([10.0, 6.0, 10.0]))
    do_bind(pigs.PairCorrelation(3.0), system, grid)  # exactly L_min / 2
    with pytest.raises(ValueError, match="r_max"):
        do_bind(pigs.PairCorrelation(3.1), system, grid)
    _, one, grid = make_path(n=1)
    with pytest.raises(ValueError, match="pair"):
        do_bind(pigs.PairCorrelation(1.0), one, grid)
    _, rotor_only, grid = make_path(translation=False, rotation=True)
    with pytest.raises(ValueError):
        do_bind(pigs.PairCorrelation(1.0), rotor_only, grid)
    _, system, grid = make_path(m=5)
    with pytest.raises(ValueError):
        do_bind(pigs.PairCorrelation(1.0, window=3), system, grid)


@pytest.mark.parametrize("r_max", [0.0, -1.0, math.inf, math.nan])
def test_structure_rejects_bad_r_max(r_max):
    with pytest.raises(ValueError, match="r_max"):
        pigs.PairCorrelation(r_max)
    with pytest.raises(ValueError, match="r_max"):
        pigs.RadialDensity(r_max)


# ---------------------------------------------------------------- RadialDensity


def test_radial_density_edges():
    obs = pigs.RadialDensity(r_max=2.0, n_bins=4)
    np.testing.assert_allclose(obs.bin_edges, [0, 0.5, 1, 1.5, 2])
    obs.bin_edges[:] = 7.0
    np.testing.assert_allclose(obs.bin_edges, [0, 0.5, 1, 1.5, 2])


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_radial_density_counts_and_normalisation(ndim):
    """Particles at r = 0.2, 0.7, 1.2 (bins 0, 1, 2 of 4 on [0, 2]) and, for the second
    measurement, one at r = 2.5 (beyond r_max): rho = counts / shell in d dimensions."""
    path, _, _ = make_path(n=4, m=3, ndim=ndim)
    path.x[1, :3, 0] = [0.2, -0.7, 1.2]
    path.x[1, 3, 0] = 1.9
    obs = bound(pigs.RadialDensity(2.0, n_bins=4), path)
    shell = shells(ndim, 2.0, 4)
    rho = obs.measure(path.view())
    assert rho.shape == (4,)
    np.testing.assert_allclose(rho, [1, 1, 1, 1] / shell)
    assert np.sum(rho * shell) == pytest.approx(4.0)
    path.x[1, 3, 0] = 2.5
    rho = obs.measure(path.view())
    np.testing.assert_allclose(rho, [1, 1, 1, 0] / shell)
    assert np.sum(rho * shell) == pytest.approx(3.0)


def test_radial_density_center():
    """Distances are measured from `center`."""
    path, _, _ = make_path(n=1, m=3, ndim=2)
    path.x[1, 0] = [3.2, 1.0]
    obs = bound(pigs.RadialDensity(2.0, n_bins=4, center=np.array([3.0, 1.5])), path)
    np.testing.assert_allclose(obs.measure(path.view()), [0, 1, 0, 0] / shells(2, 2.0, 4))


def test_radial_density_minimum_image():
    """In a periodic box a particle at x = 9.5 is 0.5 from the origin."""
    path, _, _ = make_path(n=1, m=3, ndim=2, boundary=pigs.PeriodicBox(10.0))
    path.x[1, 0] = [9.5, 0.0]
    obs = bound(pigs.RadialDensity(2.0, n_bins=4), path)
    np.testing.assert_allclose(obs.measure(path.view()), [0, 1, 0, 0] / shells(2, 2.0, 4))


def test_radial_density_bind_checks():
    _, system, grid = make_path(boundary=pigs.PeriodicBox(6.0))
    do_bind(pigs.RadialDensity(3.0), system, grid)
    with pytest.raises(ValueError, match="r_max"):
        do_bind(pigs.RadialDensity(3.1), system, grid)
    with pytest.raises(ValueError, match="center"):
        do_bind(pigs.RadialDensity(1.0, center=np.zeros(2)), system, grid)
    _, rotor_only, grid = make_path(translation=False, rotation=True)
    with pytest.raises(ValueError):
        do_bind(pigs.RadialDensity(1.0), rotor_only, grid)


# ---------------------------------------------------------------- orientation


def random_orientations(path, seed):
    u = np.random.default_rng(seed).normal(size=path.u.shape)
    path.u[...] = u / np.linalg.norm(u, axis=-1, keepdims=True)


def test_polarization_is_mean_center_orientation():
    path, _, _ = make_path(n=5, m=5, rotation=True)
    random_orientations(path, 3)
    obs = bound(pigs.Polarization(), path)
    got = obs.measure(path.view())
    assert got.shape == (3,)
    np.testing.assert_allclose(got, path.u[2].mean(axis=0))
    assert not np.allclose(got, path.u[1].mean(axis=0))  # not another slice


def test_orientation_histogram_edges_and_normalisation():
    obs = pigs.OrientationHistogram(n_bins=4)
    np.testing.assert_allclose(obs.bin_edges, [-1, -0.5, 0, 0.5, 1])
    obs.bin_edges[:] = 7.0
    np.testing.assert_allclose(obs.bin_edges, [-1, -0.5, 0, 0.5, 1])
    path, _, _ = make_path(n=40, m=3, rotation=True)
    random_orientations(path, 4)
    h = bound(pigs.OrientationHistogram(n_bins=10), path).measure(path.view())
    assert h.shape == (10,)
    assert np.sum(h) * (2 / 10) == pytest.approx(1.0)


@pytest.mark.parametrize("axis", [None, np.array([1.0, 2.0, -0.5])])
def test_histogram_mean_matches_polarization(axis):
    """The binned <cos theta> differs from the exact one by at most half a bin width
    (every value moves by at most that when replaced by its bin centre)."""
    n_bins = 50
    path, _, _ = make_path(n=30, m=3, rotation=True)
    random_orientations(path, 5)
    obs = bound(pigs.OrientationHistogram(n_bins=n_bins, axis=axis), path)
    h = obs.measure(path.view())
    centers = (obs.bin_edges[1:] + obs.bin_edges[:-1]) / 2
    binned_mean = np.sum(h * centers) * (2 / n_bins)
    unit = np.array([0.0, 0.0, 1.0] if axis is None else axis)
    unit = unit / np.linalg.norm(unit)
    exact = bound(pigs.Polarization(), path).measure(path.view()) @ unit
    assert abs(binned_mean - exact) <= 1.0 / n_bins


def test_histogram_axis_is_normalised_and_used():
    """u along +x: with axis (2, 0, 0) cos = 1 (last bin); with +z cos = 0 (bin 5 of 10)."""
    path, _, _ = make_path(n=2, m=3, rotation=True)
    path.u[1] = [1.0, 0.0, 0.0]
    h = bound(pigs.OrientationHistogram(10, axis=np.array([2.0, 0, 0])), path).measure(path.view())
    np.testing.assert_allclose(h, np.eye(10)[-1] * 5.0)  # all in one bin: h = 1 / bin width
    h = bound(pigs.OrientationHistogram(10), path).measure(path.view())
    np.testing.assert_allclose(h, np.eye(10)[5] * 5.0)


def test_histogram_end_bins():
    """cos theta = +1 and -1 (also marginally outside from round-off) fall in the end bins."""
    path, _, _ = make_path(n=4, m=3, rotation=True)
    path.u[1] = [[0, 0, 1.0], [0, 0, -1.0], [0, 0, 1.0 + 1e-12], [0, 0, -1.0 - 1e-12]]
    h = bound(pigs.OrientationHistogram(8), path).measure(path.view())
    expected = np.zeros(8)
    expected[[0, -1]] = 0.5 / 0.25  # half the particles in each end bin: h = fraction / width
    np.testing.assert_allclose(h, expected)


def test_orientation_observables_need_rotation():
    _, system, grid = make_path()  # translation only
    with pytest.raises(ValueError):
        do_bind(pigs.Polarization(), system, grid)
    with pytest.raises(ValueError):
        do_bind(pigs.OrientationHistogram(), system, grid)


# ---------------------------------------------------------------- shapes


@pytest.mark.parametrize(
    "make",
    [
        lambda: pigs.CenterPotential(),
        lambda: pigs.PairCorrelation(2.0, n_bins=7),
        lambda: pigs.RadialDensity(2.0, n_bins=7),
        lambda: pigs.Polarization(),
        lambda: pigs.OrientationHistogram(n_bins=7),
    ],
    ids=["center_potential", "g_r", "radial_density", "polarization", "cos_theta"],
)
def test_measure_returns_declared_shape(make):
    obs = make()
    path, _, _ = make_path(n=3, m=5, rotation=True)
    random_orientations(path, 6)
    path.x[:] = np.random.default_rng(7).normal(size=path.x.shape)
    bound(obs, path)
    assert np.shape(obs.measure(path.view())) == obs.shape


@pytest.mark.parametrize(
    "make",
    [
        lambda: pigs.CenterPotential(),
        lambda: pigs.PairCorrelation(1.0),
        lambda: pigs.RadialDensity(1.0),
    ],
    ids=["center_potential", "g_r", "radial_density"],
)
def test_measure_before_bind_raises(make):
    """Observables whose normalisation comes from bind fail loudly instead of returning
    numbers computed with placeholder values."""
    path, _, _ = make_path()
    with pytest.raises(RuntimeError, match="before bind"):
        make().measure(path.view())
