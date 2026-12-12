"""The built-in observables on hand-made paths."""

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


# ---------------------------------------------------------------- MixedEnergy


def test_mixed_energy_values_and_unbind_error():
    """MixedEnergy returns (V_c, E_mix - V_c, E_mix) / N and raises before bind."""
    path, _, _ = make_path(n=2, m=5, ndim=3)
    with pytest.raises(RuntimeError, match="before bind"):
        pigs.MixedEnergy().measure(path.view())

    lam, k, alpha = 0.5, 1.4, 0.35
    rng = np.random.default_rng(77)
    x = rng.normal(0.0, 1.0, size=(5, 2, 3))
    u = np.zeros((5, 2, 0))
    obs = pigs.MixedEnergy()
    sim = pigs.Simulation(
        pigs.System(2, translation=pigs.Translation(3, lam)),
        pigs.HarmonicTrap(k),
        pigs.GaussianTrial(alpha),
        pigs.TimeGrid(1.0, 5),
        action=pigs.PrimitiveAction(),
        observables=[obs],
        initial=(x, u),
        rng=1,
    )
    got = obs.measure(sim.path.view())
    v_s = 0.5 * k * np.sum(x**2, axis=(1, 2))
    # Kinetic local energy for GaussianTrial(alpha) in 3D: lam * sum_i (6*alpha - 4*alpha^2*r_i^2)
    t_end = [lam * (2 * 6 * alpha - 4 * alpha**2 * float(np.sum(x[s] ** 2))) for s in (0, -1)]
    e_mix = 0.5 * ((v_s[0] + t_end[0]) + (v_s[-1] + t_end[1]))
    v_c = v_s[2]
    np.testing.assert_allclose(got, np.array([v_c, e_mix - v_c, e_mix]) / 2.0, rtol=1e-13)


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
    do_bind(pigs.PairCorrelation(1.0, window=2), system, grid)  # 2*2 + 1 == 5: fits
    with pytest.raises(ValueError):
        do_bind(pigs.PairCorrelation(1.0, window=3), system, grid)


def test_pair_correlation_window_averages_central_slices():
    """window = w averages over the 2w + 1 central slices with exact normalisation."""
    shell = shells(3, 4.0, 4)
    path, _, _ = make_path(n=3, m=5)
    path.x[1] = LINE  # distances 0.5, 2.7, 3.2 -> bins 0, 2, 3
    path.x[2] = LINE * 0.5  # distances 0.25, 1.35, 1.6 -> bins 0, 1, 1
    path.x[3] = LINE  # distances 0.5, 2.7, 3.2 -> bins 0, 2, 3
    g = bound(pigs.PairCorrelation(4.0, n_bins=4, window=1), path).measure(path.view())
    counts = np.array([3.0, 2.0, 2.0, 2.0])  # 3 slices * 3 pairs = 9 pair counts total
    np.testing.assert_allclose(g, counts / (3 * 3 * shell), rtol=1e-13)
    assert np.sum(g * shell) == pytest.approx(1.0)


@pytest.mark.parametrize("r_max", [0.0, -1.0, math.inf, math.nan])
def test_structure_rejects_bad_r_max(r_max):
    with pytest.raises(ValueError, match="r_max"):
        pigs.PairCorrelation(r_max)
    with pytest.raises(ValueError, match="r_max"):
        pigs.RadialDensity(r_max)


# ---------------------------------------------------------------- RadialDensity


@pytest.mark.parametrize("ndim", [2, 3])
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


def test_radial_density_center_and_minimum_image():
    path, _, _ = make_path(n=1, m=3, ndim=2)
    path.x[1, 0] = [3.2, 1.0]
    obs = bound(pigs.RadialDensity(2.0, n_bins=4, center=np.array([3.0, 1.5])), path)
    np.testing.assert_allclose(obs.measure(path.view()), [0, 1, 0, 0] / shells(2, 2.0, 4))
    path, _, _ = make_path(n=1, m=3, ndim=2, boundary=pigs.PeriodicBox(10.0))
    path.x[1, 0] = [9.5, 0.0]  # 0.5 from the origin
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


def test_orientation_histogram_is_normalised():
    path, _, _ = make_path(n=40, m=3, rotation=True)
    random_orientations(path, 4)
    h = bound(pigs.OrientationHistogram(n_bins=10), path).measure(path.view())
    assert h.shape == (10,)
    assert np.sum(h) * (2 / 10) == pytest.approx(1.0)


def test_histogram_mean_matches_polarization():
    """The binned <cos theta> differs from the exact one by at most half a bin width
    (every value moves by at most that when replaced by its bin centre)."""
    axis, n_bins = np.array([1.0, 2.0, -0.5]), 50
    path, _, _ = make_path(n=30, m=3, rotation=True)
    random_orientations(path, 5)
    obs = bound(pigs.OrientationHistogram(n_bins=n_bins, axis=axis), path)
    h = obs.measure(path.view())
    centers = (obs.bin_edges[1:] + obs.bin_edges[:-1]) / 2
    binned_mean = np.sum(h * centers) * (2 / n_bins)
    unit = axis / np.linalg.norm(axis)
    exact = bound(pigs.Polarization(), path).measure(path.view()) @ unit
    assert abs(binned_mean - exact) <= 1.0 / n_bins


def test_histogram_axis_is_normalised_and_used():
    """Default axis is +z: u along +y gives cos = 0 (bin 5 of 10), not a mixed y/z axis;
    values slightly outside [-1, 1] from floating-point rounding are clipped into the end bins."""
    path, _, _ = make_path(n=2, m=3, rotation=True)
    path.u[1] = [1.0, 0.0, 0.0]
    h = bound(pigs.OrientationHistogram(10, axis=np.array([2.0, 0, 0])), path).measure(path.view())
    np.testing.assert_allclose(h, np.eye(10)[-1] * 5.0)  # all in one bin: h = 1 / bin width
    path.u[1] = [0.0, 1.0, 0.0]
    h = bound(pigs.OrientationHistogram(10), path).measure(path.view())
    np.testing.assert_allclose(h, np.eye(10)[5] * 5.0)
    path.u[1] = np.array([[0.0, 0.0, 1.0 + 1e-12], [0.0, 0.0, -1.0 - 1e-12]])
    h = bound(pigs.OrientationHistogram(10), path).measure(path.view())
    expected = np.zeros(10)
    expected[[0, -1]] = 2.5
    np.testing.assert_allclose(h, expected)


def test_orientation_observables_need_rotation():
    _, system, grid = make_path()  # translation only
    with pytest.raises(ValueError):
        do_bind(pigs.Polarization(), system, grid)
    with pytest.raises(ValueError):
        do_bind(pigs.OrientationHistogram(), system, grid)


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
