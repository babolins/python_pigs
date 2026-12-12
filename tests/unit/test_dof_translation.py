"""Tests for the C++ translation DOF (``pigs.dof.Translation`` through ``pigs._cpp``).

The DOF-independent contracts (symmetry of ``sample_near``, consistency of the bridge
sampler and density, rigid invariance) are in test_dof_contracts.py.
"""

import math

import numpy as np
import pytest
from scipy import stats

from helpers.harness import (
    bridge_log_densities,
    bridge_sampler,
    dof_kernels,
    link_values,
    near_log_densities,
    near_sampler,
    rigid_applier,
    rigid_sampler,
)
from helpers.stats import DEFAULT_ALPHA, assert_hist_matches, assert_mean_close
from pigs.boundary import OpenBoundary, PeriodicBox
from pigs.dof import Translation
from pigs.path import TimeGrid
from pigs.system import System

GRID = TimeGrid(beta=2.0, n_slices=9)  # tau = 0.25; levels k = 0..3
#: Per-particle lam, including an infinitely heavy (lam = 0) particle.
LAM = np.array([0.5, 1.5, 0.0])
FROZEN = 2
BOX = PeriodicBox([1.0, math.inf])  # periodic in x, open in y (a slab in 2D)


def build(boundary, ndim=2, lam=LAM):
    system = System(len(lam), translation=Translation(ndim, lam, boundary))
    return system, dof_kernels(system, GRID, "translation")


@pytest.fixture(scope="module")
def open2():
    return build(OpenBoundary())


@pytest.fixture(scope="module")
def slab():
    return build(BOX)


@pytest.fixture(scope="module", params=["open", "slab"])
def case(request, open2, slab):
    return open2 if request.param == "open" else slab


def scattered(rng, n, d=2):
    """Points spread over several box lengths, to exercise wrapping and minimum images."""
    return rng.uniform(-3.0, 3.0, (n, d))


# ------------------------------------------------------------------------ links


def test_log_link_matches_gaussian(case, rng):
    """log_link = -|dr|^2 / (4 lam 2^k tau), with minimum image under periodic boundaries."""
    system, kernels = case
    boundary = system.translation.boundary
    links = link_values(kernels)
    a, b = scattered(rng, 200), scattered(rng, 200)
    dr2 = np.sum(boundary.displacement(a, b) ** 2, axis=-1)
    for p in (0, 1):
        for k in range(GRID.max_level + 1):
            expected = -dr2 / (4 * LAM[p] * 2**k * GRID.tau)
            np.testing.assert_allclose(links(a, b, p, k), expected, rtol=1e-14)


def test_bridge_and_link_sigma_per_particle(open2):
    """bridge_sigma(p, k) = sqrt(lam_p 2^k tau) and link_sigma(p, k) = sqrt(2 lam_p 2^k tau)."""
    _, kernels = open2
    for p in range(3):
        for k in range(GRID.max_level + 1):
            assert kernels.bridge_sigma(p, k) == pytest.approx(
                math.sqrt(LAM[p] * 2**k * GRID.tau), rel=1e-15
            )
            assert kernels.link_sigma(p, k) == pytest.approx(
                math.sqrt(2 * LAM[p] * 2**k * GRID.tau), rel=1e-15
            )


@pytest.mark.parametrize("boundary", [OpenBoundary(), PeriodicBox([20.0, math.inf])])
def test_end_proposal_from_neighbour_is_the_free_link(boundary, rng):
    """sample_near centred on a neighbour, with sigma = link_sigma(p, k), draws exactly
    from the free link: log_near_density - log_link is the same for every x, so the free
    part of a path-end move cancels (bisection level 0).

    Under periodic boundaries this holds while sigma << L (here L = 20). For sigma
    comparable to L the proposal density correctly includes periodic images that the
    minimum-image link does not, and the acceptance then corrects for the difference."""
    _, kernels = build(boundary)
    p, k = 1, 1
    sigma = kernels.link_sigma(p, k)
    nb = boundary.wrapped(np.array([0.95, 0.4]))
    x = boundary.wrapped(nb + rng.normal(0, 0.3 * sigma, (200, 2)))  # well inside L/2
    diff = near_log_densities(kernels)(x, nb, sigma) - link_values(kernels)(
        x, np.tile(nb, (200, 1)), p, k
    )
    np.testing.assert_allclose(diff, diff[0], rtol=0, atol=1e-12)
    if isinstance(boundary, OpenBoundary):
        draws = near_sampler(kernels)(np.tile(nb, (40_000, 1)), sigma, rng) - nb
        alpha = DEFAULT_ALPHA / 2
        assert_mean_close(draws, 0.0, alpha, replicas=True, atol=1e-12)
        t = 2**k * GRID.tau
        assert_mean_close(draws**2, 2 * LAM[p] * t, alpha, replicas=True)


# ----------------------------------------------------------------------- bridge


@pytest.mark.parametrize("ndim", [1, 3])
def test_bridge_is_exact_free_particle_bridge(ndim, rng):
    """sample_bridge with sigma = bridge_sigma(p, k) is the free-particle Brownian bridge.

    With neighbours a time t = 2^k tau away on each side, each link has variance 2 lam t
    per component, so the midpoint has mean (a + b)/2 and variance
    (2 lam t)^2 / (4 lam t) = lam t.
    """
    _, kernels = build(OpenBoundary(), ndim)
    p, k = 1, 2
    t = 2**k * GRID.tau
    a, b = rng.normal(0, 1, ndim), rng.normal(0, 1, ndim)
    x = bridge_sampler(kernels)(a, b, kernels.bridge_sigma(p, k), rng, 40_000)
    dev = x - 0.5 * (a + b)
    alpha = DEFAULT_ALPHA / 2  # two families: means and second moments
    assert_mean_close(dev, 0.0, alpha, replicas=True, atol=1e-12)
    i, j = np.triu_indices(ndim)
    expected = np.where(i == j, LAM[p] * t, 0.0)
    assert_mean_close(dev[:, i] * dev[:, j], expected, alpha, replicas=True, atol=1e-12)


def wrapped_gaussian_log(q, sigma, length, n_images=40):
    """log sum_n exp(-(q + n L)^2 / 2 sigma^2), summed over many images."""
    n = np.arange(-n_images, n_images + 1)
    return np.log(np.sum(np.exp(-((q[..., None] + n * length) ** 2) / (2 * sigma**2)), -1))


@pytest.mark.parametrize("sigma", [0.1, 1.5])
def test_log_bridge_density_is_wrapped_gaussian(slab, sigma, rng):
    """Periodic dimension: the density of the wrapped bridge proposal sums over images.

    The minimum-image Gaussian alone is wrong by up to a factor 2 near |dx| = L/2, which
    would break detailed balance for wide bridges; the open dimension has no images.
    """
    _, kernels = slab
    f = bridge_log_densities(kernels)
    a, b = np.array([0.95, 0.3]), np.array([0.15, -0.1])  # straddle the cell edge in x
    mid = np.array([0.05, 0.1])  # minimum-image midpoint
    x = BOX.wrapped(np.column_stack([rng.uniform(0, 1, 300), rng.normal(0.1, 1, 300)]))
    q = BOX.displacement(x, mid)
    expected = wrapped_gaussian_log(q[:, 0], sigma, 1.0) - q[:, 1] ** 2 / (2 * sigma**2)
    ref = wrapped_gaussian_log(np.zeros(1), sigma, 1.0)[0]
    got = f(x, a, b, sigma) - f(mid[None, :], a, b, sigma)[0]
    np.testing.assert_allclose(got, expected - ref, rtol=1e-10, atol=1e-10)


# ------------------------------------------------------------------ near, rigid


def test_sample_near_is_gaussian_displacement(open2, rng):
    _, kernels = open2
    old = np.tile(rng.normal(0, 1, 2), (30_000, 1))
    sigma = 0.3
    step = near_sampler(kernels)(old, sigma, rng) - old
    edges = np.linspace(-4, 4, 33) * sigma
    for c in range(2):  # Bonferroni over the two components
        assert_hist_matches(step[:, c], stats.norm(0, sigma), edges, DEFAULT_ALPHA / 2)


def test_sample_rigid_is_gaussian_shift(open2, rng):
    """Rigid shifts are N(0, sigma^2) per component."""
    _, kernels = open2
    sigma = 0.25
    shifts = rigid_sampler(kernels, 2)(sigma, rng, 30_000)
    edges = np.linspace(-4, 4, 33) * sigma
    for c in range(2):  # Bonferroni over the two components
        assert_hist_matches(shifts[:, c], stats.norm(0, sigma), edges, DEFAULT_ALPHA / 2)


def test_outputs_are_wrapped(slab, rng):
    """Every kernel that produces a coordinate wraps it; the open dimension is unbounded."""
    _, kernels = slab
    n = 2000
    olds = BOX.wrapped(scattered(rng, n))
    outputs = [
        near_sampler(kernels)(olds, 0.4, rng),
        bridge_sampler(kernels)(olds[0], olds[1], 0.4, rng, n),
        rigid_applier(kernels)(np.array([0.73, -0.5]), olds),
    ]
    for out in outputs:
        assert np.all((out[:, 0] >= 0) & (out[:, 0] < 1.0))
        assert np.any(out[:, 1] > 1.0) and np.any(out[:, 1] < 0.0)
    x = np.array([-0.25, -7.0])
    kernels.project(x)
    np.testing.assert_array_equal(x, [0.75, -7.0])


# ---------------------------------------------------------------------- lam = 0


def test_zero_lam_particle_is_frozen(case, rng):
    """lam = 0 (infinitely heavy): the free link is a delta function, represented by
    log_link = 0 and sigma = 0. Zero-width proposals return their centre exactly, and
    nothing produces NaN. Other particles are unaffected."""
    system, kernels = case
    boundary = system.translation.boundary
    links = link_values(kernels)
    a, b = scattered(rng, 20), scattered(rng, 20)
    for k in range(GRID.max_level + 1):
        assert kernels.bridge_sigma(FROZEN, k) == 0.0
        np.testing.assert_array_equal(links(a, b, FROZEN, k), 0.0)
    old = boundary.wrapped(a)
    np.testing.assert_array_equal(near_sampler(kernels)(old, 0.0, rng), old)
    np.testing.assert_array_equal(bridge_sampler(kernels)(old[0], old[0], 0.0, rng, 3)[0], old[0])
    np.testing.assert_array_equal(bridge_log_densities(kernels)(old, a[0], b[0], 0.0), 0.0)
    assert np.all(links(a, b, 0, 0) < 0)


# ---------------------------------------------------------------------- errors


def test_cpp_rejects_four_dimensions():
    """C++ translation supports ndim 1-3; the Python wrapper reports anything else."""
    from pigs import _cpp

    dof = Translation(4, 1.0)
    with pytest.raises(ValueError):
        _cpp.dof_kernels(dof, GRID, System(2, translation=dof))


def test_tables_zero_lam_gives_exact_zero_link_coef():
    """Translation.tables sets link_coef to 0.0 (not inf or 1.0) for lam = 0 particles."""
    dof = Translation(2, LAM)
    system = System(len(LAM), translation=dof)
    sigma, link_sigma, link_coef = dof.tables(GRID, system)
    taus = GRID.tau * 2.0 ** np.arange(GRID.max_level + 1)
    np.testing.assert_allclose(sigma, np.sqrt(LAM[:, None] * taus[None, :]), rtol=1e-15)
    np.testing.assert_allclose(link_sigma, np.sqrt(2.0 * LAM[:, None] * taus[None, :]), rtol=1e-15)
    np.testing.assert_allclose(link_coef[:2], 0.25 / (LAM[:2, None] * taus[None, :]), rtol=1e-15)
    np.testing.assert_array_equal(link_coef[FROZEN], 0.0)
