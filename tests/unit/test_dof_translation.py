"""Tests for pigs.dof.Translation kernels.

The DOF-independent contracts (symmetry of ``sample_near``, consistency of the bridge
sampler and density, rigid invariance) are in test_dof_contracts.py.
"""

import math

import numpy as np
import pytest
from scipy import stats

from helpers.harness import (
    BACKENDS,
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


def build(boundary, ndim=2, lam=LAM, backend="numba"):
    system = System(len(lam), translation=Translation(ndim, lam, boundary))
    return system, dof_kernels(system, GRID, "translation", backend)


@pytest.fixture(scope="module", params=BACKENDS)
def backend(request):
    """The kernel implementation under test: the Numba bundle or the C++ DOF object."""
    return request.param


@pytest.fixture(scope="module")
def open2(backend):
    return build(OpenBoundary(), backend=backend)


@pytest.fixture(scope="module")
def slab(backend):
    return build(BOX, backend=backend)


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


def test_bridge_sigma_per_particle(open2):
    """bridge_sigma(p, k) = sqrt(lam_p 2^k tau), a different value per particle."""
    _, kernels = open2
    for p in range(3):
        for k in range(GRID.max_level + 1):
            expected = math.sqrt(LAM[p] * 2**k * GRID.tau)
            assert kernels.bridge_sigma(p, k) == pytest.approx(expected, rel=1e-15)
    assert kernels.bridge_sigma(0, 1) != kernels.bridge_sigma(1, 1)


def test_link_sigma_per_particle(open2):
    """link_sigma(p, k) = sqrt(2 lam_p 2^k tau): the per-component width of a free link."""
    _, kernels = open2
    for p in range(3):
        for k in range(GRID.max_level + 1):
            expected = math.sqrt(2 * LAM[p] * 2**k * GRID.tau)
            assert kernels.link_sigma(p, k) == pytest.approx(expected, rel=1e-15)


@pytest.mark.parametrize("boundary", [OpenBoundary(), PeriodicBox([20.0, math.inf])])
def test_end_proposal_from_neighbour_is_the_free_link(boundary, backend, rng):
    """sample_near centred on a neighbour, with sigma = link_sigma(p, k), draws exactly
    from the free link: log_near_density - log_link is the same for every x, so the free
    part of a path-end move cancels (bisection level 0).

    Under periodic boundaries this holds while sigma << L (here L = 20). For sigma
    comparable to L the proposal density correctly includes periodic images that the
    minimum-image link does not, and the acceptance then corrects for the difference."""
    _, kernels = build(boundary, backend=backend)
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


def test_log_near_density_is_wrapped_gaussian(slab, rng):
    """log_near_density is the Gaussian about the centre, summed over periodic images."""
    _, kernels = slab
    f = near_log_densities(kernels)
    centre = np.array([0.02, -0.3])
    for sigma in (0.05, 0.4):
        x = BOX.wrapped(np.column_stack([rng.uniform(0, 1, 200), rng.normal(0, 1, 200)]))
        q = BOX.displacement(x, centre)
        expected = wrapped_gaussian_log(q[:, 0], sigma, 1.0) - q[:, 1] ** 2 / (2 * sigma**2)
        ref = wrapped_gaussian_log(np.zeros(1), sigma, 1.0)[0]
        got = f(x, centre, sigma) - f(centre[None, :], centre, sigma)[0]
        np.testing.assert_allclose(got, expected - ref, rtol=1e-10, atol=1e-10)
    assert f(x, centre, 0.0).tolist() == [0.0] * len(x)


# ----------------------------------------------------------------------- bridge


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_bridge_is_exact_free_particle_bridge(ndim, backend, rng):
    """sample_bridge with sigma = bridge_sigma(p, k) is the free-particle Brownian bridge.

    With neighbours a time t = 2^k tau away on each side, each link has variance 2 lam t
    per component, so the midpoint has mean (a + b)/2 and variance
    (2 lam t)^2 / (4 lam t) = lam t.
    """
    _, kernels = build(OpenBoundary(), ndim, backend=backend)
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


def test_log_bridge_density_is_gaussian_up_to_constant(open2, rng):
    """Open boundary: log_bridge_density(x) - log_bridge_density(mid) = -|x-mid|^2/2s^2."""
    _, kernels = open2
    f = bridge_log_densities(kernels)
    a, b = rng.normal(0, 1, 2), rng.normal(0, 1, 2)
    mid = 0.5 * (a + b)
    sigma = 0.7
    x = rng.normal(0, 2, (100, 2))
    got = f(x, a, b, sigma) - f(mid[None, :], a, b, sigma)[0]
    np.testing.assert_allclose(got, -np.sum((x - mid) ** 2, -1) / (2 * sigma**2), rtol=1e-12)


def wrapped_gaussian_log(q, sigma, length, n_images=40):
    """log sum_n exp(-(q + n L)^2 / 2 sigma^2), summed over many images."""
    n = np.arange(-n_images, n_images + 1)
    return np.log(np.sum(np.exp(-((q[..., None] + n * length) ** 2) / (2 * sigma**2)), -1))


@pytest.mark.parametrize("sigma", [0.02, 0.1, 0.3, 1.5])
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


def test_bridge_across_periodic_boundary(slab, rng):
    """The midpoint of x = 0.1 and x = L - 0.1 is 0 (or L), not L/2."""
    _, kernels = slab
    draw = bridge_sampler(kernels)
    a, b = np.array([0.1, 2.0]), np.array([0.9, 4.0])
    exact = draw(a, b, 0.0, rng, 1)[0]  # sigma = 0: the midpoint itself
    assert abs(BOX.displacement(exact, [0.0, 3.0])).max() < 1e-15
    samples = draw(a, b, 0.01, rng, 20_000)
    assert_mean_close(BOX.displacement(samples, [0.0, 3.0]), [0.0, 0.0], replicas=True)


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


def test_rigid_shift_roundtrip(case, rng):
    """Applying a shift and then its inverse restores the path."""
    system, kernels = case
    boundary = system.translation.boundary
    apply = rigid_applier(kernels)
    x = boundary.wrapped(scattered(rng, 50))
    shift = rigid_sampler(kernels, 2)(0.3, rng, 1)[0]
    y = apply(shift, x)
    np.testing.assert_allclose(boundary.displacement(y, x), np.tile(shift, (50, 1)), atol=1e-14)
    np.testing.assert_allclose(boundary.displacement(apply(-shift, y), x), 0.0, atol=1e-14)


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


def test_infinite_dimension_is_open(slab, rng):
    """In the open dimension of a PeriodicBox links use the plain difference."""
    _, kernels = slab
    a, b = np.array([[0.5, 40.0]]), np.array([[0.5, -40.0]])
    assert link_values(kernels)(a, b, 0, 0)[0] == pytest.approx(-(80.0**2) / (4 * 0.5 * 0.25))


def test_one_dimension(backend, rng):
    """Edge case: d = 1."""
    _, kernels = build(PeriodicBox(2.0), ndim=1, backend=backend)
    a, b = np.array([0.1]), np.array([1.9])
    assert link_values(kernels)(a[None], b[None], 0, 0)[0] == pytest.approx(
        -(0.2**2) / (4 * 0.5 * 0.25)
    )
    out = bridge_sampler(kernels)(a, b, 0.1, rng, 1000)
    assert out.shape == (1000, 1) and np.all((out >= 0) & (out < 2.0))
    assert np.isfinite(bridge_log_densities(kernels)(out, a, b, 0.1)).all()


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


# ------------------------------------------------------------- C++ against Numba


def _boundaries(ndim):
    """Open, fully periodic and (for ndim > 1) slab boundaries; box lengths are not all 1."""
    lengths = [1.3, 0.7, 2.1][:ndim]
    slab = [lengths[0]] + [math.inf] * (ndim - 1)
    out = [("open", OpenBoundary()), ("periodic", PeriodicBox(lengths))]
    if ndim > 1:
        out.append(("slab", PeriodicBox(slab)))
    return out


AGREEMENT_CASES = [
    pytest.param(ndim, boundary, id=f"{ndim}d-{name}")
    for ndim in (1, 2, 3)
    for name, boundary in _boundaries(ndim)
]


@pytest.mark.parametrize(("ndim", "boundary"), AGREEMENT_CASES)
def test_cpp_agrees_with_numba(ndim, boundary, rng):
    """Every deterministic kernel of the C++ object equals the Numba one (1e-12), including
    sigma = 0 and the lam = 0 particle. Samplers differ in their draws: see the statistical
    tests above."""
    _, ref = build(boundary, ndim, backend="numba")
    _, cpp = build(boundary, ndim, backend="cpp")
    n = 60
    x, centre = scattered(rng, n, ndim), scattered(rng, 1, ndim)[0]
    a, b = scattered(rng, 1, ndim)[0], scattered(rng, 1, ndim)[0]
    ys = scattered(rng, n, ndim)
    for sigma in (0.0, 0.05, 0.4, 1.5):
        np.testing.assert_allclose(
            near_log_densities(cpp)(x, centre, sigma),
            near_log_densities(ref)(x, centre, sigma),
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            bridge_log_densities(cpp)(x, a, b, sigma),
            bridge_log_densities(ref)(x, a, b, sigma),
            rtol=1e-12,
            atol=1e-12,
        )
    for p in range(len(LAM)):
        for k in range(GRID.max_level + 1):
            assert cpp.bridge_sigma(p, k) == pytest.approx(
                ref.bridge_sigma(p, k), rel=1e-12, abs=1e-12
            )
            assert cpp.link_sigma(p, k) == pytest.approx(ref.link_sigma(p, k), rel=1e-12, abs=1e-12)
            np.testing.assert_allclose(
                link_values(cpp)(x, ys, p, k), link_values(ref)(x, ys, p, k), rtol=1e-12, atol=1e-12
            )
    shift = rng.normal(0, 0.7, ndim)
    np.testing.assert_allclose(
        rigid_applier(cpp)(shift, x), rigid_applier(ref)(shift, x), rtol=1e-12, atol=1e-12
    )
    out = np.empty(ndim)
    ref_out = np.empty(ndim)
    cpp.apply_rigid(shift, x[0], out)
    ref.apply_rigid(shift, x[0], ref_out)
    np.testing.assert_allclose(out, ref_out, rtol=1e-12, atol=1e-12)
    for row in x[:10]:
        u, v = row.copy(), row.copy()
        cpp.project(u)
        ref.project(v)
        np.testing.assert_allclose(u, v, rtol=1e-12, atol=1e-12)


def test_cpp_rejects_four_dimensions():
    """C++ translation supports ndim 1-3; the Python wrapper reports anything else."""
    from pigs import _cpp

    dof = Translation(4, 1.0)
    with pytest.raises(ValueError):
        _cpp.dof_kernels(dof, GRID, System(2, translation=dof))
