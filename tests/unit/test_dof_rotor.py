"""Tests for the C++ linear-rotor DOF (``pigs.dof.LinearRotor`` through ``pigs._cpp``).

The DOF-independent
contracts (symmetry of ``sample_near``, consistency of the bridge
sampler and density, rigid invariance) are in test_dof_contracts.py.
"""

import importlib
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
from helpers.sphere import polar, random_unit
from helpers.stats import DEFAULT_ALPHA, assert_hist_matches
from pigs.dof import LinearRotor
from pigs.path import TimeGrid
from pigs.system import System

GRID = TimeGrid(beta=1.0, n_slices=9)  # tau = 0.125; levels k = 0..3
#: Per-particle B: two particles share B = 1, one has B = 2, one is infinitely heavy.
B = np.array([1.0, 2.0, 0.0, 1.0])
FROZEN = 2
N_BINS = 500

Z = np.array([0.0, 0.0, 1.0])
pigs_core = importlib.import_module("pigs._core")
core = pigs_core.testing


@pytest.fixture(scope="module")
def rotor():
    system = System(len(B), rotation=LinearRotor(B, n_table_bins=N_BINS))
    return dof_kernels(system, GRID, "rotation")


def midpoint(a, b):
    return np.array(core.normalized_midpoint(a, b))


def truncated_half_normal(sigma):
    """Density on [0, pi] proportional to exp(-theta^2 / 2 sigma^2)."""
    return stats.truncnorm(0, math.pi / sigma, scale=sigma)


def truncated_rayleigh_cdf(sigma):
    """CDF on [0, pi] of the density proportional to theta exp(-theta^2 / 2 sigma^2): the
    angle of a 2D Gaussian in the tangent plane, conditioned on theta <= pi."""
    top = -np.expm1(-(math.pi**2) / (2 * sigma**2))
    return lambda t: -np.expm1(-(np.clip(t, 0, math.pi) ** 2) / (2 * sigma**2)) / top


def assert_rotation_about(samples, centre, sigma):
    """Samples are rotated from ``centre`` by a truncated Rayleigh angle (a tangent-plane
    Gaussian), about a uniform perpendicular axis: chi^2 in theta and in the azimuth
    (Bonferroni over 2)."""
    theta, phi = polar(samples, centre)
    top = min(math.pi, 8 * sigma)
    alpha = DEFAULT_ALPHA / 2
    assert_hist_matches(theta, truncated_rayleigh_cdf(sigma), np.linspace(0, top, 31), alpha)
    assert_hist_matches(phi, stats.uniform(0, 2 * math.pi), np.linspace(0, 2 * math.pi, 25), alpha)


# ------------------------------------------------------------------- proposals


@pytest.mark.parametrize(
    ("sigma", "centre"),
    [(0.05, "+z"), (1.0, "random"), (4.0, "-z")],
    ids=["narrow", "wide", "above-pi"],
)
def test_sample_near_density_matches_formula(rotor, sigma, centre, rng):
    """The proposals follow exp(-theta^2 / 2 sigma^2) theta / sin(theta) on the sphere: a
    Gaussian in the tangent plane (a Rayleigh angle truncated at pi), uniform in azimuth.
    Includes u along +-z and sigma > pi."""
    u = {"+z": Z, "-z": -Z, "random": random_unit(rng)}[centre]
    samples = near_sampler(rotor)(np.tile(u, (40_000, 1)), sigma, rng)
    np.testing.assert_allclose(np.linalg.norm(samples, axis=1), 1.0, atol=1e-14)
    assert_rotation_about(samples, u, sigma)


@pytest.mark.parametrize("antipodal", [False, True])
def test_bridge_samples_centred_on_midpoint(rotor, antipodal, rng):
    """sample_bridge rotates the normalised midpoint; for antipodal neighbours the
    midpoint is the deterministic choice of normalized_midpoint."""
    a = random_unit(rng)
    b = -a if antipodal else random_unit(rng)
    sigma = 0.3
    samples = bridge_sampler(rotor)(a, b, sigma, rng, 40_000)
    assert_rotation_about(samples, midpoint(a, b), sigma)


def test_near_and_bridge_density_formulas(rotor, rng):
    """log_near_density = -theta^2 / 2 sigma^2 + ln(theta / sin theta), theta measured from
    the centre; log_bridge_density is the same about the normalised midpoint."""
    near, bridge = near_log_densities(rotor), bridge_log_densities(rotor)
    for sigma in (0.1, 1.0, 5.0):
        a, b, c = random_unit(rng), random_unit(rng), random_unit(rng)
        x = random_unit(rng, 200)
        for got, centre in ((near(x, c, sigma), c), (bridge(x, a, b, sigma), midpoint(a, b))):
            theta, _ = polar(x, centre)
            expected = -(theta**2) / (2 * sigma**2) + np.log(theta / np.sin(theta))
            np.testing.assert_allclose(got, expected, rtol=1e-12)
    assert near(x, c, 0.0).tolist() == [0.0] * len(x)


def test_bridge_density_finite_at_the_poles(rotor, rng):
    """Edge cases: x exactly at the midpoint (theta = 0, e.g. identical neighbours with
    the bead between them) and exactly opposite it (theta = pi). At theta = 0 the
    density is smooth, with the limit theta / sin(theta) -> 1. At theta = pi it
    diverges like 1/(pi - theta), an integrable singularity of zero probability, which
    the kernel caps so that acceptance ratios stay finite."""
    f = bridge_log_densities(rotor)
    a = random_unit(rng)
    values = f(np.array([a, -a]), a, a, 0.2)
    assert np.all(np.isfinite(values))
    assert abs(values[0]) < 1e-12
    m = midpoint(a, -a)
    assert np.all(np.isfinite(f(np.array([m, -m]), a, -a, 0.2)))


# ----------------------------------------------------------------------- links


def test_log_link_is_table_lookup(rotor, rng):
    """log_link(a, b, p, k) is the table lookup of a . b at level k, for the right B_p."""
    a, b = random_unit(rng, 300), random_unit(rng, 300)
    links = link_values(rotor)
    taus = GRID.tau * 2.0 ** np.arange(GRID.max_level + 1)
    for p in (0, 1, 3):
        table = pigs_core.rotor_propagator_table(B[p] * taus, N_BINS)
        for k in range(GRID.max_level + 1):
            expected = [core.interpolate(table[k], c) for c in np.sum(a * b, axis=1)]
            np.testing.assert_allclose(links(a, b, p, k), expected, rtol=0, atol=1e-14)
    # Particles with different B use different tables; equal B share values.
    assert np.all(links(a, b, 0, 1) != links(a, b, 1, 1))
    np.testing.assert_array_equal(links(a, b, 0, 2), links(a, b, 3, 2))


def test_bridge_and_link_sigma(rotor):
    """bridge_sigma = sqrt(B_p 2^k tau) and link_sigma = sqrt(2 B_p 2^k tau): the
    tangent-plane widths of a bridge midpoint and of a free link."""
    for p in range(len(B)):
        for k in range(GRID.max_level + 1):
            assert rotor.bridge_sigma(p, k) == pytest.approx(math.sqrt(B[p] * 2**k * GRID.tau))
            assert rotor.link_sigma(p, k) == pytest.approx(math.sqrt(2 * B[p] * 2**k * GRID.tau))


def test_end_proposal_from_neighbour_approximates_the_free_link(rotor, rng):
    """sample_near centred on a neighbour with sigma = link_sigma(p, k) approximates the
    free link. The small-tau propagator is the tangent-plane Gaussian times the Jacobian
    factor sqrt(theta / sin theta), half the power the proposal carries, so
    log_near_density - log_link = 1/2 ln(theta / sin theta) + const, up to O((B t)^2).
    Measured free-part acceptance of such an end move: 0.98 at B t = 0.125, 0.86 at 1."""
    p, k = 0, 0  # B t = 0.125
    nb = random_unit(rng)
    sigma = rotor.link_sigma(p, k)
    x = near_sampler(rotor)(np.tile(nb, (2000, 1)), sigma, rng)
    mismatch = near_log_densities(rotor)(x, nb, sigma) - link_values(rotor)(
        x, np.tile(nb, (2000, 1)), p, k
    )
    theta, _ = polar(x, nb)
    residual = mismatch - 0.5 * np.log(theta / np.sin(theta))
    assert np.ptp(residual) < 0.05
    assert np.ptp(mismatch) > 5 * np.ptp(residual)  # the half Jacobian is the main term


# ----------------------------------------------------------------------- rigid


def test_rigid_transform_is_proper_rotation(rotor, rng):
    """sample_rigid gives a proper rotation matrix (orthogonal, det +1), and apply_rigid
    applies it: R @ x, so every dot product, hence every link, is unchanged."""
    transforms = rigid_sampler(rotor, 9)(0.7, rng, 20)
    apply = rigid_applier(rotor)
    x = random_unit(rng, 10)
    for t in transforms:
        r = t.reshape(3, 3)
        np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-14)
        assert np.linalg.det(r) == pytest.approx(1.0, abs=1e-14)
        y = apply(t, x)
        np.testing.assert_allclose(y, x @ r.T, atol=1e-15)
        np.testing.assert_allclose(y @ y.T, x @ x.T, atol=1e-14)


@pytest.mark.parametrize("sigma", [0.2, 3.0])
def test_rigid_rotation_angle_and_axis(rotor, sigma, rng):
    """Rigid rotations: uniform axis and a half-normal angle truncated at pi,
    with sigma an absolute angle."""
    r = rigid_sampler(rotor, 9)(sigma, rng, 40_000).reshape(-1, 3, 3)
    angle = np.arccos(np.clip((np.trace(r, axis1=1, axis2=2) - 1) / 2, -1, 1))
    alpha = DEFAULT_ALPHA / 2
    assert_hist_matches(angle, truncated_half_normal(sigma), np.linspace(0, math.pi, 31), alpha)
    axis = np.stack([r[:, 2, 1] - r[:, 1, 2], r[:, 0, 2] - r[:, 2, 0], r[:, 1, 0] - r[:, 0, 1]], 1)
    usable = np.sin(angle) > 0.05  # the axis is ill-defined from R near 0 and pi
    axis = axis[usable] / np.linalg.norm(axis[usable], axis=1, keepdims=True)
    assert_hist_matches(axis[:, 2], stats.uniform(-1, 2), np.linspace(-1, 1, 21), alpha)


# ------------------------------------------------------------------------ B = 0


def test_zero_B_particle_is_frozen(rotor, rng):
    """B = 0 (an infinitely heavy rotor): the free link is a delta function, represented
    by log_link = 0 and sigma = 0. Zero-width proposals return their centre, and nothing
    produces NaN; the other particles keep their tables."""
    links = link_values(rotor)
    for k in range(GRID.max_level + 1):
        assert rotor.bridge_sigma(FROZEN, k) == 0.0
        np.testing.assert_array_equal(
            links(random_unit(rng, 10), random_unit(rng, 10), FROZEN, k), 0.0
        )
    old = random_unit(rng, 50)
    np.testing.assert_array_equal(near_sampler(rotor)(old, 0.0, rng), old)
    a = old[0]
    np.testing.assert_allclose(bridge_sampler(rotor)(a, a, 0.0, rng, 3), np.tile(a, (3, 1)))
    np.testing.assert_array_equal(bridge_log_densities(rotor)(old, a, old[1], 0.0), 0.0)
    assert np.all(links(old, old, 0, 0) != 0.0)  # B > 0 uses its table


def test_all_rotors_frozen(rng):
    """A system in which every B is 0 builds no tables and still has working kernels."""
    system = System(2, rotation=LinearRotor(0.0))
    kernels = dof_kernels(system, GRID, "rotation")
    a, b = random_unit(rng, 5), random_unit(rng, 5)
    np.testing.assert_array_equal(link_values(kernels)(a, b, 1, GRID.max_level), 0.0)
    assert kernels.bridge_sigma(0, 0) == 0.0


def test_prepare_tables_widths_and_distinct_B_mapping():
    """prepare_tables computes sqrt(B 2^k tau) and sqrt(2 B 2^k tau) across all levels and
    maps each distinct B > 0 to its own table (and B = 0 to -1)."""
    dof = LinearRotor(B, n_table_bins=16)
    seen: list[tuple[float, np.ndarray, int]] = []

    def fake_build(b: float, taus: np.ndarray, n_bins: int) -> np.ndarray:
        seen.append((b, taus.copy(), n_bins))
        return np.full((len(taus), n_bins), b)

    rt = dof.prepare_tables(GRID, len(B), fake_build)
    taus = GRID.tau * 2.0 ** np.arange(GRID.max_level + 1)
    np.testing.assert_allclose(rt.sigma, np.sqrt(B[:, None] * taus[None, :]), rtol=1e-15)
    np.testing.assert_allclose(rt.link_sigma, np.sqrt(2.0 * B[:, None] * taus[None, :]), rtol=1e-15)
    np.testing.assert_array_equal(rt.table_of, [0, 1, -1, 0])
    assert [b for b, _, _ in seen] == [1.0, 2.0]
    for _, got_taus, got_bins in seen:
        np.testing.assert_allclose(got_taus, taus, rtol=1e-15)
        assert got_bins == 16
    assert rt.tables.shape == (2, len(taus), 16)
    np.testing.assert_array_equal(rt.tables[0], 1.0)
    np.testing.assert_array_equal(rt.tables[1], 2.0)
