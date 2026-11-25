"""Contracts every DOF must satisfy.

The generic moves rely on these for detailed balance; if one fails, the shared acceptance
formulas silently sample the wrong distribution. Every test is parametrised over the DOF
cases below, and any future DOF must be added to them.

1. ``sample_near`` is symmetric, and ``log_near_density`` is its log density.
2. ``log_bridge_density`` is the log density of ``sample_bridge``, up to a constant that
   does not depend on the neighbours.
3. ``apply_rigid`` leaves every ``log_link`` unchanged, and ``sample_rigid`` proposes a
   transform and its inverse with equal probability.

Everything DOF-specific lives in one :class:`DOFCase` subclass per DOF; the checks use
only its methods, so covering a new DOF means writing one subclass and adding it to
``CASES``. The checks are functions of the kernels, so the positive controls at the end
can feed them deliberately broken kernels and show that each check has the power to
catch the bug.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

import numpy as np
import pytest
from numba import njit
from numpy.polynomial.legendre import leggauss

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
from helpers.sphere import from_polar, polar, random_unit
from helpers.stats import (
    DEFAULT_ALPHA,
    assert_counts_match,
    assert_same_distribution,
    assert_symmetric_counts,
    holm,
)
from pigs._kernels.geometry import normalized_midpoint
from pigs.boundary import Boundary, OpenBoundary, PeriodicBox
from pigs.dof import DOFKernels, LinearRotor, Translation
from pigs.path import TimeGrid
from pigs.system import System

GRID = TimeGrid(beta=1.0, n_slices=17)  # tau = 1/16; levels k = 0..4
N_PAIRS = 200_000
N_BRIDGE = 100_000
_GL_X, _GL_W = leggauss(8)


# ----------------------------------------------------------------------- cases


class DOFCase(ABC):
    """One DOF configuration under test, with everything the checks need to know about
    its manifold. To cover a new DOF, subclass this and add an instance to ``CASES``.

    The *chart* maps points ``x`` to local coordinates ``q`` around a centre, with area
    element ``jacobian(q) dq``; checks bin counts in the chart and integrate densities
    over its cells.
    """

    name: str
    kernels: DOFKernels
    centre: np.ndarray
    sigmas: tuple[float, float]  # (small, large) widths to check
    rigid_size: int  # DegreeOfFreedom.rigid_transform_size

    @abstractmethod
    def coords(self, x: np.ndarray, centre: np.ndarray) -> np.ndarray:
        """Chart coordinates of points ``x`` (shape ``(n, w)``), shape ``(n, chart_dim)``."""

    @abstractmethod
    def point(self, q: np.ndarray, centre: np.ndarray) -> np.ndarray:
        """Points at chart coordinates ``q`` (the inverse of :meth:`coords`)."""

    @abstractmethod
    def jacobian(self, q: np.ndarray) -> np.ndarray:
        """Area element of the manifold in chart coordinates."""

    @abstractmethod
    def region(self, radius: float) -> np.ndarray:
        """Chart box ``[[lo, hi], ...]`` holding the points within ``radius`` of the
        centre."""

    @abstractmethod
    def uniform(self, rng, n: int, radius: float, centre: np.ndarray) -> np.ndarray:
        """``n`` points uniform (in the manifold's measure) on :meth:`region`."""

    @abstractmethod
    def neighbours(self, rng, sigma: float) -> list[tuple[np.ndarray, np.ndarray]]:
        """Pairs of bridge neighbours with different midpoints and separations, including
        any configuration that is a special case for this DOF."""

    @abstractmethod
    def midpoint(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """The centre of ``sample_bridge(a, b)``, computed independently of the kernel."""

    @abstractmethod
    def worldline(self, rng) -> np.ndarray:
        """A random path of ``GRID.n_slices`` beads with typical link lengths."""

    @abstractmethod
    def inverse(self, transforms: np.ndarray) -> np.ndarray:
        """The inverse of each rigid transform (rows of ``sample_rigid`` output)."""

    @abstractmethod
    def odd_statistics(self, transforms: np.ndarray) -> np.ndarray:
        """Statistics of each transform that change sign under inversion."""

    def __repr__(self) -> str:
        return self.name


class TranslationCase(DOFCase):
    """A 2D translation. Chart: ``q = displacement(x, centre)``, area element 1; in a
    periodic dimension the chart covers at most one period, ``[-L/2, L/2)``."""

    rigid_size = 2

    def __init__(self, name, boundary: Boundary, sigmas, centre, backend: str) -> None:
        self.name, self.boundary, self.sigmas = name, boundary, sigmas
        self.centre = np.asarray(centre, dtype=float)
        system = System(1, translation=Translation(2, 0.7, boundary))
        self.kernels = dof_kernels(system, GRID, "translation", backend)

    def coords(self, x, centre):
        return self.boundary.displacement(x, centre)

    def point(self, q, centre):
        return self.boundary.wrapped(centre + q)

    def jacobian(self, q):
        return np.ones(q.shape[:-1])

    def region(self, radius):
        r = np.minimum(radius, 0.5 * self.boundary.box_lengths(2))
        return np.stack([-r, r], axis=1)

    def uniform(self, rng, n, radius, centre):
        lo, hi = self.region(radius).T
        return self.point(rng.uniform(lo, hi, (n, 2)), centre)

    def neighbours(self, rng, sigma):
        q = np.full(2, 0.4 * sigma)  # straddles the cell edge when the centre is on it
        c = self.centre
        return [
            (self.point(q, c), self.point(-q, c)),
            (self.point(q, c), self.point(-2.0 * q, c)),
        ]

    def midpoint(self, a, b):
        return self.boundary.wrapped(a - 0.5 * self.boundary.displacement(a, b))

    def worldline(self, rng):
        return self.point(0.3 * np.cumsum(rng.normal(size=(GRID.n_slices, 2)), axis=0), np.zeros(2))

    def inverse(self, transforms):
        return -transforms

    def odd_statistics(self, transforms):
        return transforms  # the shift itself


class RotorCase(DOFCase):
    """A linear rotor. Chart: polar ``q = (theta, phi)`` about the centre, area element
    sin(theta)."""

    name = "rotor"
    rigid_size = 9

    def __init__(self, sigmas, centre, backend: str) -> None:
        self.sigmas = sigmas
        self.centre = np.asarray(centre, dtype=float)
        system = System(1, rotation=LinearRotor(1.0))
        self.kernels = dof_kernels(system, GRID, "rotation", backend)

    def coords(self, x, centre):
        theta, phi = polar(x, centre)
        return np.stack([theta, phi], axis=-1)

    def point(self, q, centre):
        return from_polar(centre, q[..., 0], q[..., 1])

    def jacobian(self, q):
        return np.sin(q[..., 0])

    def region(self, radius):
        return np.array([[0.0, min(math.pi, radius)], [0.0, 2 * math.pi]])

    def uniform(self, rng, n, radius, centre):
        """Area-uniform on the cap theta <= radius (accurate for tiny caps)."""
        top = min(math.pi, radius)
        theta = 2 * np.arcsin(np.sqrt(rng.uniform(0, 1, n)) * math.sin(top / 2))
        return self.point(np.stack([theta, rng.uniform(0, 2 * math.pi, n)], -1), centre)

    def neighbours(self, rng, sigma):
        a = self.point(np.array([0.5 * sigma, 0.3]), self.centre)
        b = self.point(np.array([0.8 * sigma, 2.5]), self.centre)
        u = random_unit(rng)
        # The last pair is antipodal: the bridge centre is the deterministic midpoint.
        return [(a, b), (random_unit(rng), random_unit(rng)), (u, -u)]

    def midpoint(self, a, b):
        return np.array(normalized_midpoint(a, b))

    def worldline(self, rng):
        u = self.centre + 0.3 * np.cumsum(rng.normal(size=(GRID.n_slices, 3)), axis=0)
        return u / np.linalg.norm(u, axis=1, keepdims=True)

    def inverse(self, transforms):
        return transforms.reshape(-1, 3, 3).transpose(0, 2, 1).reshape(-1, 9)

    def odd_statistics(self, transforms):
        """The antisymmetric part of R: 2 sin(angle) times the axis."""
        r = transforms.reshape(-1, 3, 3)
        return np.stack(
            [r[:, 2, 1] - r[:, 1, 2], r[:, 0, 2] - r[:, 2, 0], r[:, 1, 0] - r[:, 0, 1]], 1
        )


#: Every DOF configuration the contracts are checked for. Periodic: periodic in x
#: (L = 1), open in y; the centre sits on the cell edge, and the large sigma is half the box.
CASES = {
    "translation-open": lambda backend: TranslationCase(
        "translation-open", OpenBoundary(), (1e-3, 1.0), [0.3, -0.2], backend
    ),
    "translation-periodic": lambda backend: TranslationCase(
        "translation-periodic", PeriodicBox([1.0, math.inf]), (1e-3, 0.5), [0.0, 0.2], backend
    ),
    "rotor": lambda backend: RotorCase((1e-3, 3.0), [0.36, -0.48, 0.8], backend),
}


@pytest.fixture(
    scope="module",
    params=[(name, backend) for name in CASES for backend in BACKENDS],
    ids=lambda p: f"{p[0]}-{p[1]}",
)
def case(request):
    """One kernel build per (DOF case, backend), shared by the module's tests."""
    name, backend = request.param
    return CASES[name](backend)


SIGMA_IDS = ["small-sigma", "large-sigma"]


# ---------------------------------------------------------------------- binning


def cell_index(q, region, n_bins):
    """Flat cell index of chart coordinates on an ``n_bins``-per-axis grid over ``region``,
    or -1 outside it."""
    lo, hi = region[:, 0], region[:, 1]
    t = (q - lo) / (hi - lo)
    inside = np.all((t >= 0) & (t < 1), axis=-1)
    idx = np.clip((t * n_bins).astype(int), 0, n_bins - 1)
    flat = np.ravel_multi_index(tuple(idx.T), (n_bins,) * q.shape[-1])
    return np.where(inside, flat, -1)


def cell_integrals(density, case, region, n_bins):
    """``int_cell density(q) J(q) dq`` for every cell, by tensor Gauss–Legendre per cell."""
    nodes, weights, bins = [], [], []
    for lo, hi in region:
        edges = np.linspace(lo, hi, n_bins + 1)
        half = 0.5 * np.diff(edges)[:, None]
        nodes.append((0.5 * (edges[:-1, None] + edges[1:, None]) + half * _GL_X).ravel())
        weights.append((half * _GL_W).ravel())
        bins.append(np.repeat(np.arange(n_bins), _GL_X.size))
    q = np.stack(np.meshgrid(*nodes, indexing="ij"), -1).reshape(-1, len(nodes))
    w = np.prod(np.meshgrid(*weights, indexing="ij"), axis=0).ravel()
    cell = np.ravel_multi_index(np.meshgrid(*bins, indexing="ij"), (n_bins,) * len(nodes))
    values = density(q) * case.jacobian(q) * w
    return np.bincount(cell.ravel(), weights=values, minlength=n_bins ** len(nodes))


# ------------------------------------------------------------------- the checks


def check_near_symmetric(case, kernels, sigma, rng, n_bins=4):
    """Contract 1. With ``old`` uniform on a region and ``new`` from ``sample_near``, the
    binned pairs that stay in the region have a symmetric joint distribution iff the
    proposal is symmetric."""
    radius = 3 * sigma
    old = case.uniform(rng, N_PAIRS, radius, case.centre)
    new = near_sampler(kernels)(old, sigma, rng)
    region = case.region(radius)
    i = cell_index(case.coords(old, case.centre), region, n_bins)
    j = cell_index(case.coords(new, case.centre), region, n_bins)
    keep = (i >= 0) & (j >= 0)
    table = np.zeros((n_bins ** region.shape[0],) * 2, dtype=np.int64)
    np.add.at(table, (i[keep], j[keep]), 1)
    return assert_symmetric_counts(table)


def density_normalisation_and_test(case, draws, log_density, centre, sigma, alpha, n_bins=6):
    """The histogram of ``draws`` in a chart around ``centre`` matches ``exp(log_density)``
    integrated over each cell. Returns the integral of ``exp(log_density)`` over the
    region, so callers can check that the dropped constant depends on ``sigma`` only."""
    region = case.region(8 * sigma)

    def density(q):
        return np.exp(log_density(case.point(q, centre)))

    mass = cell_integrals(density, case, region, n_bins)
    cells = cell_index(case.coords(draws, centre), region, n_bins)
    counts = np.bincount(cells[cells >= 0], minlength=mass.size)
    outside = int(np.sum(cells < 0))
    # The region holds all but ~exp(-32) of the mass, so any draw outside it is a failure.
    assert_counts_match(np.append(counts, outside), np.append(mass / mass.sum(), 0.0), alpha)
    return mass.sum()


def check_near_density(case, kernels, sigma, rng):
    """Contract 1b: ``log_near_density`` is the log density of ``sample_near`` (the
    path-end move draws from a neighbour and needs it), up to a constant in sigma."""
    centres = [case.centre, case.neighbours(rng, sigma)[0][0]]
    alpha = DEFAULT_ALPHA / len(centres)
    draw, log_near = near_sampler(kernels), near_log_densities(kernels)
    norms = [
        density_normalisation_and_test(
            case,
            draw(np.tile(c, (N_BRIDGE, 1)), sigma, rng),
            lambda x, c=c: log_near(x, c, sigma),
            c,
            sigma,
            alpha,
        )
        for c in centres
    ]
    np.testing.assert_allclose(norms, norms[0], rtol=1e-9)


def check_bridge_density(case, kernels, sigma, rng):
    """Contract 2: ``log_bridge_density`` is the log density of ``sample_bridge``, up to
    a constant that does not depend on the neighbours."""
    pairs = case.neighbours(rng, sigma)
    alpha = DEFAULT_ALPHA / len(pairs)  # Bonferroni over the pairs of neighbours
    draw, log_bridge = bridge_sampler(kernels), bridge_log_densities(kernels)
    norms = [
        density_normalisation_and_test(
            case,
            draw(a, b, sigma, rng, N_BRIDGE),
            lambda x, a=a, b=b: log_bridge(x, a, b, sigma),
            case.midpoint(a, b),
            sigma,
            alpha,
        )
        for a, b in pairs
    ]
    np.testing.assert_allclose(norms, norms[0], rtol=1e-9)


def check_rigid_inverse_symmetry(case, kernels, sigma, rng, n=100_000):
    """Contract 3b. A transform and its inverse are equally likely: every statistic that
    is odd under inversion has the same distribution as its negative. The two halves of
    the sample are compared so that the two sides are independent."""
    transforms = rigid_sampler(kernels, case.rigid_size)(sigma, rng, n)
    first, second = transforms[: n // 2], case.inverse(transforms[n // 2 :])
    a, b = case.odd_statistics(first), case.odd_statistics(second)
    # alpha = 0 makes the helper report without rejecting; Holm decides across components.
    pvalues = [
        assert_same_distribution(a[:, c], b[:, c], alpha=0.0).pvalue for c in range(a.shape[1])
    ]
    reject = holm(pvalues)
    assert not reject.any(), f"transform and inverse differ: p-values {pvalues}"


# ------------------------------------------------------------------------ tests


@pytest.mark.parametrize("which", [0, 1], ids=SIGMA_IDS)
def test_sample_near_is_symmetric(case, which, rng):
    """Contract 1: the density of old -> new equals that of new -> old."""
    check_near_symmetric(case, case.kernels, case.sigmas[which], rng)


@pytest.mark.parametrize("which", [0, 1], ids=SIGMA_IDS)
def test_log_near_density_matches_sample_near(case, which, rng):
    """Contract 1b: draws of sample_near follow exp(log_near_density) around any centre,
    including a centre on the periodic cell edge."""
    check_near_density(case, case.kernels, case.sigmas[which], rng)


@pytest.mark.parametrize("which", [0, 1], ids=SIGMA_IDS)
def test_log_bridge_density_matches_sample_bridge(case, which, rng):
    """Contract 2: draws of sample_bridge follow exp(log_bridge_density), and the dropped
    normalisation does not depend on the neighbours (including antipodal rotor
    neighbours and translation neighbours across the periodic cell edge)."""
    check_bridge_density(case, case.kernels, case.sigmas[which], rng)


@pytest.mark.parametrize("which", [0, 1], ids=SIGMA_IDS)
def test_rigid_move_preserves_links(case, which, rng):
    """Contract 3a: apply_rigid leaves log_link unchanged for every link at every level."""
    x = case.worldline(rng)
    transform = rigid_sampler(case.kernels, case.rigid_size)(case.sigmas[which], rng, 1)[0]
    y = rigid_applier(case.kernels)(transform, x)
    links = link_values(case.kernels)
    for k in range(GRID.max_level + 1):
        step = 2**k
        before = links(x[:-step], x[step:], 0, k)
        after = links(y[:-step], y[step:], 0, k)
        np.testing.assert_allclose(after, before, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("which", [0, 1], ids=SIGMA_IDS)
def test_rigid_transform_and_inverse_equally_likely(case, which, rng):
    """Contract 3b: sample_rigid proposes T and T^-1 with equal probability."""
    check_rigid_inverse_symmetry(case, case.kernels, case.sigmas[which], rng)


# ------------------------------------------------------------- positive controls


@pytest.fixture(scope="module")
def open_case():
    # Numba only: the controls feed the checks njit-compiled broken kernels, which a C++
    # object cannot be replaced by (`_replace` on a DOFKernels bundle).
    return CASES["translation-open"]("numba")


@njit
def _drifting_near(old, sigma, rng, out):
    for i in range(old.shape[0]):
        out[i] = old[i] + sigma * (rng.standard_normal() + 0.1)


@njit
def _wider_bridge(a, b, sigma, rng, out):
    for i in range(a.shape[0]):
        out[i] = 0.5 * (a[i] + b[i]) + 1.05 * sigma * rng.standard_normal()


@njit
def _biased_shift(sigma, rng, transform):
    for i in range(transform.shape[0]):
        transform[i] = sigma * (rng.standard_normal() + 0.03)


def test_symmetry_check_detects_drift(open_case, rng):
    """A proposal drifting by 0.1 sigma is caught by the contract-1 check."""
    broken = open_case.kernels._replace(sample_near=_drifting_near)
    with pytest.raises(AssertionError, match="not symmetric"):
        check_near_symmetric(open_case, broken, 1.0, rng)


def test_bridge_check_detects_wrong_width(open_case, rng):
    """A bridge sampler 5% wider than its density is caught by the contract-2 check."""
    broken = open_case.kernels._replace(sample_bridge=_wider_bridge)
    with pytest.raises(AssertionError, match="does not match"):
        check_bridge_density(open_case, broken, 1.0, rng)


def test_inverse_symmetry_check_detects_bias(open_case, rng):
    """Shifts with a mean of 0.03 sigma are caught by the contract-3b check."""
    broken = open_case.kernels._replace(sample_rigid=_biased_shift)
    with pytest.raises(AssertionError, match="inverse differ"):
        check_rigid_inverse_symmetry(open_case, broken, 1.0, rng)
