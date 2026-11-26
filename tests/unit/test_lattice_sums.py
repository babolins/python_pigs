"""Dipolar lattice sums by Ewald summation.

References used here, all independent of the Ewald code:

- the Epstein zeta function of the triangular lattice, in closed form through Hurwitz zeta
  functions (exact to rounding);
- brute-force direct sums over a large disc (2D, plus the analytic continuum tail) or a
  large sphere (3D, averaged over the cutoff radius to suppress the lattice-point noise);
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.special import zeta

from pigs.potentials.lattice_sums import (
    Surface,
    dipolar_coupling_tensor,
    dipolar_lattice_sum,
)

SQ3_2 = 0.8660254037844386  # sqrt(3) / 2
TRIANGULAR = np.array([[1.0, 0.0], [0.5, SQ3_2]])
OBLIQUE = np.array([[1.1, 0.0], [0.35, 1.3]])
CUBIC = np.eye(3)
TRICLINIC = np.array([[1.0, 0.1, 0.0], [0.2, 1.1, 0.1], [0.1, 0.3, 0.9]])

# sum' |R|^-3 over the unit triangular lattice: 6 zeta(3/2) L_{-3}(3/2), exact to rounding.
EPSTEIN_TRIANGULAR = 6.0 * zeta(1.5) * 3.0**-1.5 * (zeta(1.5, 1.0 / 3.0) - zeta(1.5, 2.0 / 3.0))


# ---------------------------------------------------------------------------------------
# Independent references
# ---------------------------------------------------------------------------------------


def dipole_tensor(v: np.ndarray) -> np.ndarray:
    """``T(v) = (I - 3 v v^T / |v|^2) / |v|^3`` for each row of ``v``: shape (n, 3, 3)."""
    d2 = np.sum(v * v, axis=1)
    return (np.eye(3) - 3.0 * v[:, :, None] * v[:, None, :] / d2[:, None, None]) / (d2**1.5)[
        :, None, None
    ]


def lattice_points(r, lattice_vectors, rmax):
    """The vectors ``r + R`` with ``0 < |r + R| <= rmax``, as 3-vectors, one slab of the
    first lattice index at a time (a dense grid at ``rmax = 1500`` takes gigabytes)."""
    a = np.asarray(lattice_vectors, dtype=float)
    r3 = np.zeros(3)
    r3[: len(r)] = r
    if a.shape[1] == 2:
        a = np.column_stack([a, np.zeros(a.shape[0])])
    dual = np.linalg.pinv(a).T  # a_i . dual_j = delta_ij (no 2 pi)
    reach = rmax + np.linalg.norm(r3)
    limits = np.ceil(reach * np.linalg.norm(dual, axis=1)).astype(int)
    rest = [np.arange(-m, m + 1) for m in limits[1:]]
    grid = np.stack(np.meshgrid(*rest, indexing="ij"), axis=-1).reshape(-1, a.shape[0] - 1)
    for n in range(-limits[0], limits[0] + 1):
        v = r3 + n * a[0] + grid @ a[1:]
        d2 = np.sum(v * v, axis=1)
        yield v[(d2 > 1e-20) & (d2 <= rmax**2)]


def sorted_partial_sums(r, lattice_vectors, rmax):
    """Radii ``|r + R| <= rmax`` in increasing order and the running sum of ``T(r + R)``."""
    v = np.concatenate(list(lattice_points(r, lattice_vectors, rmax)))
    d2 = np.sum(v * v, axis=1)
    order = np.argsort(d2)
    return np.sqrt(d2[order]), np.cumsum(dipole_tensor(v[order]), axis=0)


def direct_sum_2d_with_tail(r, lattice_vectors, rmax):
    """Direct sum over the disc ``|r + R| <= rmax`` plus the continuum tail of the rest.

    The neglected tail is ``(1/A) integral_{rho > rmax} T 2 pi rho d rho``: ``2 pi / (A rmax)``
    for ``zz`` and half of that, negated, for ``xx`` and ``yy`` (the angular average of
    ``1 - 3 cos^2`` is -1/2).
    """
    area = abs(np.linalg.det(np.asarray(lattice_vectors, dtype=float)))
    total = sum(dipole_tensor(v).sum(axis=0) for v in lattice_points(r, lattice_vectors, rmax))
    tail = 2.0 * math.pi / (area * rmax)
    return total + tail * np.diag([-0.5, -0.5, 1.0])


def direct_sum_3d_spherical(r, lattice_vectors, rmax):
    """Sum over spheres ``|r + R| <= rho`` averaged over ``rho`` in ``[0.8, 1] rmax``.

    The spherical sums converge (to the ``vacuum`` value) but oscillate with the lattice-point
    noise of the boundary; averaging over the radius suppresses it by a factor ~50.
    """
    radii, partial = sorted_partial_sums(r, lattice_vectors, rmax)
    index = np.searchsorted(radii, np.linspace(0.8 * rmax, rmax, 200)) - 1
    return partial[index].mean(axis=0)


# ---------------------------------------------------------------------------------------
# The reference value for the triangular lattice
# ---------------------------------------------------------------------------------------


def test_triangular_self_sum_matches_exact_epstein_value():
    s = dipolar_lattice_sum([0.0, 0.0], TRIANGULAR)
    assert s.shape == (3, 3)
    assert s[2, 2] == pytest.approx(EPSTEIN_TRIANGULAR, abs=1e-11)
    assert s[0, 0] == pytest.approx(-EPSTEIN_TRIANGULAR / 2.0, abs=1e-11)
    assert s[1, 1] == pytest.approx(-EPSTEIN_TRIANGULAR / 2.0, abs=1e-11)
    assert np.abs(s - np.diag(np.diag(s))).max() < 1e-12


def test_2d_matches_direct_sum_plus_tail():
    """Self sum and off-site sums against a disc of radius 400 plus the continuum tail (the
    disc boundary's lattice-point noise is about 5e-7)."""
    assert dipolar_lattice_sum([0.0, 0.0], TRIANGULAR) == pytest.approx(
        direct_sum_2d_with_tail([0.0, 0.0], TRIANGULAR, 400.0), abs=3e-6
    )
    for lattice in (TRIANGULAR, OBLIQUE):
        r = np.array([0.31, 0.12])
        reference = direct_sum_2d_with_tail(r, lattice, 400.0)
        ewald = dipolar_lattice_sum(r, lattice)
        assert np.abs(ewald - reference).max() < 3e-6


# ---------------------------------------------------------------------------------------
# Independence from the splitting parameter, and the truncation bounds
# ---------------------------------------------------------------------------------------

CASES: dict[str, tuple[np.ndarray, list[float], Surface | None]] = {
    "2d oblique off-site": (OBLIQUE, [-0.4, 0.55, 0.0], None),
    "3d vacuum off-site": (TRICLINIC, [0.31, 0.12, -0.2], "vacuum"),
    "3d tinfoil self": (CUBIC, [0.0, 0.0, 0.0], "tinfoil"),
}


@pytest.mark.parametrize("case", CASES)
def test_independent_of_splitting_parameter(case):
    lattice, r, surface = CASES[case]
    reference = dipolar_lattice_sum(r, lattice, surface=surface)
    base = math.sqrt(math.pi) / abs(np.linalg.det(np.asarray(lattice)[:, : len(lattice)])) ** (
        1.0 / len(lattice)
    )
    for factor in (0.5, 2.0):
        other = dipolar_lattice_sum(r, lattice, surface=surface, alpha=factor * base)
        assert np.abs(other - reference).max() < 1e-10, f"alpha = {factor} * default"


@pytest.mark.parametrize("case", ["2d oblique off-site", "3d vacuum off-site"])
@pytest.mark.parametrize(("tol", "alpha_factor"), [(1e-2, 0.5), (1e-5, 1.0), (1e-8, 2.0)])
def test_truncation_error_is_within_tol(case, tol, alpha_factor):
    """The whole neglected tail is bounded by ``tol`` (relative to 1/V or A^-3/2), for the
    real-space series (small alpha) as well as the reciprocal one (large alpha)."""
    lattice, r, surface = CASES[case]
    dim = len(lattice)
    measure = abs(np.linalg.det(np.asarray(lattice)[:, :dim]))
    scale = 1.0 / measure if dim == 3 else measure**-1.5
    alpha = alpha_factor * math.sqrt(math.pi) / measure ** (1.0 / dim)
    exact = dipolar_lattice_sum(r, lattice, surface=surface, tol=1e-14, alpha=alpha)
    rough = dipolar_lattice_sum(r, lattice, surface=surface, tol=tol, alpha=alpha)
    assert np.abs(rough - exact).max() <= tol * scale


# ---------------------------------------------------------------------------------------
# Structure of the sum: symmetries, traces
# ---------------------------------------------------------------------------------------


def test_3d_vacuum_is_traceless_and_tinfoil_has_trace_minus_four_pi_over_v():
    volume = abs(np.linalg.det(TRICLINIC))
    for r in ([0.0, 0.0, 0.0], [0.31, 0.12, -0.2]):
        vacuum = dipolar_lattice_sum(r, TRICLINIC, surface="vacuum")
        tinfoil = dipolar_lattice_sum(r, TRICLINIC, surface="tinfoil")
        assert np.abs(vacuum - vacuum.T).max() < 1e-12
        assert np.trace(vacuum) == pytest.approx(0.0, abs=1e-10)
        assert np.trace(tinfoil) == pytest.approx(-4.0 * math.pi / volume, abs=1e-10)


# ---------------------------------------------------------------------------------------
# 3D: surface terms
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("lattice", [CUBIC, TRICLINIC], ids=["cubic", "triclinic"])
def test_vacuum_matches_large_spherical_direct_sum(lattice):
    r = np.array([0.31, 0.12, 0.2])
    reference = direct_sum_3d_spherical(r, lattice, 40.0)
    vacuum = dipolar_lattice_sum(r, lattice, surface="vacuum")
    tinfoil = dipolar_lattice_sum(r, lattice, surface="tinfoil")
    # Radius-averaged spherical sums are accurate to ~3e-5 at R = 40 (measured).
    assert np.abs(vacuum - reference).max() < 3e-4
    # ... which is far from the tinfoil value (the surface term is ~ 4 pi / 3V).
    assert np.abs(tinfoil - reference).max() > 1.0


# ---------------------------------------------------------------------------------------
# The coupling tensor
# ---------------------------------------------------------------------------------------


def test_coupling_tensor_blocks_symmetries_and_prefactors():
    rng = np.random.default_rng(7)
    sites = np.column_stack([rng.uniform(0.0, 1.0, size=(5, 2)), np.zeros(5)])
    strength = 2.5
    s = dipolar_coupling_tensor(sites, OBLIQUE, strength=strength)
    assert s.shape == (5, 5, 3, 3)
    assert s.flags.c_contiguous
    for i in range(5):
        for j in range(5):
            assert np.abs(s[i, j] - s[j, i].T).max() < 1e-13
            assert np.abs(s[i, j] - s[i, j].T).max() < 1e-13
            if i != j:
                expected = (
                    strength / (4.0 * math.pi) * dipolar_lattice_sum(sites[i] - sites[j], OBLIQUE)
                )
                assert np.abs(s[i, j] - expected).max() < 1e-12
                assert np.trace(s[i, j]) == pytest.approx(0.0, abs=1e-11)
                assert s[i, j, 0, 2] == 0.0
                assert s[i, j, 1, 2] == 0.0
        selfsum = dipolar_lattice_sum([0.0, 0.0, 0.0], OBLIQUE)
        assert np.abs(s[i, i] - strength / (4.0 * math.pi) * selfsum / 2.0).max() < 1e-12


# ---------------------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------------------


def test_invalid_lattice_vectors_raise():
    shapes = [np.eye(3)[:1], np.ones((4, 3)), np.ones((3, 2)), np.ones((2, 4)), np.ones(3)]
    for bad in shapes:
        with pytest.raises(ValueError, match="lattice_vectors"):
            dipolar_lattice_sum([0.0, 0.0, 0.0], bad, surface="vacuum")
    degenerate = [
        [[1.0, 0.0], [2.0, 0.0]],  # parallel
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],  # coplanar
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],  # zero vector
        [[1.0, 0.0], [1.0, 1e-12]],  # nearly parallel
    ]
    for bad in degenerate:
        with pytest.raises(ValueError, match=r"degenerate|non-zero"):
            dipolar_lattice_sum([0.1, 0.0, 0.0], bad, surface="vacuum" if len(bad) == 3 else None)
    with pytest.raises(ValueError, match="finite"):
        dipolar_lattice_sum([0.0, 0.0], np.array([[1.0, 0.0], [np.nan, 1.0]]))
    with pytest.raises(ValueError, match="z = 0"):
        dipolar_lattice_sum([0.0, 0.0, 0.0], [[1.0, 0.0, 0.1], [0.0, 1.0, 0.0]])


def test_surface_rules():
    with pytest.raises(ValueError, match="surface must be None for a 2D"):
        dipolar_lattice_sum([0.1, 0.2], TRIANGULAR, surface="vacuum")
    with pytest.raises(ValueError, match="surface must be 'tinfoil' or 'vacuum'"):
        dipolar_lattice_sum([0.1, 0.2, 0.3], CUBIC)
    with pytest.raises(ValueError, match="surface"):
        dipolar_coupling_tensor([[0.0, 0.0, 0.0]], CUBIC)
    with pytest.raises(ValueError, match="surface"):
        dipolar_coupling_tensor([[0.0, 0.0]], TRIANGULAR, surface="tinfoil")


def test_invalid_points_sites_and_numbers_raise():
    for bad in ([0.1], [0.1, 0.2, 0.3, 0.4], np.nan * np.ones(3)):
        with pytest.raises(ValueError, match=r"r must be|finite"):
            dipolar_lattice_sum(bad, CUBIC, surface="vacuum")
    with pytest.raises(ValueError, match="three components"):
        dipolar_lattice_sum([0.1, 0.2], CUBIC, surface="vacuum")
    for bad in (np.zeros((0, 3)), np.zeros(3), np.zeros((2, 4))):
        with pytest.raises(ValueError, match="sites must be"):
            dipolar_coupling_tensor(bad, TRIANGULAR)
    with pytest.raises(ValueError, match="sites 0 and 2 coincide"):
        dipolar_coupling_tensor([[0.0, 0.0], [0.3, 0.1], [0.0, 0.0]], TRIANGULAR)
    for tol in (0.0, -1e-3, 1.0, float("nan")):
        with pytest.raises(ValueError, match="tol"):
            dipolar_lattice_sum([0.1, 0.2], TRIANGULAR, tol=tol)
    for alpha in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="alpha"):
            dipolar_lattice_sum([0.1, 0.2], TRIANGULAR, alpha=alpha)
    with pytest.raises(ValueError, match="strength"):
        dipolar_coupling_tensor([[0.0, 0.0]], TRIANGULAR, strength=float("nan"))
