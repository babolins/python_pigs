"""Dipolar lattice sums by Ewald summation.

References used here, all independent of the Ewald code:

- the Epstein zeta function of the triangular lattice, in closed form through Hurwitz zeta
  functions (exact to rounding), and its rounded value 11.034176;
- brute-force direct sums over a large disc (2D, plus the analytic continuum tail) or a
  large sphere (3D, averaged over the cutoff radius to suppress the lattice-point noise);
- a naive truncated sum (a disc of radius ``50 nmax``, as a straightforward direct sum
  would use), reproduced below as a positive control. It exists only in this test.
"""

from __future__ import annotations

import math
import time

import numpy as np
import pytest
from scipy.special import zeta

from pigs.potentials.lattice_sums import (
    Surface,
    _as_lattice,
    _cell_radius,
    _real_tail_bound,
    _reciprocal_tail_bound,
    dipolar_coupling_tensor,
    dipolar_lattice_sum,
)

SQ3_2 = 0.8660254037844386  # sqrt(3) / 2
TRIANGULAR = np.array([[1.0, 0.0], [0.5, SQ3_2]])
TRIANGULAR_CELL_AREA = SQ3_2
OBLIQUE = np.array([[1.1, 0.0], [0.35, 1.3]])
CUBIC = np.eye(3)
TRICLINIC = np.array([[1.0, 0.1, 0.0], [0.2, 1.1, 0.1], [0.1, 0.3, 0.9]])

# sum' |R|^-3 over the unit triangular lattice: 6 zeta(3/2) L_{-3}(3/2), exact to rounding.
EPSTEIN_TRIANGULAR = 6.0 * zeta(1.5) * 3.0**-1.5 * (zeta(1.5, 1.0 / 3.0) - zeta(1.5, 2.0 / 3.0))
PLAN_TRIANGULAR = 11.034176  # converged to 1e-6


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


def hexagonal_geometry(nmax):
    """The 3 nmax^2 sites of a unit triangular lattice in a hexagon-shaped patch, and the
    supercell vectors ``2 d u1``, ``2 d u2`` (``d = nmax sqrt(3)/2``) that tile the plane
    with it."""
    e1, e2 = np.array([1.0, 0.0]), np.array([0.5, SQ3_2])
    sites = []
    for n1 in range(-nmax, nmax + 1):
        for n2 in range(-nmax, nmax + 1):
            if abs(n1 + n2) > nmax or n1 + n2 == nmax or n1 == nmax or n2 == nmax:
                continue
            sites.append(n1 * e1 + n2 * e2)
    d = nmax * SQ3_2
    u1, u2 = np.array([SQ3_2, 0.5]), np.array([0.0, 1.0])
    return np.array(sites), np.array([2.0 * d * u1, 2.0 * d * u2])


def truncated_direct_smat(sites, nmax, rcut=None):
    """The truncated direct-sum coupling matrix without ``c_dd / 4 pi``.

    A direct sum over the images ``2 d (n1 u1 + n2 u2)`` with ``|n1 + n2| <= mmax`` and
    ``|v| <= rcut = 50 nmax``, the self image omitted. Physically incorrect (the tail is
    neglected), so it exists
    only as the positive control of the Ewald implementation.
    """
    d = nmax * SQ3_2
    rcut = 50.0 * nmax if rcut is None else rcut
    mmax = math.floor(rcut / nmax) + 1
    u1, u2 = np.array([SQ3_2, 0.5]), np.array([0.0, 1.0])
    n1, n2 = np.meshgrid(np.arange(-mmax, mmax + 1), np.arange(-mmax, mmax + 1), indexing="ij")
    keep = np.abs(n1 + n2) <= mmax
    shifts = 2.0 * d * (n1[keep, None] * u1 + n2[keep, None] * u2)
    n = len(sites)
    smat = np.zeros((n, n, 3, 3))
    for i in range(n):
        for j in range(i + 1):
            v2 = sites[i] - sites[j] + shifts
            inside = (np.sum(v2 * v2, axis=1) <= rcut**2) & (np.sum(v2 * v2, axis=1) > 0.0)
            v = np.zeros((int(inside.sum()), 3))
            v[:, :2] = v2[inside]
            smat[j, i] = dipole_tensor(v).sum(axis=0)
            smat[i, j] = smat[j, i]
    return smat


# ---------------------------------------------------------------------------------------
# The reference value for the triangular lattice
# ---------------------------------------------------------------------------------------


def test_triangular_self_sum_matches_exact_epstein_value():
    s = dipolar_lattice_sum([0.0, 0.0], TRIANGULAR)
    assert s.shape == (3, 3)
    # The quoted value is rounded to 1e-6; the closed form is the tighter reference.
    assert abs(EPSTEIN_TRIANGULAR - PLAN_TRIANGULAR) < 1e-6
    assert s[2, 2] == pytest.approx(EPSTEIN_TRIANGULAR, abs=1e-11)
    assert s[0, 0] == pytest.approx(-EPSTEIN_TRIANGULAR / 2.0, abs=1e-11)
    assert s[1, 1] == pytest.approx(-EPSTEIN_TRIANGULAR / 2.0, abs=1e-11)
    off_diagonal = s - np.diag(np.diag(s))
    assert np.abs(off_diagonal).max() < 1e-12


def test_triangular_self_sum_matches_direct_sum_plus_continuum_tail():
    reference = direct_sum_2d_with_tail([0.0, 0.0], TRIANGULAR, 400.0)
    ewald = dipolar_lattice_sum([0.0, 0.0], TRIANGULAR)
    # Lattice-point noise of the disc boundary: measured 5e-7 at R = 400, 1e-5 at R = 100.
    assert np.abs(ewald - reference).max() < 3e-6
    assert reference[2, 2] == pytest.approx(PLAN_TRIANGULAR, abs=3e-6)


@pytest.mark.slow
def test_triangular_self_sum_matches_direct_sum_to_r1500():
    reference = direct_sum_2d_with_tail([0.0, 0.0], TRIANGULAR, 1500.0)
    assert reference[2, 2] == pytest.approx(EPSTEIN_TRIANGULAR, abs=1e-6)


def test_off_site_2d_matches_direct_sum_plus_tail():
    for lattice in (TRIANGULAR, OBLIQUE):
        r = np.array([0.31, 0.12])
        reference = direct_sum_2d_with_tail(r, lattice, 400.0)
        ewald = dipolar_lattice_sum(r, lattice)
        assert np.abs(ewald - reference).max() < 3e-6


# ---------------------------------------------------------------------------------------
# Independence from the splitting parameter, and the truncation bounds
# ---------------------------------------------------------------------------------------

CASES: dict[str, tuple[np.ndarray, list[float], Surface | None]] = {
    "2d self": (TRIANGULAR, [0.0, 0.0, 0.0], None),
    "2d off-site": (TRIANGULAR, [0.31, 0.12, 0.0], None),
    "2d oblique off-site": (OBLIQUE, [-0.4, 0.55, 0.0], None),
    "3d vacuum self": (TRICLINIC, [0.0, 0.0, 0.0], "vacuum"),
    "3d vacuum off-site": (TRICLINIC, [0.31, 0.12, -0.2], "vacuum"),
    "3d tinfoil self": (CUBIC, [0.0, 0.0, 0.0], "tinfoil"),
    "3d tinfoil off-site": (TRICLINIC, [0.31, 0.12, -0.2], "tinfoil"),
}


@pytest.mark.parametrize("case", CASES)
def test_independent_of_splitting_parameter(case):
    lattice, r, surface = CASES[case]
    reference = dipolar_lattice_sum(r, lattice, surface=surface)
    # The default is of order sqrt(pi) / cell length; vary it by a factor of about 3 each way.
    base = math.sqrt(math.pi) / abs(np.linalg.det(np.asarray(lattice)[:, : len(lattice)])) ** (
        1.0 / len(lattice)
    )
    for factor in (0.5, 0.8, 1.5, 2.0):
        other = dipolar_lattice_sum(r, lattice, surface=surface, alpha=factor * base)
        assert np.abs(other - reference).max() < 1e-10, f"alpha = {factor} * default"


@pytest.mark.parametrize("case", ["2d oblique off-site", "3d vacuum off-site"])
@pytest.mark.parametrize("tol", [1e-2, 1e-5, 1e-8])
@pytest.mark.parametrize("alpha_factor", [0.5, 1.0, 2.0])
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


def _lattice_points_near(basis, dual, radius, shift):
    """All ``shift + sum_i n_i basis_i`` with ``|.| <= radius`` (``dual`` includes the 2 pi)."""
    reach = radius + np.linalg.norm(shift)
    limits = np.ceil(reach * np.linalg.norm(dual, axis=1) / (2.0 * math.pi)).astype(int)
    axes = [np.arange(-m, m + 1) for m in limits]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, basis.shape[0])
    points = shift + grid @ basis
    return points[np.linalg.norm(points, axis=1) <= radius]


@pytest.mark.parametrize("lattice", [TRIANGULAR, OBLIQUE, TRICLINIC], ids=["tri", "obl", "3d"])
@pytest.mark.parametrize("alpha_factor", [0.5, 1.0, 2.0])
def test_tail_bounds_dominate_the_actual_neglected_tails(lattice, alpha_factor):
    """The integral bounds exceed the brute-force sums of the neglected terms' operator norms,
    over shifted real-space lattices and the reciprocal lattice, at the smallest cutoffs for
    which they are valid (where the tails are largest)."""
    lat = _as_lattice(lattice, "vacuum" if len(lattice) == 3 else None)
    alpha = alpha_factor * math.sqrt(math.pi) / lat.measure ** (1.0 / lat.dim)
    scale_up = 12.0 / alpha  # far beyond the cutoffs: the remaining tail is negligible

    def real_norms(v):
        r = np.linalg.norm(v, axis=1)
        e = np.array([math.erfc(alpha * x) for x in r])
        g = 2.0 * alpha / math.sqrt(math.pi) * np.exp(-((alpha * r) ** 2))
        b = e / r**3 + g / r**2
        c = 3.0 * b + 2.0 * alpha**2 * g
        t = (
            b[:, None, None] * np.eye(3)
            - c[:, None, None] * v[:, :, None] * v[:, None, :] / (r**2)[:, None, None]
        )
        return np.abs(np.linalg.eigvalsh(t)).max(axis=1)

    for shift in (np.zeros(3), np.array([0.3, 0.2, 0.1 if lat.dim == 3 else 0.0])):
        for extra in (0.0, 1.0 / alpha):
            cutoff = 2.0 * _cell_radius(lat.vectors) + 3.0 / alpha + extra
            v = _lattice_points_near(lat.vectors, lat.dual, cutoff + scale_up, shift)
            beyond = v[np.linalg.norm(v, axis=1) > cutoff]
            assert real_norms(beyond).sum() <= _real_tail_bound(cutoff, lat, alpha)

    for extra in (0.0, 2.0 * alpha):
        cutoff = 2.0 * _cell_radius(lat.dual) + 2.0 * alpha + extra
        g = _lattice_points_near(lat.dual, lat.vectors, cutoff + 12.0 * alpha, np.zeros(3))
        gn = np.linalg.norm(g, axis=1)
        g = g[gn > cutoff]
        gn = gn[gn > cutoff]
        if lat.dim == 3:
            norms = 4.0 * math.pi / lat.measure * np.exp(-(gn**2) / (4.0 * alpha**2))
        else:  # the larger of the in-plane and zz eigenvalues of the 2D reciprocal terms
            erfc = np.array([math.erfc(x / (2.0 * alpha)) for x in gn])
            gauss = (
                4.0 * alpha * math.sqrt(math.pi) / lat.measure * np.exp(-(gn**2) / (4 * alpha**2))
            )
            zz = np.abs(gauss - 2.0 * math.pi * gn / lat.measure * erfc)
            norms = np.maximum(2.0 * math.pi * gn / lat.measure * erfc, zz)
        assert norms.sum() <= _reciprocal_tail_bound(cutoff, lat, alpha)


def test_tolerance_is_relative_to_the_cell_scale():
    """Scaling lengths by lambda scales the sum by lambda^-3 and the work not at all."""
    cases: list[tuple[np.ndarray, list[float], Surface | None]] = [
        (OBLIQUE, [-0.4, 0.55, 0.0], None),
        (TRICLINIC, [0.31, 0.12, -0.2], "vacuum"),
    ]
    for lattice, r, surface in cases:
        base = dipolar_lattice_sum(r, lattice, surface=surface)
        for lam in (0.01, 25.0):
            scaled = dipolar_lattice_sum(lam * np.array(r), lam * lattice, surface=surface)
            assert np.abs(scaled * lam**3 - base).max() < 1e-10


# ---------------------------------------------------------------------------------------
# Structure of the sum: symmetries, traces
# ---------------------------------------------------------------------------------------


def test_2d_sum_is_symmetric_traceless_and_block_diagonal():
    rng = np.random.default_rng(20240607)
    for lattice in (TRIANGULAR, OBLIQUE):
        for _ in range(4):
            r = np.append(rng.uniform(-1.0, 1.0, size=2), 0.0)
            s = dipolar_lattice_sum(r, lattice)
            scale = max(1.0, np.abs(s).max())  # large close to a lattice point
            assert np.abs(s - s.T).max() < 1e-12 * scale
            assert np.trace(s) == pytest.approx(0.0, abs=1e-11 * scale)
            assert s[2, 2] == pytest.approx(-(s[0, 0] + s[1, 1]), abs=1e-11 * scale)
            assert s[0, 2] == 0.0
            assert s[1, 2] == 0.0
            # T(-v) = T(v): the sum over a lattice is even in r.
            assert np.abs(dipolar_lattice_sum(-r, lattice) - s).max() < 1e-12 * scale


def test_2d_in_plane_relations_of_symmetric_lattices():
    """Hexagonal and square lattices are isotropic in the plane at a symmetric point:
    ``xx = yy = -zz / 2``, ``xy = 0``."""
    for lattice in (TRIANGULAR, np.eye(2)):
        s = dipolar_lattice_sum([0.0, 0.0], lattice)
        assert s[0, 0] == pytest.approx(s[1, 1], abs=1e-12)
        assert s[0, 0] == pytest.approx(-s[2, 2] / 2.0, abs=1e-11)
        assert abs(s[0, 1]) < 1e-12


def test_3d_vacuum_is_traceless_and_tinfoil_has_trace_minus_four_pi_over_v():
    volume = abs(np.linalg.det(TRICLINIC))
    for r in ([0.0, 0.0, 0.0], [0.31, 0.12, -0.2]):
        vacuum = dipolar_lattice_sum(r, TRICLINIC, surface="vacuum")
        tinfoil = dipolar_lattice_sum(r, TRICLINIC, surface="tinfoil")
        assert np.abs(vacuum - vacuum.T).max() < 1e-12
        assert np.trace(vacuum) == pytest.approx(0.0, abs=1e-10)
        assert np.trace(tinfoil) == pytest.approx(-4.0 * math.pi / volume, abs=1e-10)


def test_sum_does_not_depend_on_the_choice_of_lattice_basis():
    """A sheared basis of the same lattice (huge reciprocal cell) gives the same sum."""
    sheared_2d = np.array([TRIANGULAR[0], TRIANGULAR[1] + 200.0 * TRIANGULAR[0]])
    r2 = [0.31, 0.12]
    assert (
        np.abs(dipolar_lattice_sum(r2, sheared_2d) - dipolar_lattice_sum(r2, TRIANGULAR)).max()
        < 1e-10
    )
    sheared_3d = TRICLINIC.copy()
    sheared_3d[2] += 9.0 * TRICLINIC[0] - 40.0 * TRICLINIC[1]
    sheared_3d[1] -= 25.0 * TRICLINIC[0]
    r3 = [0.31, 0.12, -0.2]
    for surface in ("vacuum", "tinfoil"):
        expected = dipolar_lattice_sum(r3, TRICLINIC, surface=surface)
        got = dipolar_lattice_sum(r3, sheared_3d, surface=surface)
        assert np.abs(got - expected).max() < 1e-9


def test_sum_is_periodic_in_r():
    cases: list[tuple[np.ndarray, Surface | None]] = [(OBLIQUE, None), (TRICLINIC, "vacuum")]
    for lattice, surface in cases:
        n = len(lattice)
        r = np.array([0.21, -0.13, 0.0 if n == 2 else 0.17])
        shift = 2.0 * np.asarray(lattice)[0] - np.asarray(lattice)[1]
        shift = np.append(shift, 0.0) if len(shift) == 2 else shift
        base = dipolar_lattice_sum(r, lattice, surface=surface)
        assert np.abs(dipolar_lattice_sum(r + shift, lattice, surface=surface) - base).max() < 1e-10
        # A lattice point, however it is reached, is the self sum.
        selfsum = dipolar_lattice_sum(np.zeros(3), lattice, surface=surface)
        at_lattice_point = np.append(np.asarray(lattice)[1], 0.0)[:3]
        assert (
            np.abs(dipolar_lattice_sum(at_lattice_point, lattice, surface=surface) - selfsum).max()
            < 1e-10
        )


# ---------------------------------------------------------------------------------------
# 3D: surface terms
# ---------------------------------------------------------------------------------------


def test_cubic_self_sum_vacuum_is_zero_and_tinfoil_is_the_surface_term():
    vacuum = dipolar_lattice_sum([0.0, 0.0, 0.0], CUBIC, surface="vacuum")
    tinfoil = dipolar_lattice_sum([0.0, 0.0, 0.0], CUBIC, surface="tinfoil")
    assert np.abs(vacuum).max() < 1e-11  # cubic symmetry and tracelessness
    assert np.abs(tinfoil + 4.0 * math.pi / 3.0 * np.eye(3)).max() < 1e-11


def test_tinfoil_differs_from_vacuum_by_the_documented_surface_term():
    """vacuum = tinfoil + (4 pi / 3V) I, for any lattice and any r."""
    volume = abs(np.linalg.det(TRICLINIC))
    for r in ([0.0, 0.0, 0.0], [0.31, 0.12, -0.2], [0.5, 0.5, 0.5]):
        vacuum = dipolar_lattice_sum(r, TRICLINIC, surface="vacuum")
        tinfoil = dipolar_lattice_sum(r, TRICLINIC, surface="tinfoil")
        diff = vacuum - tinfoil
        assert np.abs(diff - 4.0 * math.pi / (3.0 * volume) * np.eye(3)).max() < 1e-10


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


def test_self_sum_3d_matches_spherical_direct_sum():
    reference = direct_sum_3d_spherical(np.zeros(3), TRICLINIC, 40.0)
    assert (
        np.abs(dipolar_lattice_sum(np.zeros(3), TRICLINIC, surface="vacuum") - reference).max()
        < 3e-4
    )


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


def test_coupling_tensor_accepts_2d_sites_and_matches_3d_sites():
    sites2 = np.array([[0.0, 0.0], [0.4, 0.3]])
    sites3 = np.column_stack([sites2, np.zeros(2)])
    a = dipolar_coupling_tensor(sites2, TRIANGULAR)
    b = dipolar_coupling_tensor(sites3, np.column_stack([TRIANGULAR, np.zeros(2)]))
    assert np.array_equal(a, b)


def test_coupling_tensor_rows_sum_to_the_full_triangular_lattice():
    """Summed over the sites of the cell, the supercell images of ``j`` reassemble the whole
    unit triangular lattice: ``sum_{j != i} S_ij + 2 S_ii = sum' T / 4 pi * strength``."""
    sites, vectors = hexagonal_geometry(2)
    strength = 4.0 * math.pi
    s = dipolar_coupling_tensor(sites, vectors, strength=strength)
    n = len(sites)
    full = s.sum(axis=1) + np.stack([s[i, i] for i in range(n)])  # S_ii counted twice
    expected = np.diag([-0.5, -0.5, 1.0]) * EPSTEIN_TRIANGULAR
    for i in range(n):
        assert np.abs(full[i] - expected).max() < 1e-10


def test_coupling_tensor_3d_surface_terms():
    sites = np.array([[0.0, 0.0, 0.0], [0.35, 0.2, 0.45]])
    volume = abs(np.linalg.det(TRICLINIC))
    vacuum = dipolar_coupling_tensor(sites, TRICLINIC, surface="vacuum", strength=3.0)
    tinfoil = dipolar_coupling_tensor(sites, TRICLINIC, surface="tinfoil", strength=3.0)
    for i in range(2):
        for j in range(2):
            assert np.abs(vacuum[i, j] - vacuum[j, i].T).max() < 1e-13
    # Every pair (and the self pair, halved) differs by strength / (4 pi) (4 pi / 3V) I.
    expected = 3.0 / (3.0 * volume)
    assert np.abs(vacuum[0, 1] - tinfoil[0, 1] - expected * np.eye(3)).max() < 1e-10
    assert np.abs(vacuum[0, 0] - tinfoil[0, 0] - expected / 2.0 * np.eye(3)).max() < 1e-10


# ---------------------------------------------------------------------------------------
# Positive control: the truncated direct sum
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("nmax", [2, pytest.param(4, marks=pytest.mark.slow)])
def test_truncated_direct_sum_differs_by_the_predicted_tail(nmax):
    """The truncated sum (disc of radius ``50 nmax``) falls short of the converged sum by the
    continuum tail ``2 pi / (A r_cut)`` per block, i.e. by 0.66% (N = 12) or 0.33% (N = 48) of
    ``sum' r^-3`` once the blocks are summed over the cell."""
    sites, vectors = hexagonal_geometry(nmax)
    n = len(sites)
    assert n == 3 * nmax**2
    rcut = 50.0 * nmax
    area = abs(np.linalg.det(vectors))
    assert area == pytest.approx(n * TRIANGULAR_CELL_AREA)

    truncated = truncated_direct_smat(sites, nmax)
    ewald = dipolar_coupling_tensor(sites, vectors, strength=4.0 * math.pi)
    for i in range(n):  # the truncated matrix has no factor 1/2 on S_ii
        ewald[i, i] *= 2.0
    shortfall = ewald - truncated  # = the neglected tail, positive-definite along zz
    tail = 2.0 * math.pi / (area * rcut)

    # Per block: tail * diag(-1/2, -1/2, 1) up to the lattice-point noise of the disc edge.
    assert np.abs(shortfall[..., 2, 2] - tail).max() < 0.01 * tail
    assert np.abs(shortfall[..., 0, 0] + tail / 2.0).max() < 0.02 * tail
    assert np.abs(shortfall[..., 1, 1] + tail / 2.0).max() < 0.02 * tail

    # Summed over the cell: -2 pi / (a_site r_cut) of 11.034176, a relative error of
    # about -0.66% (N = 12) and -0.33% (N = 48).
    converged = ewald[..., 2, 2].sum(axis=1)
    assert np.abs(converged - EPSTEIN_TRIANGULAR).max() < 1e-10
    relative = (truncated[..., 2, 2].sum(axis=1) - converged) / converged
    predicted = -n * tail / EPSTEIN_TRIANGULAR
    assert predicted == pytest.approx(-0.0066 if nmax == 2 else -0.0033, abs=1e-4)
    assert np.abs(relative - predicted).max() < 1e-5
    # The shortfall is far above the accuracy of the Ewald sums: the control has teeth.
    assert np.abs(relative).min() > 0.5 * abs(predicted)


def test_48_site_lattice_is_fast():
    sites, vectors = hexagonal_geometry(4)
    assert len(sites) == 48
    start = time.perf_counter()
    tensor = dipolar_coupling_tensor(sites, vectors, strength=1.0)
    elapsed = time.perf_counter() - start
    assert tensor.shape == (48, 48, 3, 3)
    assert elapsed < 1.0, f"took {elapsed:.2f} s"


# ---------------------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        np.eye(3)[:1],  # one vector
        np.ones((4, 3)),  # four vectors
        np.ones((3, 2)),  # three vectors in 2D
        np.ones((2, 4)),
        np.ones(3),
        np.ones((2, 2, 2)),
    ],
    ids=["one", "four", "three-2d", "four-comp", "1d", "3d-array"],
)
def test_wrong_lattice_vector_shapes_raise(bad):
    with pytest.raises(ValueError, match="lattice_vectors"):
        dipolar_lattice_sum([0.0, 0.0, 0.0], bad, surface="vacuum")


@pytest.mark.parametrize(
    "bad",
    [
        [[1.0, 0.0], [2.0, 0.0]],  # parallel
        [[1.0, 0.0], [0.0, 0.0]],  # zero vector
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],  # coplanar
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],  # zero vector
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 1e-12]],  # nearly coplanar
        [[1.0, 0.0], [1.0, 1e-12]],  # nearly parallel
    ],
)
def test_degenerate_lattice_vectors_raise(bad):
    surface = "vacuum" if len(bad) == 3 else None
    with pytest.raises(ValueError, match=r"degenerate|non-zero"):
        dipolar_lattice_sum([0.1, 0.0, 0.0], bad, surface=surface)


def test_non_finite_lattice_vectors_raise():
    bad = np.array([[1.0, 0.0], [np.nan, 1.0]])
    with pytest.raises(ValueError, match="finite"):
        dipolar_lattice_sum([0.0, 0.0], bad)


def test_2d_lattice_must_lie_in_the_plane():
    with pytest.raises(ValueError, match="z = 0"):
        dipolar_lattice_sum([0.0, 0.0, 0.0], [[1.0, 0.0, 0.1], [0.0, 1.0, 0.0]])
    with pytest.raises(ValueError, match="plane"):
        dipolar_lattice_sum([0.1, 0.2, 0.3], TRIANGULAR)


def test_surface_rules():
    with pytest.raises(ValueError, match="surface must be None for a 2D"):
        dipolar_lattice_sum([0.1, 0.2], TRIANGULAR, surface="vacuum")
    with pytest.raises(ValueError, match="surface must be 'tinfoil' or 'vacuum'"):
        dipolar_lattice_sum([0.1, 0.2, 0.3], CUBIC)
    with pytest.raises(ValueError, match="surface must be 'tinfoil' or 'vacuum'"):
        dipolar_lattice_sum([0.1, 0.2, 0.3], CUBIC, surface="periodic")  # type: ignore[arg-type]  # the check
    with pytest.raises(ValueError, match="surface"):
        dipolar_coupling_tensor([[0.0, 0.0, 0.0]], CUBIC)
    with pytest.raises(ValueError, match="surface"):
        dipolar_coupling_tensor([[0.0, 0.0]], TRIANGULAR, surface="tinfoil")


@pytest.mark.parametrize("bad", [[0.1], [0.1, 0.2, 0.3, 0.4], [[0.1, 0.2]], np.nan * np.ones(3)])
def test_wrong_point_shapes_raise(bad):
    with pytest.raises(ValueError, match=r"r must be|finite"):
        dipolar_lattice_sum(bad, CUBIC, surface="vacuum")


def test_3d_lattice_needs_three_component_points():
    with pytest.raises(ValueError, match="three components"):
        dipolar_lattice_sum([0.1, 0.2], CUBIC, surface="vacuum")
    with pytest.raises(ValueError, match="three components"):
        dipolar_coupling_tensor([[0.1, 0.2]], CUBIC, surface="vacuum")


@pytest.mark.parametrize("bad", [np.zeros((0, 3)), np.zeros(3), np.zeros((2, 4))])
def test_wrong_site_shapes_raise(bad):
    with pytest.raises(ValueError, match="sites must be"):
        dipolar_coupling_tensor(bad, TRIANGULAR)


def test_coincident_sites_raise():
    with pytest.raises(ValueError, match="sites 0 and 2 coincide"):
        dipolar_coupling_tensor([[0.0, 0.0], [0.3, 0.1], [0.0, 0.0]], TRIANGULAR)
    # Differing by a lattice vector is also coincident.
    shifted = [[0.2, 0.1], [0.2, 0.1] + TRIANGULAR[0] - 3.0 * TRIANGULAR[1]]
    with pytest.raises(ValueError, match="coincide"):
        dipolar_coupling_tensor(shifted, TRIANGULAR)


@pytest.mark.parametrize("tol", [0.0, -1e-3, 1.0, float("nan"), float("inf")])
def test_invalid_tol_raises(tol):
    with pytest.raises(ValueError, match="tol"):
        dipolar_lattice_sum([0.1, 0.2], TRIANGULAR, tol=tol)


@pytest.mark.parametrize("alpha", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_alpha_raises(alpha):
    with pytest.raises(ValueError, match="alpha"):
        dipolar_lattice_sum([0.1, 0.2], TRIANGULAR, alpha=alpha)


def test_invalid_strength_raises():
    with pytest.raises(ValueError, match="strength"):
        dipolar_coupling_tensor([[0.0, 0.0]], TRIANGULAR, strength=float("nan"))


def test_single_site_tensor_is_half_the_self_sum():
    s = dipolar_coupling_tensor([[0.0, 0.0]], TRIANGULAR, strength=4.0 * math.pi)
    assert s.shape == (1, 1, 3, 3)
    assert s[0, 0, 2, 2] == pytest.approx(EPSTEIN_TRIANGULAR / 2.0, abs=1e-11)
