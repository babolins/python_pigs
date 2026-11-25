"""Spherical harmonics and Clebsch–Gordan helpers."""

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from scipy.special import eval_legendre

from pigs.observables._harmonics import clebsch_gordan, harmonic_index, spherical_harmonics

L_MAX = 3


def _unit(rng: np.random.Generator, n: int) -> np.ndarray:
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_index_layout():
    pairs = [(l, m) for l in range(L_MAX + 1) for m in range(-l, l + 1)]
    assert [harmonic_index(l, m) for l, m in pairs] == list(range((L_MAX + 1) ** 2))


def test_low_order_closed_forms():
    u = _unit(np.random.default_rng(1), 5)
    y = spherical_harmonics(1, u)
    assert y.shape == (5, 4)
    np.testing.assert_allclose(y[:, 0], 1 / math.sqrt(4 * math.pi))
    np.testing.assert_allclose(y[:, harmonic_index(1, 0)], math.sqrt(3 / (4 * math.pi)) * u[:, 2])
    # Condon–Shortley: Y_11 = -sqrt(3/8pi) (x + iy).
    np.testing.assert_allclose(
        y[:, harmonic_index(1, 1)], -math.sqrt(3 / (8 * math.pi)) * (u[:, 0] + 1j * u[:, 1])
    )


def test_addition_theorem():
    rng = np.random.default_rng(2)
    a, b = _unit(rng, 7), _unit(rng, 7)
    ya, yb = spherical_harmonics(L_MAX, a), spherical_harmonics(L_MAX, b)
    cos = np.sum(a * b, axis=1)
    for l in range(L_MAX + 1):
        s = slice(l * l, (l + 1) ** 2)
        lhs = np.sum(np.conj(ya[:, s]) * yb[:, s], axis=1)
        np.testing.assert_allclose(lhs, (2 * l + 1) / (4 * math.pi) * eval_legendre(l, cos))


@pytest.mark.parametrize(
    ("args", "value"),
    [
        ((1, 1, 1, -1, 0, 0), 1 / math.sqrt(3)),
        ((1, 0, 1, 0, 0, 0), -1 / math.sqrt(3)),
        ((1, 0, 1, 0, 2, 0), math.sqrt(2 / 3)),
        ((1, 1, 1, 0, 1, 1), 1 / math.sqrt(2)),
        ((2, 1, 1, -1, 1, 0), math.sqrt(3 / 10)),
        ((1, 1, 1, 0, 1, 2), 0.0),  # m != m1 + m2
        ((2, 0, 0, 0, 1, 0), 0.0),  # triangle rule
    ],
)
def test_clebsch_gordan_values(args, value):
    assert clebsch_gordan(*args) == pytest.approx(value, abs=1e-14)


def test_clebsch_gordan_orthonormal():
    l1, l2 = 2, 1
    for l in range(abs(l1 - l2), l1 + l2 + 1):
        for lp in range(abs(l1 - l2), l1 + l2 + 1):
            for m in range(-min(l, lp), min(l, lp) + 1):
                s = sum(
                    clebsch_gordan(l1, m1, l2, m - m1, l, m)
                    * clebsch_gordan(l1, m1, l2, m - m1, lp, m)
                    for m1 in range(-l1, l1 + 1)
                )
                assert s == pytest.approx(float(l == lp), abs=1e-13)


def test_coupled_product_is_rotation_invariant():
    """The invariant sum over m of C * Y*_{l1}(a) Y*_{l2}(b) Y_l(c) does not change under
    a global rotation. It fails without the (-1)^m in the standard CG phase."""
    rng = np.random.default_rng(3)
    a, b, c = _unit(rng, 4), _unit(rng, 4), _unit(rng, 4)
    rot = Rotation.random(random_state=4).as_matrix()

    def invariant(a, b, c, l1, l2, l):
        ya, yb, yc = (spherical_harmonics(L_MAX, v) for v in (a, b, c))
        total = np.zeros(len(a), dtype=complex)
        for m1 in range(-l1, l1 + 1):
            for m2 in range(-l2, l2 + 1):
                if abs(m1 + m2) > l:
                    continue
                total += (
                    clebsch_gordan(l1, m1, l2, m2, l, m1 + m2)
                    * np.conj(ya[:, harmonic_index(l1, m1)])
                    * np.conj(yb[:, harmonic_index(l2, m2)])
                    * yc[:, harmonic_index(l, m1 + m2)]
                )
        return total

    for l1 in range(3):
        for l2 in range(3):
            for l in range(abs(l1 - l2), min(l1 + l2, L_MAX) + 1):
                before = invariant(a, b, c, l1, l2, l)
                after = invariant(a @ rot.T, b @ rot.T, c @ rot.T, l1, l2, l)
                np.testing.assert_allclose(after, before, atol=1e-13)
