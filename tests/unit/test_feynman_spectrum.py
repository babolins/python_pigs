"""Tests for ``pigs.analysis.feynman_spectrum`` and its pairing with the observable.

References are solved here with plain NumPy (``eig(S^-1 F)``), not with the library's
generalised ``eigh``; the expected values are the exact ones of the research brief (section 4d).
"""

import math
from typing import Any, cast

import numpy as np
import pytest

import pigs
import pigs.analysis

FOUR_PI = 4.0 * math.pi
LAM, B = 0.7, 1.3
K1 = 2 * np.pi / 3.0


def l_values(l_max):
    return np.array([l for l in range(l_max + 1) for _ in range(2 * l + 1)])


def exact(s, k, lam=LAM, b=B):
    """Ascending eigenvalues of F x = E S x per shell, by eig(S^-1 F) after Hermitising."""
    s = np.asarray(s, dtype=complex)
    l = l_values(round(math.sqrt(s.shape[-1])) - 1)
    out = []
    for sk, kk in zip(s, k, strict=True):
        f = np.diag((lam * kk**2 + b * l * (l + 1)) / FOUR_PI)
        e = np.linalg.eigvals(np.linalg.solve(0.5 * (sk + sk.conj().T), f))
        out.append(np.sort(np.real(e)))
    return np.array(out)


def ideal(n_shells, l_max=2):
    n_h = (l_max + 1) ** 2
    return np.tile(np.eye(n_h, dtype=complex) / FOUR_PI, (n_shells, 1, 1))


KS = np.array([K1, K1 * math.sqrt(2), K1 * math.sqrt(3)])


def test_ideal_gas_spectrum():
    got = pigs.analysis.feynman_spectrum(ideal(3), KS, LAM, B)
    assert got.shape == (3, 9)
    for shell, k in enumerate(KS):
        expected = np.concatenate(
            [np.full(2 * l + 1, LAM * k**2 + B * l * (l + 1)) for l in range(3)]
        )  # multiplicities 1, 3, 5, already ascending
        np.testing.assert_allclose(got[shell], expected, rtol=1e-12)
    # the brief's numbers for k = 2 pi / 3
    np.testing.assert_allclose(got[0, :1], [3.0705], atol=1e-4)
    np.testing.assert_allclose(got[0, 1:4], [5.6705] * 3, atol=1e-4)
    np.testing.assert_allclose(got[0, 4:], [10.8705] * 5, atol=1e-4)


def test_diagonal_s():
    """S_aa = s_a / (4 pi): E_a = (lam k^2 + B l_a (l_a + 1)) / s_a, ascending."""
    rng = np.random.default_rng(0)
    s_a = rng.uniform(0.5, 2.0, size=(2, 9))
    s = np.stack([np.diag(row) for row in s_a]).astype(complex) / FOUR_PI
    k = KS[:2]
    l = l_values(2)
    expected = np.sort((LAM * k[:, None] ** 2 + B * l * (l + 1)) / s_a, axis=1)
    np.testing.assert_allclose(pigs.analysis.feynman_spectrum(s, k, LAM, B), expected, rtol=1e-12)


def test_coupled_two_by_two_block():
    """Couple a = (0,0) and a = (1,0): S = (1/4pi) [[1, c], [c, 1]] there, others identity.
    (1 - c^2) E^2 - (f0 + f1) E + f0 f1 = 0 with f0 = lam k^2, f1 = lam k^2 + 2B."""
    c = 0.4
    s = ideal(1)
    s[0, 0, 2] = s[0, 2, 0] = c / FOUR_PI  # index 2 is (l, m) = (1, 0)
    f0, f1 = LAM * K1**2, LAM * K1**2 + 2 * B
    roots = np.sort(np.roots([1 - c**2, -(f0 + f1), f0 * f1]).real)
    np.testing.assert_allclose(roots, [2.68442828, 7.72162789], atol=1e-7)  # brief's values
    got = pigs.analysis.feynman_spectrum(s, [K1], LAM, B)[0]
    others = [LAM * K1**2 + B * l * (l + 1) for l in (1, 1, 2, 2, 2, 2, 2)]
    np.testing.assert_allclose(got, np.sort([*roots, *others]), rtol=1e-12)


def test_scaling_and_l_max_zero():
    s = ideal(2) * 1.37
    np.testing.assert_allclose(
        pigs.analysis.feynman_spectrum(s, KS[:2], LAM, B),
        pigs.analysis.feynman_spectrum(ideal(2), KS[:2], LAM, B) / 1.37,
    )
    s0 = np.full((2, 1, 1), 1.37 / FOUR_PI, dtype=complex)  # l_max = 0: S_00 = S(k) / (4 pi)
    got = pigs.analysis.feynman_spectrum(s0, KS[:2], LAM, B)
    assert got.shape == (2, 1)
    np.testing.assert_allclose(got[:, 0], LAM * KS[:2] ** 2 / 1.37, rtol=1e-12)


def test_ascending_and_shape_for_generic_s():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(3, 4, 4)) + 1j * rng.normal(size=(3, 4, 4))
    s = a @ np.conj(np.swapaxes(a, -1, -2)) / FOUR_PI + 0.5 * np.eye(4) / FOUR_PI  # Hermitian PD
    got = pigs.analysis.feynman_spectrum(s, KS, LAM, B)  # l_max = 1
    assert got.shape == (3, 4)
    assert np.all(np.diff(got, axis=1) >= 0)
    np.testing.assert_allclose(got, exact(s, KS), rtol=1e-10)


def test_non_hermitian_by_rounding_is_hermitised():
    rng = np.random.default_rng(2)
    a = rng.normal(size=(1, 4, 4)) + 1j * rng.normal(size=(1, 4, 4))
    s = a @ np.conj(np.swapaxes(a, -1, -2)) / FOUR_PI + np.eye(4) / FOUR_PI
    x = rng.normal(size=(1, 4, 4)) + 1j * rng.normal(size=(1, 4, 4))
    noisy = s + 1e-3 * (x - np.conj(np.swapaxes(x, -1, -2)))  # anti-Hermitian perturbation
    np.testing.assert_allclose(
        pigs.analysis.feynman_spectrum(noisy, [K1], LAM, B),
        pigs.analysis.feynman_spectrum(s, [K1], LAM, B),
        rtol=1e-10,
    )


def test_validation():
    with pytest.raises(ValueError):  # n_h = 8 is not a perfect square
        pigs.analysis.feynman_spectrum(np.tile(np.eye(8, dtype=complex), (1, 1, 1)), [K1], LAM, B)
    with pytest.raises(ValueError):  # s has 2 shells, k has 3
        pigs.analysis.feynman_spectrum(ideal(2), KS, LAM, B)
    with pytest.raises(ValueError):  # s has 3 shells, k has 2
        pigs.analysis.feynman_spectrum(ideal(3), KS[:2], LAM, B)
    with pytest.raises(ValueError):  # not square matrices
        pigs.analysis.feynman_spectrum(np.ones((1, 4, 9), dtype=complex), [K1], LAM, B)
    with pytest.raises(ValueError):  # missing shell axis
        pigs.analysis.feynman_spectrum(np.eye(9, dtype=complex), [K1], LAM, B)


def test_singular_s_raises():
    assert issubclass(np.linalg.LinAlgError, Exception)
    with pytest.raises(np.linalg.LinAlgError):
        pigs.analysis.feynman_spectrum(np.zeros((1, 9, 9), dtype=complex), [K1], LAM, B)
    rank_deficient = ideal(1)
    rank_deficient[0, 4, 4] = 0.0  # one null direction
    with pytest.raises(np.linalg.LinAlgError):
        pigs.analysis.feynman_spectrum(rank_deficient, [K1], LAM, B)


def test_single_configuration_matrix_is_singular():
    """Per k vector S is a rank-1 outer product (N = 1 here), so it cannot be inverted: block
    averages are required."""
    rng = np.random.default_rng(3)
    y = rng.normal(size=9) + 1j * rng.normal(size=9)
    s = np.outer(y.conj(), y)[None]
    with pytest.raises(np.linalg.LinAlgError):
        pigs.analysis.feynman_spectrum(s, [K1], LAM, B)


def test_exports():
    assert "feynman_spectrum" in pigs.analysis.__all__


# ------------------------------------------------------------------ with the observable


def test_end_to_end_ideal_gas_block_mean():
    """Block mean of ``RotationalStructureFactor`` over i.i.d. ideal-gas configurations,
    converted with ``m[0] + 1j * m[1]``, gives E close to the exact ideal-gas spectrum.

    The block mean has relative noise ~ 0.045 / 0.0796 / sqrt(n_configs) ~ 2.3% per element
    (research brief 4a); the eigenvalues of a 3 x 3 m-block move by a few times that. The
    tolerance 20% is a guess, about three times the spread seen in a prototype run (4-6%);
    a wrong stacking or index convention changes the spectrum by far more than the noise
    only when S is not ~ identity, so the exact-spectrum checks above carry the convention.
    """
    n, n_configs, box = 6, 600, 3.0
    system = pigs.System(
        n,
        translation=pigs.Translation(3, 0.5, pigs.PeriodicBox(box)),
        rotation=pigs.LinearRotor(1.0),
    )
    grid = pigs.TimeGrid(1.0, 3)
    path = pigs.Path(grid, system)
    obs = pigs.RotationalStructureFactor(2, l_max=2)
    obs.bind(cast(Any, None), system, grid)
    rng = np.random.default_rng(20240613)
    total = np.zeros(obs.shape)
    for _ in range(n_configs):
        path.x[:] = rng.uniform(0.0, box, (n, 3))
        u = rng.normal(size=(n, 3))
        path.u[:] = u / np.linalg.norm(u, axis=-1, keepdims=True)
        total += obs.measure(path.view())
    mean = total / n_configs
    got = pigs.analysis.feynman_spectrum(mean[0] + 1j * mean[1], obs.k, LAM, B)
    expected = np.sort(LAM * obs.k[:, None] ** 2 + B * l_values(2) * (l_values(2) + 1), axis=1)
    assert got.shape == (2, 9)
    np.testing.assert_allclose(got, expected, rtol=0.2)
