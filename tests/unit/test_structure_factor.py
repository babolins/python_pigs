"""Tests for ``RotationalStructureFactor`` (hand-made paths, no compilation).

Every reference is an explicit brute-force loop over k vectors, particles and harmonic
indices (``scipy.special.sph_harm_y`` per scalar, ``scipy.spatial.transform.Rotation`` for
the frame), written independently of the vectorised implementation.

Definitions: ``a = (l, m)`` indexes the spherical harmonics, ``R_k`` is a rotation taking
``khat`` to ``z``, and for a reciprocal-lattice vector ``k``
``rho_a(k) = sum_i exp(-i k.x_i) Y_a(R_k u_i)`` and ``S_ab(k) = (1/N) rho_a^* rho_b``.
Elements with ``m_a != m_b`` are zeroed: they depend on the arbitrary rotation of ``R_k``
about ``z`` and vanish for a fluid that is rotation invariant about ``k``. ``S_ab`` is the
mean over all vectors of a shell of equal ``|k|``.
"""

import math
from typing import Any, cast

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from scipy.special import eval_legendre, sph_harm_y

import pigs
from helpers.stats import DEFAULT_ALPHA, assert_mean_close

FOUR_PI = 4.0 * math.pi


def make_path(n=3, m=3, ndim=3, boundary=None, rotation=True, translation=True):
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
    obs.bind(cast(Any, None), system, grid)


def bound(obs, path):
    do_bind(obs, path.system, path.grid)
    return obs


def random_unit(rng, n):
    u = rng.normal(size=(n, 3))
    return u / np.linalg.norm(u, axis=-1, keepdims=True)


def cube_path(box=3.0, n=3, rotation=True):
    return make_path(n=n, boundary=pigs.PeriodicBox(box), rotation=rotation)


def set_config(path, x, u=None):
    path.x[:] = x
    if u is not None:
        path.u[:] = u


# ------------------------------------------------------------------ brute-force reference


def lm_list(l_max):
    return [(l, m) for l in range(l_max + 1) for m in range(-l, l + 1)]


def brute_shells(box, n_shells):
    """Shells by explicit enumeration: list of (n_vectors, 3) arrays of k vectors."""
    box = np.broadcast_to(np.asarray(box, dtype=float), (3,))
    r = n_shells + 1
    vecs = []
    for n1 in range(-r, r + 1):
        for n2 in range(-r, r + 1):
            for n3 in range(-r, r + 1):
                if (n1, n2, n3) != (0, 0, 0):
                    vecs.append(2 * np.pi * np.array([n1, n2, n3]) / box)
    vecs.sort(key=lambda k: float(k @ k))
    groups: list[list[np.ndarray]] = [[vecs[0]]]
    for k in vecs[1:]:
        if float(k @ k) - float(groups[-1][-1] @ groups[-1][-1]) > 1e-8 * float(k @ k):
            groups.append([])
        groups[-1].append(k)
    return [np.array(g) for g in groups[:n_shells]]


def frame_rotation(khat):
    """R_k = R_y(-t) R_z(-p), the SPEC rotation taking khat to z (proper)."""
    t = math.acos(float(np.clip(khat[2], -1.0, 1.0)))
    p = math.atan2(khat[1], khat[0])
    rot = Rotation.from_rotvec([0, -t, 0]) * Rotation.from_rotvec([0, 0, -p])
    np.testing.assert_allclose(rot.apply(khat), [0, 0, 1], atol=1e-12)
    return rot


def y_scalar(l, m, v):
    """Y_lm at the unit vector v (Condon-Shortley), one scalar call."""
    theta = math.acos(float(np.clip(v[2], -1.0, 1.0)))
    return complex(sph_harm_y(l, m, theta, math.atan2(v[1], v[0])))


def brute_vector(x, u, k, l_max):
    """m-projected (n_h, n_h) S(k) of one vector by an explicit double loop."""
    lm = lm_list(l_max)
    n = len(x)
    rot = frame_rotation(k / np.linalg.norm(k))
    ur = rot.apply(u)
    y = [[y_scalar(l, m, ur[i]) for (l, m) in lm] for i in range(n)]
    s = np.zeros((len(lm), len(lm)), dtype=complex)
    for i in range(n):
        for j in range(n):
            phase = np.exp(1j * float(k @ (x[i] - x[j])))
            for a, (_, ma) in enumerate(lm):
                for b, (_, mb) in enumerate(lm):
                    if ma == mb:
                        s[a, b] += phase * np.conj(y[i][a]) * y[j][b]
    return s / n


def brute_shell_average(x, u, shell, l_max):
    return sum(brute_vector(x, u, k, l_max) for k in shell) / len(shell)


def brute_all(x, u, box, n_shells, l_max):
    """Stacked (2, n_shells, n_h, n_h) reference."""
    s = np.array([brute_shell_average(x, u, sh, l_max) for sh in brute_shells(box, n_shells)])
    return np.stack([np.real(s), np.imag(s)])


def as_complex(m):
    return m[0] + 1j * m[1]


# ------------------------------------------------------------------ construction, binding


def test_construction_attributes():
    obs = pigs.RotationalStructureFactor(3, l_max=2)
    assert obs.name == "s_k_rot"
    assert obs.shape == (2, 3, 9, 9)
    assert pigs.RotationalStructureFactor(2).shape == (2, 2, 9, 9)  # default l_max = 2
    assert pigs.RotationalStructureFactor(4, l_max=1).shape == (2, 4, 4, 4)
    assert pigs.RotationalStructureFactor(1, l_max=0).shape == (2, 1, 1, 1)


def test_construction_validation():
    with pytest.raises(ValueError):
        pigs.RotationalStructureFactor(0)
    with pytest.raises(ValueError):
        pigs.RotationalStructureFactor(2, l_max=-1)
    with pytest.raises(TypeError):
        pigs.RotationalStructureFactor(1.5)  # type: ignore[arg-type]  # deliberately wrong type
    with pytest.raises(TypeError):
        pigs.RotationalStructureFactor(2, l_max=1.0)  # type: ignore[arg-type]  # wrong type


def test_cubic_shell_sizes_and_radii():
    path, _, _ = cube_path(box=3.0)
    obs = bound(pigs.RotationalStructureFactor(5, l_max=1), path)
    assert [int(v) for v in obs.n_vectors] == [6, 12, 8, 6, 24]
    expected_k = 2 * np.pi / 3.0 * np.sqrt([1, 2, 3, 4, 5])
    np.testing.assert_allclose(obs.k, expected_k, rtol=1e-10)
    assert obs.k.shape == (5,)


def test_non_cubic_box_shells():
    box = [3.0, 3.7, 4.1]
    path, _, _ = make_path(boundary=pigs.PeriodicBox(box))
    obs = bound(pigs.RotationalStructureFactor(3, l_max=1), path)
    shells = brute_shells(box, 3)
    assert [int(v) for v in obs.n_vectors] == [len(s) for s in shells] == [2, 2, 2]
    np.testing.assert_allclose(obs.k, [np.linalg.norm(s[0]) for s in shells], rtol=1e-10)
    assert np.all(np.diff(obs.k) > 0)


def test_bind_rejects_unsupported_systems():
    def bind(l_max=2, **kw):
        _, system, grid = make_path(**kw)
        do_bind(pigs.RotationalStructureFactor(2, l_max=l_max), system, grid)

    with pytest.raises(ValueError):
        bind(boundary=pigs.OpenBoundary())  # open
    with pytest.raises(ValueError):
        bind(boundary=pigs.PeriodicBox([3.0, 3.0, math.inf]))  # partly periodic
    with pytest.raises(ValueError):
        bind(ndim=2, boundary=pigs.PeriodicBox(3.0))  # 2D
    with pytest.raises(ValueError):
        bind(boundary=pigs.PeriodicBox(3.0), translation=False)  # rotor only: no positions
    with pytest.raises(ValueError):
        bind(boundary=pigs.PeriodicBox(3.0), rotation=False)  # translation only, l_max > 0
    with pytest.raises(ValueError):
        bind(l_max=0, ndim=2, boundary=pigs.PeriodicBox(3.0), rotation=False)
    with pytest.raises(ValueError):
        bind(l_max=0, boundary=pigs.OpenBoundary(), rotation=False)
    bind(boundary=pigs.PeriodicBox(3.0))  # accepted
    bind(l_max=0, boundary=pigs.PeriodicBox(3.0), rotation=False)  # translation-only, l_max = 0
    bind(l_max=0, boundary=pigs.PeriodicBox(3.0))  # rotor with l_max = 0 also fine


def test_measure_before_bind():
    path, _, _ = cube_path()
    with pytest.raises(RuntimeError):
        pigs.RotationalStructureFactor(2).measure(path.view())


# ------------------------------------------------------------------ exact oracles


def test_brute_force_matches_brief_numbers():
    """Sanity of the reference itself (numbers of the research brief, section 4b): all u = z,
    first cubic shell, L = 3, two particles."""
    x = np.array([[0.3, 0.2, 0.1], [1.1, 2.0, 2.5]])
    u = np.tile([0.0, 0.0, 1.0], (2, 1))
    s = brute_shell_average(x, u, brute_shells(3.0, 1)[0], 2)
    expected = [0.063542, 0.043229, 0.104168, 0.043229, 0.054036, 0, 0.209638, 0, 0.054036]
    np.testing.assert_allclose(np.real(np.diag(s)), expected, atol=2e-6)
    k = np.array([0.0, 0.0, 2 * np.pi / 3.0])
    sk = abs(np.exp(-1j * x @ k).sum()) ** 2 / 2
    assert sk == pytest.approx(1.3090169943749468, abs=1e-12)


def test_cubic_shell_matches_brief_numbers():
    x = np.array([[0.3, 0.2, 0.1], [1.1, 2.0, 2.5]])
    u = np.tile([0.0, 0.0, 1.0], (2, 1))
    path, _, _ = cube_path(box=3.0, n=2)
    obs = bound(pigs.RotationalStructureFactor(1, l_max=2), path)
    set_config(path, x, u)
    got = obs.measure(path.view())
    expected = [0.063542, 0.043229, 0.104168, 0.043229, 0.054036, 0, 0.209638, 0, 0.054036]
    np.testing.assert_allclose(np.real(np.diag(as_complex(got[:, 0]))), expected, atol=2e-6)


def test_single_particle():
    """N = 1: S_ab(k) = conj(Y_a(R_k u)) Y_b(R_k u) (m-projected), independent of x."""
    rng = np.random.default_rng(1)
    u = random_unit(rng, 1)
    path, _, _ = cube_path(n=1)
    obs = bound(pigs.RotationalStructureFactor(2, l_max=2), path)
    lm = lm_list(2)
    results = []
    for _ in range(2):
        set_config(path, rng.uniform(0, 3.0, (1, 3)), u)
        results.append(obs.measure(path.view()))
    np.testing.assert_allclose(results[0], results[1], atol=1e-12)
    expected = np.zeros((2, 9, 9), dtype=complex)
    for shell, vecs in enumerate(brute_shells(3.0, 2)):
        s = np.zeros((9, 9), dtype=complex)
        for k in vecs:
            ur = frame_rotation(k / np.linalg.norm(k)).apply(u[0])
            y = [y_scalar(l, m, ur) for (l, m) in lm]
            for a, (_, ma) in enumerate(lm):
                for b, (_, mb) in enumerate(lm):
                    if ma == mb:
                        s[a, b] += np.conj(y[a]) * y[b]
        expected[shell] = s / len(vecs)
    np.testing.assert_allclose(as_complex(results[0]), expected, atol=1e-12)


@pytest.mark.parametrize("l_max", [1, 2])
def test_two_particles_against_double_loop(l_max):
    rng = np.random.default_rng(7 + l_max)
    x = rng.uniform(0, 3.0, (2, 3))
    u = random_unit(rng, 2)
    path, _, _ = cube_path(n=2)
    obs = bound(pigs.RotationalStructureFactor(3, l_max=l_max), path)
    set_config(path, x, u)
    got = obs.measure(path.view())
    assert got.shape == (2, 3, (l_max + 1) ** 2, (l_max + 1) ** 2)
    np.testing.assert_allclose(got, brute_all(x, u, 3.0, 3, l_max), atol=1e-12)


def test_many_particles_non_cubic_box():
    rng = np.random.default_rng(11)
    box = [3.0, 3.7, 4.1]
    x = rng.uniform(0, 1, (4, 3)) * box
    u = random_unit(rng, 4)
    path, _, _ = make_path(n=4, boundary=pigs.PeriodicBox(box))
    obs = bound(pigs.RotationalStructureFactor(3, l_max=2), path)
    set_config(path, x, u)
    np.testing.assert_allclose(obs.measure(path.view()), brute_all(x, u, box, 3, 2), atol=1e-12)


def test_all_orientations_along_z():
    """u = z; non-cubic box with a longest axis z, so shell 1 is {+k, -k}, k = (0, 0, 2 pi/Lz).
    Under R_k for -k the orientation maps to -z, Y_l0(-z) = (-1)^l Y_l0(z), so the odd-parity
    elements cancel: S_ab = delta_{m 0} delta_{m 0} sqrt((2la+1)(2lb+1))/(4 pi) S(k)
    (1 + (-1)^(la+lb))/2, with S(k) = |sum_i exp(-i k z_i)|^2 / N."""
    box = [3.0, 3.5, 4.2]
    x = np.array([[0.3, 0.2, 0.1], [1.1, 2.0, 2.5]])
    path, _, _ = make_path(n=2, boundary=pigs.PeriodicBox(box))
    obs = bound(pigs.RotationalStructureFactor(1, l_max=2), path)
    set_config(path, x, np.tile([0.0, 0.0, 1.0], (2, 1)))
    got = as_complex(obs.measure(path.view()))[0]
    kz = 2 * np.pi / box[2]
    s_k = abs(np.exp(-1j * kz * x[:, 2]).sum()) ** 2 / 2
    expected = np.zeros((9, 9), dtype=complex)
    for la in range(3):
        for lb in range(3):
            a, b = la * la + la, lb * lb + lb  # the m = 0 entries
            parity = (1 + (-1) ** (la + lb)) / 2
            expected[a, b] = math.sqrt((2 * la + 1) * (2 * lb + 1)) / FOUR_PI * s_k * parity
    np.testing.assert_allclose(got, expected, atol=1e-12)


def test_addition_theorem_trace():
    """Frame-free oracle: sum_m S_(lm)(lm) = (2l+1)/(4 pi N) sum_ij e^{ik.(xi-xj)} P_l(ui.uj),
    averaged over the shell."""
    rng = np.random.default_rng(3)
    n = 4
    x = rng.uniform(0, 3.0, (n, 3))
    u = random_unit(rng, n)
    path, _, _ = cube_path(n=n)
    obs = bound(pigs.RotationalStructureFactor(3, l_max=2), path)
    set_config(path, x, u)
    got = as_complex(obs.measure(path.view()))
    for shell, vecs in enumerate(brute_shells(3.0, 3)):
        for l in range(3):
            total = 0.0
            for k in vecs:
                for i in range(n):
                    for j in range(n):
                        total += (
                            np.exp(1j * float(k @ (x[i] - x[j]))) * eval_legendre(l, u[i] @ u[j])
                        ).real
            ref = (2 * l + 1) / (FOUR_PI * n) * total / len(vecs)
            idx = [l * l + l + m for m in range(-l, l + 1)]
            assert np.trace(got[shell][np.ix_(idx, idx)]).real == pytest.approx(ref, abs=1e-11)
            assert np.trace(got[shell][np.ix_(idx, idx)]).imag == pytest.approx(0.0, abs=1e-11)


def random_measurement(n=5, seed=5, n_shells=2, l_max=2, box=3.0):
    rng = np.random.default_rng(seed)
    path, _, _ = cube_path(box=box, n=n)
    obs = bound(pigs.RotationalStructureFactor(n_shells, l_max=l_max), path)
    set_config(path, rng.uniform(0, box, (n, 3)), random_unit(rng, n))
    return obs, path, obs.measure(path.view())


def test_m_projection_is_exact_zero():
    _, _, got = random_measurement()
    lm = lm_list(2)
    mismatch = np.array([[ma != mb for (_, mb) in lm] for (_, ma) in lm])
    assert np.all(got[:, :, mismatch] == 0.0)
    assert np.abs(got[:, :, ~mismatch]).max() > 0.0  # not trivially zero


def test_hermitian():
    _, _, got = random_measurement()
    s = as_complex(got)
    np.testing.assert_allclose(s, np.conj(np.swapaxes(s, -1, -2)), atol=1e-13)
    assert np.abs(got[1][:, np.arange(9), np.arange(9)]).max() < 1e-13


def test_positive_semidefinite_per_m_block():
    _, _, got = random_measurement(n=6, seed=9, n_shells=3)
    s = as_complex(got)
    lm = lm_list(2)
    for shell in s:
        assert np.linalg.eigvalsh(shell).min() > -1e-12
        for m in range(-2, 3):
            idx = [a for a, (_, mm) in enumerate(lm) if mm == m]
            assert np.linalg.eigvalsh(shell[np.ix_(idx, idx)]).min() > -1e-12


# ------------------------------------------------------------------ invariances


def test_translation_invariance():
    obs, path, before = random_measurement(n=4, seed=2)
    x = path.x[path.grid.center_slice].copy()
    u = path.u[path.grid.center_slice].copy()
    set_config(path, x + np.array([0.37, -1.9, 5.21]), u)
    np.testing.assert_allclose(obs.measure(path.view()), before, atol=1e-12)


def test_proper_cubic_rotation_invariance():
    """All 24 proper rotations of the cube (x -> g x mod L, u -> g u) map every shell to
    itself and leave the m-diagonal elements gauge-free. Improper ones are not tested: for a
    single configuration inversion sends m -> -m."""
    obs, path, before = random_measurement(n=3, seed=4, n_shells=2)
    x = path.x[path.grid.center_slice].copy()
    u = path.u[path.grid.center_slice].copy()
    group = Rotation.create_group("O")
    assert len(group) == 24
    for g in group.as_matrix():
        set_config(path, (x @ g.T) % 3.0, u @ g.T)
        np.testing.assert_allclose(obs.measure(path.view()), before, atol=1e-11)


# ------------------------------------------------------------------ l_max = 0


def test_l_max_zero_is_scalar_structure_factor():
    """S_00 = S(k) / (4 pi) with S(k) = (1/N) |sum_i exp(-i k.x_i)|^2 averaged over the shell,
    for a translation-only system and for a rotor system (orientations are irrelevant)."""
    rng = np.random.default_rng(8)
    n, box = 5, 3.0
    x = rng.uniform(0, box, (n, 3))
    expected = np.array(
        [
            np.mean([abs(np.exp(-1j * x @ k).sum()) ** 2 / n for k in vecs]) / FOUR_PI
            for vecs in brute_shells(box, 3)
        ]
    )
    for rotation in (False, True):
        path, _, _ = cube_path(box=box, n=n, rotation=rotation)
        obs = bound(pigs.RotationalStructureFactor(3, l_max=0), path)
        set_config(path, x, random_unit(rng, n) if rotation else None)
        got = obs.measure(path.view())
        assert got.shape == (2, 3, 1, 1)
        np.testing.assert_allclose(got[0, :, 0, 0], expected, atol=1e-12)
        np.testing.assert_allclose(got[1], 0.0, atol=1e-12)


# ------------------------------------------------------------------ ideal gas


def test_ideal_gas_mean_is_identity_over_four_pi():
    """I.i.d. uniform positions and orientations: E[S_ab] = delta_ab / (4 pi) for every shell
    (independent of N and k). Vectors within a shell are correlated, but every configuration
    is an independent draw, so the replica standard error over configurations applies; Holm
    over all 2 * 2 * 81 components (the exactly-zero m-mismatched elements and the diagonal
    imaginary parts are compared exactly via atol)."""
    n, n_configs, box = 6, 600, 3.0
    path, _, _ = cube_path(box=box, n=n)
    obs = bound(pigs.RotationalStructureFactor(2, l_max=2), path)
    rng = np.random.default_rng(20240612)
    samples = np.empty((n_configs, *obs.shape))
    for c in range(n_configs):
        set_config(path, rng.uniform(0.0, box, (n, 3)), random_unit(rng, n))
        samples[c] = obs.measure(path.view())
    expected = np.zeros(obs.shape)
    expected[0] = np.eye(9) / FOUR_PI
    assert_mean_close(samples, expected, DEFAULT_ALPHA, replicas=True, atol=1e-12)


# ------------------------------------------------------------------ export


def test_export_and_protocol():
    assert "RotationalStructureFactor" in pigs.__all__
    assert isinstance(pigs.RotationalStructureFactor(2), pigs.Observable)
