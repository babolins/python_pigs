"""``RotationalPairCorrelation`` and ``RotationalStructureFactor`` on hand-made paths.

The pair correlation is compared with an independent direct sum over ordered pairs and
m-values (using ``scipy.special.sph_harm_y`` and Racah's Clebsch-Gordan formula written
directly in this test) and closed forms. The structure factor is compared with an explicit
loop over k vectors, particles and harmonic indices (``scipy.special.sph_harm_y`` per scalar,
``scipy.spatial.transform.Rotation`` for the frame), written independently of the vectorised
implementation.

Structure-factor definitions: ``a = (l, m)`` indexes the spherical harmonics, ``R_k`` is a rotation
taking ``khat`` to ``z``, and for a reciprocal-lattice vector ``k``
``rho_a(k) = sum_i exp(-i k.x_i) Y_a(R_k u_i)`` and ``S_ab(k) = (1/N) rho_a^* rho_b``. Elements
with ``m_a != m_b`` are zeroed (they depend on the arbitrary rotation of ``R_k`` about ``z``);
``S_ab`` is the mean over all vectors of a shell of equal ``|k|``.
"""

import math
import warnings
from typing import Any, cast

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from scipy.special import eval_legendre, sph_harm_y

import pigs

FOUR_PI_32 = (4.0 * math.pi) ** 1.5


def _ref_cg(l1: int, m1: int, l2: int, m2: int, l: int, m: int) -> float:
    """Independent Clebsch-Gordan coefficient (Racah's formula, Condon-Shortley phase)."""
    if m != m1 + m2 or not abs(l1 - l2) <= l <= l1 + l2:
        return 0.0
    if abs(m1) > l1 or abs(m2) > l2 or abs(m) > l:
        return 0.0
    f = math.factorial
    pre = (
        (2 * l + 1)
        * f(l + l1 - l2)
        * f(l - l1 + l2)
        * f(l1 + l2 - l)
        / f(l1 + l2 + l + 1)
        * f(l + m)
        * f(l - m)
        * f(l1 - m1)
        * f(l1 + m1)
        * f(l2 - m2)
        * f(l2 + m2)
    )
    total = 0.0
    for k in range(l1 + l2 - l + 1):
        args = (l1 + l2 - l - k, l1 - m1 - k, l2 + m2 - k, l - l2 + m1 + k, l - l1 - m2 + k)
        if min(args) < 0:
            continue
        denom = f(k)
        for a in args:
            denom *= f(a)
        total += ((-1) ** k) / denom
    return math.sqrt(pre) * total


def make_path(n=3, m=5, ndim=3, boundary=None, rotation=True, translation=True):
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


def unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def random_unit(rng, n):
    u = rng.normal(size=(n, 3))
    return u / np.linalg.norm(u, axis=-1, keepdims=True)


def set_config(path, x, u):
    """Write positions and orientations into every slice (the centre one is measured)."""
    path.x[:] = x
    path.u[:] = u


def channel_list(l_max):
    return [
        (l1, l2, l)
        for l1 in range(l_max + 1)
        for l2 in range(l_max + 1)
        for l in range(abs(l1 - l2), l1 + l2 + 1)
    ]


def phi(l1, l2, l, a, b, c):
    """Direct double sum over m1, m2 (m = m1 + m2 fixed by the Clebsch-Gordan coefficient)."""
    total = 0j
    for m1 in range(-l1, l1 + 1):
        for m2 in range(-l2, l2 + 1):
            m = m1 + m2
            if abs(m) > l:
                continue
            cg = _ref_cg(l1, m1, l2, m2, l, m)
            total += (
                cg * np.conj(y_scalar(l1, m1, a)) * np.conj(y_scalar(l2, m2, b)) * y_scalar(l, m, c)
            )
    return total


def reference(x, u, r_max, n_bins, l_max, box=None):
    """Direct sum over ordered pairs, shape (2, n_channels, n_bins), normalised."""
    n = len(x)
    edges = np.linspace(0.0, r_max, n_bins + 1)
    ball = 4.0 / 3.0 * math.pi * edges**3
    shell = ball[1:] - ball[:-1]
    channels = channel_list(l_max)
    acc = np.zeros((len(channels), n_bins), dtype=complex)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            d = np.array(x[i], dtype=float) - np.array(x[j], dtype=float)
            if box is not None:
                d = d - np.asarray(box) * np.round(d / np.asarray(box))
            r = np.linalg.norm(d)
            if r >= r_max:
                continue
            b = min(int(np.searchsorted(edges, r, side="right")) - 1, n_bins - 1)
            for k, (l1, l2, l) in enumerate(channels):
                acc[k, b] += FOUR_PI_32 * phi(l1, l2, l, u[i], u[j], d / r)
    norm = n * (n - 1) * shell
    if box is not None:
        norm = norm / np.prod(box)
    acc = acc / norm
    return np.stack([acc.real, acc.imag])


def test_channels_construction_and_bind_checks():
    obs = pigs.RotationalPairCorrelation(2.0, n_bins=7, l_max=2)
    assert obs.channels == channel_list(2) and obs.shape == (2, 19, 7)
    bad: dict[str, Any]
    for bad in ({"r_max": math.nan}, {"n_bins": 0}, {"l_max": -1}):
        with pytest.raises(ValueError, match=next(iter(bad))):
            pigs.RotationalPairCorrelation(**{"r_max": 1.0, **bad})
    kwargs: dict[str, Any]
    for kwargs in ({"translation": False}, {"rotation": False}, {"ndim": 2}, {"n": 1}):
        _, system, grid = make_path(**kwargs)
        with pytest.raises(ValueError):
            do_bind(pigs.RotationalPairCorrelation(1.0), system, grid)
    _, system, grid = make_path(boundary=pigs.PeriodicBox([10.0, 6.0, 10.0]))
    do_bind(pigs.RotationalPairCorrelation(3.0), system, grid)  # exactly L_min / 2
    with pytest.raises(ValueError, match="r_max"):
        do_bind(pigs.RotationalPairCorrelation(3.1), system, grid)


U2 = np.array([unit([1.0, 2.0, -0.5]), unit([-0.3, 0.8, 1.0])])


def test_two_particles_periodic_minimum_image():
    """x differs by 4.2 along x in a box of 5: the minimum image is -0.8, not 4.2; the
    normalisation has the extra factor 1 / V."""
    box = np.array([5.0, 6.0, 7.0])
    x = np.array([[0.2, 3.0, 3.5], [4.4, 3.5, 2.9]])
    u = U2
    path, _, _ = make_path(n=2, boundary=pigs.PeriodicBox(box))
    set_config(path, x, u)
    obs = bound(pigs.RotationalPairCorrelation(2.5, n_bins=5, l_max=2), path)
    got = obs.measure(path.view())
    want = reference(x, u, 2.5, 5, 2, box=box)
    assert np.abs(want[0, 0]).max() > 0
    np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-10)
    assert np.abs(reference(x, u, 2.5, 5, 2)[0, 0]).max() == 0.0  # unwrapped: beyond r_max


def test_closed_forms_single_pair():
    """One pair in one bin; both ordered pairs (i, j) and (j, i) contribute. Phi_000 = 1,
    Phi_110 = -sqrt(3) a.b, Phi_101 = 3 a.c, Phi_112 = sqrt(15/2) (3 (a.c)(b.c) - a.b),
    each times (4 pi)^(3/2); checked against the direct sum as well."""
    n_bins, r_max = 4, 2.0
    d = 0.9 * unit([0.3, -0.5, 0.8])
    x = np.array([[0.1, 0.2, -0.3], [0.1, 0.2, -0.3]]) + np.array([d, -d]) / 2
    a, b = U2
    c = unit(x[0] - x[1])  # rhat of ordered pair (0, 1)
    channels = channel_list(2)
    shell = 4.0 / 3.0 * math.pi * (0.5**3 * (2**3 - 1**3))  # bin 1: [0.5, 1.0]
    path, _, _ = make_path(n=2)
    set_config(path, x, U2)
    got = bound(pigs.RotationalPairCorrelation(r_max, n_bins, l_max=2), path).measure(path.view())
    counts = got * 2 * 1 * shell  # undo the normalisation: sum over the two ordered pairs

    def closed(name, u1, u2, rhat):
        p, q, s = u1, u2, rhat
        return {
            (0, 0, 0): 1.0,
            (1, 1, 0): -math.sqrt(3) * p @ q,
            (1, 0, 1): 3 * p @ s,
            (1, 1, 2): math.sqrt(7.5) * (3 * (p @ s) * (q @ s) - p @ q),
        }[name]

    for name in [(0, 0, 0), (1, 1, 0), (1, 0, 1), (1, 1, 2)]:
        k = channels.index(name)
        want = closed(name, a, b, c) + closed(name, b, a, -c)  # closed forms include the factor
        assert counts[0, k, 1] == pytest.approx(want, abs=1e-10)
        assert counts[1, k, 1] == pytest.approx(0.0, abs=1e-10)
        assert np.abs(counts[:, k, [0, 2, 3]]).max() == 0.0


def test_coincident_particles_use_the_direction_average():
    """Particles at the origin (the default initial path) have no bond direction: such pairs
    use the direction average (delta_l0 Y_00), without a warning; g_000 equals PairCorrelation."""
    path, _, _ = make_path(n=2, m=3, boundary=pigs.OpenBoundary())
    set_config(path, np.zeros((2, 3)), random_unit(np.random.default_rng(5), 2))
    obs = bound(pigs.RotationalPairCorrelation(1.0, n_bins=4, l_max=2), path)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = obs.measure(path.view())
    g = bound(pigs.PairCorrelation(1.0, n_bins=4), path).measure(path.view())
    np.testing.assert_allclose(got[0, 0], g, rtol=1e-12)
    for k, (_, _, l) in enumerate(obs.channels):
        if l > 0:
            np.testing.assert_array_equal(got[:, k], 0.0)
    assert np.any(got[0, 1:, 0] != 0.0)  # the l = 0 channels with l1 = l2 > 0 survive


def test_three_particles_and_exact_rmax_boundary():
    """With N = 3 (normalisation N*(N-1) = 6, unlike N = 2 where N*(N-1) == N/(N-1)) and a pair
    sitting exactly at r == r_max (included in the last bin), measure matches the direct sum."""
    rng = np.random.default_rng(19)
    x = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])  # pair (0, 2) at r = 2.0
    u = random_unit(rng, 3)
    path, _, _ = make_path(n=3)
    set_config(path, x, u)
    obs = bound(pigs.RotationalPairCorrelation(2.0, n_bins=4, l_max=1), path)
    got = obs.measure(path.view())
    # Verify g_000 matches PairCorrelation (which includes r == r_max in the last bin)
    g_scalar = bound(pigs.PairCorrelation(2.0, n_bins=4), path).measure(path.view())
    np.testing.assert_allclose(got[0, 0], g_scalar, rtol=1e-12)
    assert got[0, 0, -1] > 0.0  # r == r_max lands in the closed last bin
    # For bins strictly inside r_max, match the direct sum across all channels
    want = reference(x, u, 2.0, 4, 1)
    np.testing.assert_allclose(got[:, :, :-1], want[:, :, :-1], rtol=1e-10, atol=1e-10)


# ---------------------------------------------------------------- structure factor

FOUR_PI = 4.0 * math.pi


def cube_path(box=3.0, n=3, rotation=True):
    return make_path(n=n, boundary=pigs.PeriodicBox(box), rotation=rotation)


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


def test_construction_and_shell_sizes():
    assert pigs.RotationalStructureFactor(3, l_max=2).shape == (2, 3, 9, 9)
    with pytest.raises(ValueError):
        pigs.RotationalStructureFactor(0)

    path, _, _ = cube_path(box=3.0)
    obs = bound(pigs.RotationalStructureFactor(5, l_max=1), path)
    assert [int(v) for v in obs.n_vectors] == [6, 12, 8, 6, 24]
    np.testing.assert_allclose(obs.k, 2 * np.pi / 3.0 * np.sqrt([1, 2, 3, 4, 5]), rtol=1e-10)


def test_bind_rejects_unsupported_systems():
    def bind(l_max: int = 2, **kw: Any):
        _, system, grid = make_path(**kw)
        do_bind(pigs.RotationalStructureFactor(2, l_max=l_max), system, grid)

    cube = pigs.PeriodicBox(3.0)
    kw: dict[str, Any]
    for kw in (
        {"boundary": pigs.OpenBoundary()},
        {"boundary": pigs.PeriodicBox([3.0, 3.0, math.inf])},  # partly periodic
        {"ndim": 2, "boundary": cube},
        {"boundary": cube, "translation": False},
        {"boundary": cube, "rotation": False},  # translation only, l_max = 2
        {"l_max": 1, "boundary": cube, "rotation": False},  # translation only, l_max = 1
    ):
        with pytest.raises(ValueError):
            bind(**kw)
    bind(boundary=cube)
    bind(l_max=0, boundary=cube, rotation=False)  # translation-only is fine at l_max = 0


@pytest.mark.parametrize("rotation", [False, True], ids=["translation_only", "with_rotors"])
def test_structure_factor_l_max_zero_matches_ordinary_sk(rotation: bool):
    """At l_max = 0, S_00(k) = (1 / 4 pi N) <|sum_i exp(-i k.x_i)|^2> averaged over each shell,
    with zero imaginary part, working both with and without a rotational DOF."""
    rng = np.random.default_rng(29)
    box = 3.5
    n = 5
    x = rng.uniform(0.0, box, size=(n, 3))
    path, _, _ = cube_path(box=box, n=n, rotation=rotation)
    path.x[:] = x
    if rotation:
        path.u[:] = random_unit(rng, n)
    obs = bound(pigs.RotationalStructureFactor(3, l_max=0), path)
    got = obs.measure(path.view())
    assert got.shape == (2, 3, 1, 1)
    expected = np.zeros((2, 3, 1, 1))
    for s_idx, vecs in enumerate(brute_shells(box, 3)):
        vals = [abs(np.sum(np.exp(-1j * (x @ k)))) ** 2 / (FOUR_PI * n) for k in vecs]
        expected[0, s_idx, 0, 0] = float(np.mean(vals))
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-13)


def test_many_particles_non_cubic_box_against_double_loop():
    rng = np.random.default_rng(11)
    box = [3.0, 3.7, 4.1]  # non-cubic: shells are built from the reciprocal lattice
    x = rng.uniform(0, 1, (4, 3)) * box
    u = random_unit(rng, 4)
    path, _, _ = make_path(n=4, boundary=pigs.PeriodicBox(box))
    obs = bound(pigs.RotationalStructureFactor(3, l_max=2), path)
    set_config(path, x, u)
    np.testing.assert_allclose(obs.measure(path.view()), brute_all(x, u, box, 3, 2), atol=1e-12)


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


def test_m_projection_hermitian_and_positive_semidefinite():
    _, _, got = random_measurement(n=6, seed=9, n_shells=3)
    lm = lm_list(2)
    mismatch = np.array([[ma != mb for (_, mb) in lm] for (_, ma) in lm])
    assert np.all(got[:, :, mismatch] == 0.0)
    assert np.abs(got[:, :, ~mismatch]).max() > 0.0  # not trivially zero
    s = as_complex(got)
    np.testing.assert_allclose(s, np.conj(np.swapaxes(s, -1, -2)), atol=1e-13)
    for shell in s:
        assert np.linalg.eigvalsh(shell).min() > -1e-12
        for m in range(-2, 3):
            idx = [a for a, (_, mm) in enumerate(lm) if mm == m]
            assert np.linalg.eigvalsh(shell[np.ix_(idx, idx)]).min() > -1e-12


def test_translation_and_proper_cubic_rotation_invariance():
    """Translations, and the 24 proper rotations of the cube (x -> g x mod L, u -> g u), leave
    the shell averages unchanged."""
    obs, path, before = random_measurement(n=3, seed=4, n_shells=2)
    x = path.x[path.grid.center_slice].copy()
    u = path.u[path.grid.center_slice].copy()
    set_config(path, x + np.array([0.37, -1.9, 5.21]), u)
    np.testing.assert_allclose(obs.measure(path.view()), before, atol=1e-12)
    group = Rotation.create_group("O")
    assert len(group) == 24
    for g in group.as_matrix():
        set_config(path, (x @ g.T) % 3.0, u @ g.T)
        np.testing.assert_allclose(obs.measure(path.view()), before, atol=1e-11)
