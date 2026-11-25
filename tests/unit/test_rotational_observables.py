"""Tests for ``RotationalPairCorrelation`` (hand-made paths, no compilation).

References are computed directly: explicit loops over ordered pairs and m-values, using only
the frozen helpers of ``pigs.observables._harmonics``.
"""

import math
import warnings
from typing import Any, cast

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import pigs
from helpers.stats import DEFAULT_ALPHA, assert_mean_close
from pigs.observables._harmonics import clebsch_gordan, harmonic_index, spherical_harmonics

FOUR_PI_32 = (4.0 * math.pi) ** 1.5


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
    ya, yb, yc = (spherical_harmonics(max(l1, l2, l), v) for v in (a, b, c))
    total = 0j
    for m1 in range(-l1, l1 + 1):
        for m2 in range(-l2, l2 + 1):
            m = m1 + m2
            if abs(m) > l:
                continue
            cg = clebsch_gordan(l1, m1, l2, m2, l, m)
            total += (
                cg
                * np.conj(ya[harmonic_index(l1, m1)])
                * np.conj(yb[harmonic_index(l2, m2)])
                * yc[harmonic_index(l, m)]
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


# ---------------------------------------------------------------- construction


def test_channels_l_max_2():
    obs = pigs.RotationalPairCorrelation(2.0)
    assert obs.channels == channel_list(2)
    assert len(obs.channels) == 19
    assert obs.channels[:4] == [(0, 0, 0), (0, 1, 1), (0, 2, 2), (1, 0, 1)]
    assert obs.channels[-1] == (2, 2, 4)


@pytest.mark.parametrize("l_max", [0, 1, 2, 3])
def test_channels_general(l_max):
    """Count = sum over l1, l2 of (2 min(l1, l2) + 1)."""
    obs = pigs.RotationalPairCorrelation(2.0, n_bins=7, l_max=l_max)
    expected = sum(2 * min(a, b) + 1 for a in range(l_max + 1) for b in range(l_max + 1))
    assert len(obs.channels) == expected
    assert obs.channels == channel_list(l_max)
    assert obs.shape == (2, expected, 7)


def test_name_shape_edges():
    obs = pigs.RotationalPairCorrelation(2.0, n_bins=4)
    assert obs.name == "g_rot"
    assert obs.shape == (2, 19, 4)
    np.testing.assert_allclose(obs.bin_edges, [0, 0.5, 1, 1.5, 2])
    obs.bin_edges[:] = 7.0
    np.testing.assert_allclose(obs.bin_edges, [0, 0.5, 1, 1.5, 2])


@pytest.mark.parametrize("r_max", [0.0, -1.0, math.inf, math.nan])
def test_rejects_bad_r_max(r_max):
    with pytest.raises(ValueError, match="r_max"):
        pigs.RotationalPairCorrelation(r_max)


def test_rejects_bad_n_bins_and_l_max():
    with pytest.raises(ValueError, match="n_bins"):
        pigs.RotationalPairCorrelation(1.0, n_bins=0)
    with pytest.raises(ValueError, match="l_max"):
        pigs.RotationalPairCorrelation(1.0, l_max=-1)
    with pytest.raises(TypeError):
        pigs.RotationalPairCorrelation(1.0, n_bins=2.5)  # type: ignore[arg-type]  # deliberately wrong type


def test_bind_checks():
    _, system, grid = make_path()
    do_bind(pigs.RotationalPairCorrelation(1.0), system, grid)
    _, no_translation, grid = make_path(translation=False)
    with pytest.raises(ValueError):
        do_bind(pigs.RotationalPairCorrelation(1.0), no_translation, grid)
    _, no_rotation, grid = make_path(rotation=False)
    with pytest.raises(ValueError):
        do_bind(pigs.RotationalPairCorrelation(1.0), no_rotation, grid)
    _, planar, grid = make_path(ndim=2)
    with pytest.raises(ValueError):
        do_bind(pigs.RotationalPairCorrelation(1.0), planar, grid)
    _, one, grid = make_path(n=1)
    with pytest.raises(ValueError):
        do_bind(pigs.RotationalPairCorrelation(1.0), one, grid)


def test_bind_checks_box():
    _, system, grid = make_path(boundary=pigs.PeriodicBox([10.0, 6.0, 10.0]))
    do_bind(pigs.RotationalPairCorrelation(3.0), system, grid)  # exactly L_min / 2
    with pytest.raises(ValueError, match="r_max"):
        do_bind(pigs.RotationalPairCorrelation(3.1), system, grid)


def test_measure_before_bind_raises():
    path, _, _ = make_path()
    with pytest.raises(RuntimeError, match="before bind"):
        pigs.RotationalPairCorrelation(1.0).measure(path.view())


# ------------------------------------------------------- exact small configurations

X2 = np.array([[0.0, 0.0, 0.0], [0.4, -0.3, 0.5]])  # r = sqrt(0.5), bin 1 of 4 on [0, 2]
U2 = np.array([unit([1.0, 2.0, -0.5]), unit([-0.3, 0.8, 1.0])])


def test_two_particles_open():
    path, _, _ = make_path(n=2)
    set_config(path, X2, U2)
    obs = bound(pigs.RotationalPairCorrelation(2.0, n_bins=4, l_max=2), path)
    got = obs.measure(path.view())
    assert got.shape == (2, 19, 4)
    want = reference(X2, U2, 2.0, 4, 2)
    np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-10)
    assert np.abs(want[:, :, [0, 2, 3]]).max() == 0.0  # only bin 1 is populated
    # an odd l1 + l2 + l channel has a nonzero imaginary part (the test is not vacuous)
    k = obs.channels.index((1, 1, 1))
    assert abs(want[1, k, 1]) > 1e-2
    np.testing.assert_allclose(got[:, k], want[:, k], rtol=1e-10, atol=1e-10)


def test_two_particles_open_other_bin_and_beyond_r_max():
    """Particles moved to r = 1.7 (bin 3) land there; at r >= r_max they are dropped."""
    x = np.zeros((2, 3))
    x[1] = 1.7 * unit([1.0, 0.0, 1.0])
    path, _, _ = make_path(n=2)
    set_config(path, x, U2)
    obs = bound(pigs.RotationalPairCorrelation(2.0, n_bins=4, l_max=1), path)
    got = obs.measure(path.view())
    np.testing.assert_allclose(got, reference(x, U2, 2.0, 4, 1), rtol=1e-10, atol=1e-10)
    assert np.abs(got[:, :, 3]).max() > 0
    assert np.abs(got[:, :, :3]).max() == 0.0
    path.x[:, 1] = 2.5 * unit([1.0, 0.0, 1.0])
    np.testing.assert_array_equal(obs.measure(path.view()), np.zeros_like(got))


def test_three_particles_open():
    rng = np.random.default_rng(11)
    x = rng.normal(scale=0.6, size=(3, 3))
    u = random_unit(rng, 3)
    path, _, _ = make_path(n=3)
    set_config(path, x, u)
    obs = bound(pigs.RotationalPairCorrelation(2.0, n_bins=5, l_max=2), path)
    got = obs.measure(path.view())
    want = reference(x, u, 2.0, 5, 2)
    assert np.count_nonzero(want[0, 0]) >= 2  # pairs spread over several bins
    np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-10)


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
    # the unwrapped distance (4.2+) would be beyond r_max: wrapping really matters
    unwrapped = reference(x, u, 2.5, 5, 2)
    assert np.abs(unwrapped[0, 0]).max() == 0.0


def test_three_particles_periodic():
    rng = np.random.default_rng(5)
    box = np.array([4.0, 4.0, 4.0])
    x = rng.uniform(0.0, 4.0, size=(3, 3))
    u = random_unit(rng, 3)
    path, _, _ = make_path(n=3, boundary=pigs.PeriodicBox(box))
    set_config(path, x, u)
    obs = bound(pigs.RotationalPairCorrelation(2.0, n_bins=4, l_max=2), path)
    got = obs.measure(path.view())
    np.testing.assert_allclose(got, reference(x, u, 2.0, 4, 2, box=box), rtol=1e-10, atol=1e-10)


def test_partly_periodic_uses_open_normalisation():
    """Only some dimensions periodic (a slab): no 1 / V factor, as for PairCorrelation. The
    pair does not wrap, so the result is the open-boundary reference."""
    boundary = pigs.PeriodicBox([5.0, math.inf, math.inf])
    path, _, _ = make_path(n=2, boundary=boundary)
    set_config(path, X2, U2)
    obs = bound(pigs.RotationalPairCorrelation(2.0, n_bins=4, l_max=1), path)
    got = obs.measure(path.view())
    open_ref = reference(X2, U2, 2.0, 4, 1)
    np.testing.assert_allclose(got, open_ref, rtol=1e-10, atol=1e-10)


# ---------------------------------------------------- channel (0, 0, 0) is g(r)


@pytest.mark.parametrize("periodic", [False, True])
def test_channel_000_equals_pair_correlation(periodic):
    rng = np.random.default_rng(3)
    n, n_bins, r_max = 7, 6, 2.0
    boundary = pigs.PeriodicBox(4.5) if periodic else None
    path, _, _ = make_path(n=n, boundary=boundary)
    for _ in range(3):
        x = rng.uniform(0.0, 4.5, size=(n, 3)) if periodic else rng.normal(scale=1.0, size=(n, 3))
        set_config(path, x, random_unit(rng, n))
        got = bound(pigs.RotationalPairCorrelation(r_max, n_bins, l_max=2), path).measure(
            path.view()
        )
        g = bound(pigs.PairCorrelation(r_max, n_bins), path).measure(path.view())
        assert g.sum() > 0
        k = channel_list(2).index((0, 0, 0))
        np.testing.assert_allclose(got[0, k], g, rtol=1e-12, atol=0)
        np.testing.assert_array_equal(got[1, k], np.zeros(n_bins))


# ------------------------------------------------------------- closed forms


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
        direct = FOUR_PI_32 * (phi(*name, a, b, c) + phi(*name, b, a, -c))
        assert direct.imag == pytest.approx(0.0, abs=1e-12)
        assert direct.real == pytest.approx(want, abs=1e-10)  # sanity of the reference
        assert counts[0, k, 1] == pytest.approx(want, abs=1e-10)
        assert counts[1, k, 1] == pytest.approx(0.0, abs=1e-10)
        assert np.abs(counts[:, k, [0, 2, 3]]).max() == 0.0


# -------------------------------------------------------------- rotation invariance


def test_global_rotation_invariance():
    rng = np.random.default_rng(21)
    n = 5
    x = rng.normal(scale=0.8, size=(n, 3))
    u = random_unit(rng, n)
    rot = Rotation.from_rotvec([0.7, -1.1, 0.4])
    path, _, _ = make_path(n=n)
    obs = bound(pigs.RotationalPairCorrelation(2.0, n_bins=4, l_max=2), path)
    set_config(path, x, u)
    before = obs.measure(path.view())
    assert np.abs(before).max() > 0
    set_config(path, rot.apply(x), rot.apply(u))
    after = obs.measure(path.view())
    np.testing.assert_allclose(after, before, rtol=0, atol=1e-12)


# ---------------------------------------------------------------------- ideal gas


def test_ideal_gas_only_000_survives():
    """I.i.d. uniform positions in a periodic cube and uniform orientations: g_000 = 1 in
    every bin, every other channel (real and imaginary part) has mean 0. The samples are
    independent by construction, so the replica-style standard error applies; Holm over
    all 2 * 19 * n_bins components."""
    n, n_configs, n_bins, box = 6, 2000, 3, 4.0
    path, _, _ = make_path(n=n, m=3, boundary=pigs.PeriodicBox(box))
    obs = bound(pigs.RotationalPairCorrelation(2.0, n_bins=n_bins, l_max=2), path)
    rng = np.random.default_rng(20240611)
    samples = np.empty((n_configs, 2, 19, n_bins))
    for k in range(n_configs):
        set_config(path, rng.uniform(0.0, box, size=(n, 3)), random_unit(rng, n))
        samples[k] = obs.measure(path.view())
    expected = np.zeros((2, 19, n_bins))
    expected[0, 0] = 1.0
    assert obs.channels[0] == (0, 0, 0)
    assert_mean_close(samples, expected, DEFAULT_ALPHA, replicas=True, atol=1e-12)


# ------------------------------------------------------------------------- export


def test_export_and_protocol():
    assert "RotationalPairCorrelation" in pigs.__all__
    assert isinstance(pigs.RotationalPairCorrelation(1.0), pigs.Observable)


def test_coincident_particles_use_the_direction_average():
    """Added by the lead (12.2 finding): the default initial configuration puts every
    particle at the origin, where the bond direction is undefined. Such pairs use the
    average of Y_lm(rhat) over directions (delta_l0 Y_00): no warning, g_000 still equals
    PairCorrelation, and every channel with l > 0 vanishes for them."""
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
