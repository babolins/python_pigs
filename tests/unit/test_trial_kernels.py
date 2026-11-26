"""``log_ratio`` and ``kinetic_local`` of the C++ ``Trial`` over Numba-exported plugins.

The test terms are hand-written ``@njit`` functions with analytic derivatives. The
references are plain Python: they evaluate ``ln Psi = sum_i f + sum_{i<j} w`` (with their
own minimum image) and assemble the gradients and Laplacians of the kinetic sum themselves
from the derivative functions, so a mistake in the kernels' loops, signs or boundary
handling cannot hide in a shared helper. The cross-term test is closed-form. Plugin
mechanics (live parameters, lifetime, one IR guard) close the file.
"""

import gc
import importlib
import math
import re
import weakref
from typing import Any

import numpy as np
import pytest
from numba import njit

from helpers.harness import random_configuration
from pigs.boundary import Boundary, OpenBoundary, PeriodicBox
from pigs.dof import LinearRotor, Translation
from pigs.system import System
from pigs.trial.base import CustomTrial, TrialWavefunction

# ------------------------------------------------------------- the terms under test


@njit(nogil=True)
def _dot(a, b):  # compiled helper
    s = 0.0
    for k in range(a.shape[0]):
        s += a[k] * b[k]
    return s


@njit(nogil=True)
def one_body(x, u, p, species_p, params):  # compiled test kernel
    k, _, c, h, _ = params
    f = -k[species_p] * _dot(x, x) + h[species_p] * _dot(c[: u.shape[0]], u)
    if x.shape[0] > 0:
        f += 0.05 * p * x[0]
    return f


@njit(nogil=True)
def one_body_derivs(x, u, p, species_p, params, grad_x, grad_u):  # compiled test kernel
    k, _, c, h, _ = params
    cu = _dot(c[: u.shape[0]], u)
    for a in range(x.shape[0]):
        grad_x[a] += -2.0 * k[species_p] * x[a]
    if x.shape[0] > 0:
        grad_x[0] += 0.05 * p
    for a in range(u.shape[0]):
        grad_u[a] += h[species_p] * (c[a] - cu * u[a])
    return -2.0 * k[species_p] * x.shape[0], -2.0 * h[species_p] * cu


@njit(nogil=True)
def pair(dr, ui, uj, i, j, species_i, species_j, params):  # compiled test kernel
    _, g, _, _, m = params
    r_sq = _dot(dr, dr)
    a = g[species_i, species_j] * (1.0 + 0.1 * (i + j))
    return a * math.exp(-r_sq) + m[0] * _dot(ui, uj) * math.exp(-0.5 * r_sq)


@njit(nogil=True)
def pair_derivs(
    dr, ui, uj, i, j, species_i, species_j, params, grad_dr, grad_ui, grad_uj
):  # compiled test kernel
    _, g, _, _, m_ = params
    m = m_[0]
    r_sq = _dot(dr, dr)
    a = g[species_i, species_j] * (1.0 + 0.1 * (i + j))
    e1, e2 = math.exp(-r_sq), math.exp(-0.5 * r_sq)
    dot = _dot(ui, uj)
    for k in range(dr.shape[0]):
        grad_dr[k] += -(2.0 * a * e1 + m * dot * e2) * dr[k]
    for k in range(ui.shape[0]):
        grad_ui[k] += m * e2 * (uj[k] - dot * ui[k])
        grad_uj[k] += m * e2 * (ui[k] - dot * uj[k])
    d = dr.shape[0]
    lap_u = -2.0 * m * e2 * dot
    return a * e1 * (4.0 * r_sq - 2.0 * d) + m * dot * e2 * (r_sq - d), lap_u, lap_u


@njit(nogil=True)
def singular_one_body_derivs(x, u, p, species_p, params, grad_x, grad_u):  # compiled test kernel
    """As ``one_body_derivs``, but particle 0 has infinite Laplacians (like 1/r cusps)."""
    lap_x, lap_u = one_body_derivs(x, u, p, species_p, params, grad_x, grad_u)
    if p == 0:
        return -math.inf, -math.inf
    return lap_x, lap_u


def make_params(scale: float = 1.0) -> tuple:
    """Species-dependent ``(k (2,), g (2, 2) symmetric, c (3,), h (2,), m (1,))``."""
    k = scale * np.array([0.6, 1.4])
    g = scale * np.array([[0.7, -0.4], [-0.4, 1.3]])
    c = np.array([0.3, -0.5, 0.8])
    h = scale * np.array([0.5, -0.8])
    return k, g, c, h, np.array([0.9 * scale])


PARAMS = make_params()


# ------------------------------------------------------------ brute-force references


def ln_psi(x, u, species, params, boundary_kind, *, one=True, pair_=True, cutoff=math.inf) -> float:
    """``ln Psi`` summed term by term in plain Python."""
    n = x.shape[0]
    total = 0.0
    for i in range(n):
        if one:
            total += one_body(x[i], u[i], i, species[i], params)
        for j in range(i + 1, n):
            dr = min_image(x[i] - x[j], boundary_kind)
            if pair_ and dr @ dr <= cutoff**2:
                total += pair(dr, u[i], u[j], i, j, species[i], species[j], params)
    return total


def min_image(d, boundary_kind):
    """Own minimum image: periodic dimensions of ``PeriodicBox([4, 5])`` wrap."""
    if boundary_kind != "periodic":
        return d
    box = np.array([4.0, 5.0])
    return d - box * np.round(d / box)


def ref_kinetic(
    x,
    u,
    lam,
    B,
    species,
    params,
    boundary_kind,
    *,
    one=True,
    pair_=True,
    derivs=None,
    cutoff=math.inf,
) -> float:
    """Kinetic sum assembled from gradients and Laplacians as in the spec."""
    d1 = one_body_derivs if derivs is None else derivs
    n, dim = x.shape
    w = u.shape[1]
    gx, gu, lx, lu = np.zeros((n, dim)), np.zeros((n, w)), np.zeros(n), np.zeros(n)
    for i in range(n):
        if one:
            g_x, g_u = np.zeros(dim), np.zeros(w)
            a, b = d1(x[i], u[i], i, species[i], params, g_x, g_u)
            gx[i] += g_x
            gu[i] += g_u
            lx[i] += a
            lu[i] += b
        for j in range(i + 1, n):
            dr = min_image(x[i] - x[j], boundary_kind)
            if pair_ and dr @ dr <= cutoff**2:
                g, gi, gj = np.zeros(dim), np.zeros(w), np.zeros(w)
                a, bi, bj = pair_derivs(
                    dr, u[i], u[j], i, j, species[i], species[j], params, g, gi, gj
                )
                gx[i] += g
                gx[j] -= g
                gu[i] += gi
                gu[j] += gj
                lx[i] += a
                lx[j] += a
                lu[i] += bi
                lu[j] += bj
    total = 0.0
    for i in range(n):
        if lam[i] != 0.0:
            total -= lam[i] * (lx[i] + gx[i] @ gx[i])
        if B[i] != 0.0:
            total -= B[i] * (lu[i] + gu[i] @ gu[i])
    return total


# -------------------------------------------------------------------------- systems

BOUNDARIES: dict[str, Boundary] = {"open": OpenBoundary(), "periodic": PeriodicBox([4.0, 5.0])}
KINDS = ["open", "periodic", "no-rotation", "no-translation"]
VARIANTS = ["one", "pair", "both"]


def boundary_kind(kind: str) -> str:
    return "periodic" if kind in ("periodic", "no-rotation") else "open"


def make_system(kind: str, n: int) -> System:
    """Systems with per-particle ``lam`` and ``B`` and two species."""
    species = np.arange(n) % 2
    lam = 0.4 + 0.3 * np.arange(n)
    rot = 1.0 + 0.5 * np.arange(n)
    bnd = BOUNDARIES[boundary_kind(kind)]
    ndim = 3 if kind == "open" else 2
    if kind in ("open", "periodic"):
        return System(n, Translation(ndim, lam, bnd), LinearRotor(rot), species=species)
    if kind == "no-rotation":
        return System(n, Translation(ndim, lam, bnd), species=species)
    return System(n, rotation=LinearRotor(rot), species=species)


class _Kernels:
    """The C++ ``Trial`` over the Numba-exported plugin of ``trial``."""

    def __init__(self, trial: Any, boundary_kernels: Any) -> None:
        self.trial = trial
        self.plugin = importlib.import_module("pigs._plugins").trial_plugin(trial, boundary_kernels)
        self._t = importlib.import_module("pigs._core").testing.Trial(self.plugin)

    def log_ratio(self, x_end, u_end, p, xp, up, species) -> float:
        return self._t.log_ratio(x_end, u_end, p, xp, up, species)

    def kinetic_local(self, x_end, u_end, lam, B, species) -> float:
        return self._t.kinetic_local(x_end, u_end, lam, B, species)


_BUILT: dict = {}


def built(variant: str, kind: str, cutoff: float = math.inf) -> tuple[TrialWavefunction, _Kernels]:
    """The test trial and its kernels, compiled once per (variant, boundary, cutoff)."""
    key = (variant, boundary_kind(kind), cutoff)
    if key not in _BUILT:
        trial = TrialWavefunction(
            one_body if variant in ("one", "both") else None,
            one_body_derivs if variant in ("one", "both") else None,
            pair if variant in ("pair", "both") else None,
            pair_derivs if variant in ("pair", "both") else None,
            PARAMS,
            cutoff=cutoff,
        )
        boundary = BOUNDARIES[key[1]].build_kernels(3 if key[1] == "open" else 2)
        _BUILT[key] = (trial, _Kernels(trial, boundary))
    return _BUILT[key]


def flags(variant: str) -> dict[str, bool]:
    return {"one": variant in ("one", "both"), "pair_": variant in ("pair", "both")}


def configuration(system: System, seed: int) -> tuple[np.ndarray, np.ndarray]:
    return random_configuration(system, np.random.default_rng(seed))


# distinct paths: both term kinds with rotors, periodic, pair only, one-body only, a missing DOF
CASES = [
    ("open", 4, "both"),
    ("periodic", 4, "both"),
    ("periodic", 2, "pair"),
    ("open", 3, "one"),
    ("no-rotation", 3, "both"),
    ("no-translation", 3, "both"),
    ("open", 1, "both"),
]

# ------------------------------------------------------------------------ log_ratio


@pytest.mark.parametrize(("kind", "n", "variant"), CASES)
def test_log_ratio_matches_brute_force_difference(kind, n, variant):
    """``log_ratio`` equals ``ln Psi(new) - ln Psi(old)`` evaluated term by term in Python,
    for every moved particle (kinds of terms, boundaries, N and absent DOFs as in CASES)."""
    system = make_system(kind, n)
    _, kernels = built(variant, kind)
    species = system.species_array()
    x, u = configuration(system, 1)
    x_new, u_new = configuration(system, 2)
    for p in range(n):
        xp, up = x_new[p].copy(), u_new[p].copy()
        got = kernels.log_ratio(x, u, p, xp, up, species)
        x2, u2 = x.copy(), u.copy()
        x2[p], u2[p] = xp, up
        bk = boundary_kind(kind)
        expected = ln_psi(x2, u2, species, PARAMS, bk, **flags(variant)) - ln_psi(
            x, u, species, PARAMS, bk, **flags(variant)
        )
        assert got == pytest.approx(expected, rel=1e-10, abs=1e-12)


# --------------------------------------------------------------------- kinetic_local


@pytest.mark.parametrize(("kind", "n", "variant"), CASES)
def test_kinetic_local_matches_brute_force_assembly(kind, n, variant):
    """``kinetic_local`` equals ``sum_i -lam_i (L_x + |G_x|^2) - B_i (L_u + |G_u|^2)``
    assembled in Python from the derivative functions, with per-particle ``lam`` and
    ``B``, pair gradients distributed with opposite signs and Laplacians added to both."""
    system = make_system(kind, n)
    _, kernels = built(variant, kind)
    lam, B, species = system.lam_array(), system.B_array(), system.species_array()
    for seed in (6, 7):
        x, u = configuration(system, seed)
        got = kernels.kinetic_local(x, u, lam, B, species)
        expected = ref_kinetic(x, u, lam, B, species, PARAMS, boundary_kind(kind), **flags(variant))
        assert got == pytest.approx(expected, rel=1e-10, abs=1e-12)


def test_zero_lam_and_zero_B_skip_infinite_laplacians():
    """Particle 0 has infinite Laplacians (translation and rotation). With ``lam_0 = B_0 = 0``
    the total is finite and equals the sum over the other contributions (particle 0 still
    feeds the gradients of the others through the pair term); with ``lam_0 > 0`` the
    translational term does blow up, so the finiteness is due to the skip, not to the
    construction."""
    system = make_system("open", 3)
    trial = TrialWavefunction(one_body, singular_one_body_derivs, pair, pair_derivs, PARAMS)
    kernels = _Kernels(trial, OpenBoundary().build_kernels(3))
    species = system.species_array()
    x, u = configuration(system, 9)
    lam, B = np.array([0.0, 0.5, 0.9]), np.array([0.0, 1.0, 2.0])
    got = kernels.kinetic_local(x, u, lam, B, species)
    assert math.isfinite(got)
    expected = ref_kinetic(x, u, lam, B, species, PARAMS, "open")  # finite derivatives
    assert got == pytest.approx(expected, rel=1e-10)
    lam_on = np.array([0.5, 0.5, 0.9])
    assert not math.isfinite(kernels.kinetic_local(x, u, lam_on, B, species))
    B_on = np.array([1.0, 1.0, 2.0])
    assert not math.isfinite(kernels.kinetic_local(x, u, lam, B_on, species))


# ------------------------------------------------------------------- other behaviour


@njit(nogil=True)
def scaled_ratio(x_end, u_end, p, xp, up, species, params, work):  # compiled test kernel
    s = 0.0
    for a in range(xp.shape[0]):
        s += xp[a] * xp[a] - x_end[p, a] * x_end[p, a]
    return params[0][0] * s + params[1][species[p]]


@njit(nogil=True)
def scaled_kinetic(x_end, u_end, lam, B, species, params):  # compiled test kernel
    return params[0][0] * np.sum(x_end) - np.sum(lam) * params[1][0] + np.sum(B * u_end[:, 0])


def test_custom_trial_uses_its_params_and_arguments():
    """A ``CustomTrial`` with a tuple of params: both kernels see the arguments (including
    ``species``, ``lam``, ``B``) and the params,"""
    params = (np.array([0.7]), np.array([0.2, -1.3]))
    trial = CustomTrial(scaled_ratio, scaled_kinetic, params=params)
    kernels = _Kernels(trial, OpenBoundary().build_kernels(3))
    system = make_system("open", 3)
    species, lam, B = system.species_array(), system.lam_array(), system.B_array()
    x, u = configuration(system, 12)
    xp = np.array([0.3, -0.2, 0.5])
    got = kernels.log_ratio(x, u, 1, xp, u[1].copy(), species)
    assert got == pytest.approx(0.7 * (xp @ xp - x[1] @ x[1]) + params[1][species[1]], rel=1e-12)
    want = 0.7 * x.sum() - lam.sum() * 0.2 + (B * u[:, 0]).sum()
    assert kernels.kinetic_local(x, u, lam, B, species) == pytest.approx(want, rel=1e-12)


def test_pair_cutoff_is_applied_to_both_log_ratio_and_kinetic():
    """Pairs beyond the cutoff contribute nothing (some pairs are inside, some beyond)."""
    system = make_system("periodic", 5)
    cutoff = 1.5
    _, kernels = built("both", "periodic", cutoff)
    species, lam, B = system.species_array(), system.lam_array(), system.B_array()
    x, u = configuration(system, 13)
    x_new, u_new = configuration(system, 14)
    r = np.linalg.norm(min_image(x[:, None] - x[None], "periodic"), axis=-1)[np.triu_indices(5, 1)]
    assert r.min() < cutoff < r.max()
    for p in range(5):
        xp, up = x_new[p].copy(), u_new[p].copy()
        x2, u2 = x.copy(), u.copy()
        x2[p], u2[p] = xp, up
        want = ln_psi(x2, u2, species, PARAMS, "periodic", cutoff=cutoff)
        want -= ln_psi(x, u, species, PARAMS, "periodic", cutoff=cutoff)
        assert kernels.log_ratio(x, u, p, xp, up, species) == pytest.approx(want, rel=1e-10)
    want_k = ref_kinetic(x, u, lam, B, species, PARAMS, "periodic", cutoff=cutoff)
    assert kernels.kinetic_local(x, u, lam, B, species) == pytest.approx(want_k, rel=1e-10)


# ------------------------------------------------------------------ plugin mechanics


def test_params_are_read_live_and_plugin_outlives_the_wavefunction():
    """An in-place change of the params is seen by the next call (no rebuild); after the
    wavefunction is deleted the plugin still owns what its tables point to."""
    system = make_system("open", 3)
    species = system.species_array()
    trial = TrialWavefunction(one_body, one_body_derivs, pair, pair_derivs, make_params())
    kernels = _Kernels(trial, OpenBoundary().build_kernels(3))
    x, u = configuration(system, 15)
    x_new, u_new = configuration(system, 16)
    xp, up = x_new[0].copy(), u_new[0].copy()
    x2, u2 = x.copy(), u.copy()
    x2[0], u2[0] = xp, up
    new = make_params(1.7)
    for a, b in zip(trial.params, new, strict=True):
        a[...] = b
    want = ln_psi(x2, u2, species, new, "open") - ln_psi(x, u, species, new, "open")
    assert kernels.log_ratio(x, u, 0, xp, up, species) == pytest.approx(want, rel=1e-10)
    watched = weakref.ref(trial.params[0])
    del trial
    gc.collect()
    assert watched() is not None, "the plugin must hold the param arrays"
    churn = [np.full(8, -7.0) for _ in range(2000)]  # would reuse freed memory
    assert kernels.log_ratio(x, u, 0, xp, up, species) == pytest.approx(want, rel=1e-10)
    assert len(churn) == 2000


@njit(nogil=True)
def mcmillan(dr, ui, uj, i, j, si, sj, params):  # compiled test kernel: -(b^2 / r^2)^2.5
    return -((params[0] ** 2 / _dot(dr, dr)) ** 2.5)


@njit(nogil=True)
def mcmillan_derivs(
    dr, ui, uj, i, j, si, sj, params, grad_dr, grad_ui, grad_uj
):  # compiled test kernel
    b5 = params[0] ** 5
    r_7 = _dot(dr, dr) ** -3.5
    for a in range(dr.shape[0]):
        grad_dr[a] += 5.0 * b5 * r_7 * dr[a]
    return -5.0 * (7.0 - dr.shape[0]) * b5 * r_7, 0.0, 0.0


def test_log_ratio_cfunc_inlines_the_pair_chain_without_reference_counting():
    """In the cfunc's optimised IR the user's dividing pair function is not called and
    there is no NRT_incref."""
    trial = TrialWavefunction(pair=mcmillan, pair_derivs=mcmillan_derivs, params=np.array([1.1]))
    plugin = importlib.import_module("pigs._plugins").trial_plugin(
        trial, OpenBoundary().build_kernels(3)
    )
    ir = plugin.cfuncs["log_ratio"].inspect_llvm()
    calls = re.findall(r'call [^\n]*@"?(_ZN[^\n(]*)\(', ir)
    assert not [c for c in calls if "mcmillan" in c], "pair chain not inlined"
    assert "call void @NRT_incref" not in ir
