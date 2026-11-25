"""Tests for pigs.trial.kernels: ``log_ratio`` and ``kinetic_local`` built from Jastrow terms.

The test terms are hand-written ``@njit`` functions with analytic derivatives. The
references are plain Python: they evaluate ``ln Psi = sum_i f + sum_{i<j} w`` (with their
own minimum image) and assemble the gradients and Laplacians of the kinetic sum themselves
from the derivative functions, so a mistake in the kernels' loops, signs or boundary
handling cannot hide in a shared helper. The cross-term test is closed-form.

Every behaviour test runs on two backends: "numba" (``make_trial_kernels``) and "cpp" (the
C++ ``Trial`` fed by the Numba-exported plugin). Binding API under test (phase B2, team T)::

    plugin = pigs._plugins.trial_plugin(trial, boundary_kernels)   # keeps cfuncs/params alive
    t = pigs._core.testing.Trial(plugin)
    t.log_ratio(x_end, u_end, p, xp, up, species) -> float
    t.kinetic_local(x_end, u_end, lam, B, species) -> float

i.e. the TrialKernels signatures without ``params`` (read live from the plugin) and ``work``
(internal). Arrays are C-contiguous float64 (``species`` int64); ``p`` is an int.
``_Kernels`` below adapts both backends to this one signature.
"""

import importlib
import math
from typing import Any

import numpy as np
import pytest
from numba import njit

from helpers.harness import no_new_compilation, random_configuration
from pigs.boundary import Boundary, OpenBoundary, PeriodicBox
from pigs.dof import LinearRotor, Translation
from pigs.system import System
from pigs.trial.base import ConstantTrial, CustomTrial, TrialWavefunction
from pigs.trial.kernels import make_trial_kernels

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


def ln_psi(x, u, species, params, boundary_kind, *, one=True, pair_=True) -> float:
    """``ln Psi`` summed term by term in plain Python."""
    n = x.shape[0]
    total = 0.0
    for i in range(n):
        if one:
            total += one_body(x[i], u[i], i, species[i], params)
        for j in range(i + 1, n):
            if pair_:
                dr = min_image(x[i] - x[j], boundary_kind)
                total += pair(dr, u[i], u[j], i, j, species[i], species[j], params)
    return total


def min_image(d, boundary_kind):
    """Own minimum image: periodic dimensions of ``PeriodicBox([4, 5])`` wrap."""
    if boundary_kind != "periodic":
        return d
    box = np.array([4.0, 5.0])
    return d - box * np.round(d / box)


def ref_kinetic(
    x, u, lam, B, species, params, boundary_kind, *, one=True, pair_=True, derivs=None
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
            if pair_:
                dr = min_image(x[i] - x[j], boundary_kind)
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


BACKENDS = ["numba", "cpp"]


class _Kernels:
    """One call signature for both backends (see the module docstring)."""

    def __init__(self, backend: str, trial: Any, boundary_kernels: Any) -> None:
        self.trial = trial
        self.backend = backend
        if backend == "numba":
            self._k = make_trial_kernels(trial, boundary_kernels)
        else:
            plugin = importlib.import_module("pigs._plugins").trial_plugin(trial, boundary_kernels)
            self._plugin = plugin  # the C++ object borrows the plugin's table
            self._t = importlib.import_module("pigs._core").testing.Trial(plugin)

    def log_ratio(self, x_end, u_end, p, xp, up, species) -> float:
        if self.backend == "cpp":
            return self._t.log_ratio(x_end, u_end, p, xp, up, species)
        work = np.empty(x_end.shape[1])
        return self._k.log_ratio(x_end, u_end, p, xp, up, species, self.trial.params, work)

    def kinetic_local(self, x_end, u_end, lam, B, species) -> float:
        if self.backend == "cpp":
            return self._t.kinetic_local(x_end, u_end, lam, B, species)
        return self._k.kinetic_local(x_end, u_end, lam, B, species, self.trial.params)


_BUILT: dict = {}


def built(variant: str, kind: str, backend: str) -> tuple[TrialWavefunction, _Kernels]:
    """The test trial and its kernels, compiled once per (variant, boundary, backend)."""
    key = (variant, boundary_kind(kind), backend)
    if key not in _BUILT:
        trial = TrialWavefunction(
            one_body if variant in ("one", "both") else None,
            one_body_derivs if variant in ("one", "both") else None,
            pair if variant in ("pair", "both") else None,
            pair_derivs if variant in ("pair", "both") else None,
            PARAMS,
        )
        boundary = BOUNDARIES[key[1]].build_kernels(3 if key[1] == "open" else 2)
        _BUILT[key] = (trial, _Kernels(backend, trial, boundary))
    return _BUILT[key]


def flags(variant: str) -> dict[str, bool]:
    return {"one": variant in ("one", "both"), "pair_": variant in ("pair", "both")}


def configuration(system: System, seed: int) -> tuple[np.ndarray, np.ndarray]:
    return random_configuration(system, np.random.default_rng(seed))


CASES = [
    pytest.param(backend, kind, n, variant, id=f"{backend}-{kind}-N{n}-{variant}")
    for backend in BACKENDS
    for kind in KINDS
    for n in (1, 2, 4)
    for variant in VARIANTS
]

# ------------------------------------------------------------------------ log_ratio


@pytest.mark.parametrize(("backend", "kind", "n", "variant"), CASES)
def test_log_ratio_matches_brute_force_difference(backend, kind, n, variant):
    """``log_ratio`` equals ``ln Psi(new) - ln Psi(old)`` evaluated term by term in Python,
    for every moved particle, with one-body only, pair only and both, open and periodic
    boundaries, species-dependent params, N = 1, 2, 4 and absent DOFs."""
    system = make_system(kind, n)
    _, kernels = built(variant, kind, backend)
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


@pytest.mark.parametrize("backend", BACKENDS)
def test_log_ratio_leaves_inputs_unchanged(backend):
    """``log_ratio`` writes nothing but ``work``: every other argument is unchanged."""
    system = make_system("periodic", 3)
    _, kernels = built("both", "periodic", backend)
    species = system.species_array()
    x, u = configuration(system, 3)
    x_new, u_new = configuration(system, 4)
    xp, up = x_new[1].copy(), u_new[1].copy()
    before = [a.copy() for a in (x, u, xp, up, species)]
    params_before = [a.copy() for a in PARAMS[:4]]
    kernels.log_ratio(x, u, 1, xp, up, species)
    for a, b in zip((x, u, xp, up, species), before, strict=True):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(PARAMS[:4], params_before, strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("backend", BACKENDS)
def test_pair_across_box_edge_uses_minimum_image(backend):
    """On a periodic line of length 4, particles at 0.1 and 3.9 are 0.2 apart: moving
    particle 0 to 0.3 changes the pair separation from 0.2 to 0.4 (not from 3.8 to 3.6)."""
    box = PeriodicBox(4.0)
    trial = TrialWavefunction(None, None, pair, pair_derivs, PARAMS)
    kernels = _Kernels(backend, trial, box.build_kernels(1))
    x, u = np.array([[0.1], [3.9]]), np.empty((2, 0))
    species = np.array([0, 1])
    got = kernels.log_ratio(x, u, 0, np.array([0.3]), np.empty(0), species)
    # Particle 0 sits at x_0 - x_1 = +0.2 (image of -3.8) before and 0.4 after the move.
    e = np.empty(0)
    expected = pair(np.array([0.4]), e, e, 0, 1, 0, 1, PARAMS) - pair(
        np.array([0.2]), e, e, 0, 1, 0, 1, PARAMS
    )
    assert got == pytest.approx(expected, rel=1e-12)
    naive = pair(np.array([-3.6]), e, e, 0, 1, 0, 1, PARAMS) - pair(
        np.array([-3.8]), e, e, 0, 1, 0, 1, PARAMS
    )
    assert abs(naive - expected) > 1e-3  # the test would notice a missing minimum image


@pytest.mark.parametrize("backend", BACKENDS)
def test_constant_trial_has_zero_kernels(backend):
    """``Psi = 1``: zero log ratio and zero kinetic energy, for any configuration."""
    system = make_system("open", 3)
    kernels = _Kernels(backend, ConstantTrial(), OpenBoundary().build_kernels(3))
    x, u = configuration(system, 5)
    species = system.species_array()
    assert kernels.log_ratio(x, u, 1, x[0].copy(), u[0].copy(), species) == 0.0
    assert kernels.kinetic_local(x, u, system.lam_array(), system.B_array(), species) == 0.0


# --------------------------------------------------------------------- kinetic_local


@pytest.mark.parametrize(("backend", "kind", "n", "variant"), CASES)
def test_kinetic_local_matches_brute_force_assembly(backend, kind, n, variant):
    """``kinetic_local`` equals ``sum_i -lam_i (L_x + |G_x|^2) - B_i (L_u + |G_u|^2)``
    assembled in Python from the derivative functions, with per-particle ``lam`` and
    ``B``, pair gradients distributed with opposite signs and Laplacians added to both."""
    system = make_system(kind, n)
    _, kernels = built(variant, kind, backend)
    lam, B, species = system.lam_array(), system.B_array(), system.species_array()
    for seed in (6, 7):
        x, u = configuration(system, seed)
        got = kernels.kinetic_local(x, u, lam, B, species)
        expected = ref_kinetic(x, u, lam, B, species, PARAMS, boundary_kind(kind), **flags(variant))
        assert got == pytest.approx(expected, rel=1e-10, abs=1e-12)


@njit(nogil=True)
def quad_one(x, u, p, species_p, params):  # compiled test kernel
    return -params[0] * _dot(x, x)


@njit(nogil=True)
def quad_one_derivs(x, u, p, species_p, params, grad_x, grad_u):  # compiled test kernel
    for a in range(x.shape[0]):
        grad_x[a] += -2.0 * params[0] * x[a]
    return -2.0 * params[0] * x.shape[0], 0.0


@njit(nogil=True)
def quad_pair(dr, ui, uj, i, j, species_i, species_j, params):  # compiled test kernel
    return -params[1] * _dot(dr, dr)


@njit(nogil=True)
def quad_pair_derivs(
    dr, ui, uj, i, j, species_i, species_j, params, grad_dr, grad_ui, grad_uj
):  # compiled test kernel
    for a in range(dr.shape[0]):
        grad_dr[a] += -2.0 * params[1] * dr[a]
    return -2.0 * params[1] * dr.shape[0], 0.0, 0.0


@pytest.mark.parametrize("backend", BACKENDS)
def test_kinetic_cross_term_closed_form(backend):
    """N = 2, ``F = -alpha (|x1|^2 + |x2|^2) - b |x1 - x2|^2`` in d dimensions. With
    ``dr = x1 - x2``::

        G_1 = -2 alpha x1 - 2 b dr,   G_2 = -2 alpha x2 + 2 b dr,
        L_1 = L_2 = -2 alpha d - 2 b d     (the pair Laplacian goes to both particles),
        K = -lam_1 (L_1 + |G_1|^2) - lam_2 (L_2 + |G_2|^2).

    ``|G_i|^2`` contains the cross term ``8 alpha b x_i . (+-dr)`` (a pair term alone,
    or a one-body term alone, would not), and also ``ln Psi`` itself is closed-form."""
    alpha, b, d = 0.45, 0.35, 3
    lam = np.array([0.7, 0.2])
    params = np.array([alpha, b])
    trial = TrialWavefunction(quad_one, quad_one_derivs, quad_pair, quad_pair_derivs, params)
    kernels = _Kernels(backend, trial, OpenBoundary().build_kernels(d))
    x, u = np.random.default_rng(8).standard_normal((2, d)), np.empty((2, 0))
    species = np.zeros(2, dtype=np.int64)
    dr = x[0] - x[1]
    g1 = -2 * alpha * x[0] - 2 * b * dr
    g2 = -2 * alpha * x[1] + 2 * b * dr
    lap = -2 * alpha * d - 2 * b * d
    expected = -lam[0] * (lap + g1 @ g1) - lam[1] * (lap + g2 @ g2)
    got = kernels.kinetic_local(x, u, lam, np.zeros(2), species)
    assert got == pytest.approx(expected, rel=1e-12)
    # The cross term is a visible part of the result.
    separate = -lam[0] * (lap + 4 * alpha**2 * x[0] @ x[0] + 4 * b**2 * dr @ dr)
    separate -= lam[1] * (lap + 4 * alpha**2 * x[1] @ x[1] + 4 * b**2 * dr @ dr)
    assert abs(expected - separate) > 1e-2
    # log_ratio, closed form: move particle 1.
    xp = np.array([0.2, -0.4, 0.9])
    got_ratio = kernels.log_ratio(x, u, 1, xp, np.empty(0), species)
    want = -alpha * (xp @ xp - x[1] @ x[1]) - b * (
        (x[0] - xp) @ (x[0] - xp) - (x[0] - x[1]) @ (x[0] - x[1])
    )
    assert got_ratio == pytest.approx(want, rel=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
def test_zero_lam_and_zero_B_skip_infinite_laplacians(backend):
    """Particle 0 has infinite Laplacians (translation and rotation). With ``lam_0 = B_0 = 0``
    the total is finite and equals the sum over the other contributions (particle 0 still
    feeds the gradients of the others through the pair term); with ``lam_0 > 0`` the
    translational term does blow up, so the finiteness is due to the skip, not to the
    construction."""
    system = make_system("open", 3)
    trial = TrialWavefunction(one_body, singular_one_body_derivs, pair, pair_derivs, PARAMS)
    kernels = _Kernels(backend, trial, OpenBoundary().build_kernels(3))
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
def custom_ratio(x_end, u_end, p, xp, up, species, params, work):  # compiled test kernel
    return 0.0


@njit(nogil=True)
def custom_kinetic(x_end, u_end, lam, B, species, params):  # compiled test kernel
    return 0.0


def test_custom_trial_passes_straight_through():
    """For a ``CustomTrial`` the kernels are the user's own functions, not wrappers."""
    trial = CustomTrial(custom_ratio, custom_kinetic)
    kernels = make_trial_kernels(trial, OpenBoundary().build_kernels(3))
    # Compared by ``py_func``: the library recompiles the user's functions with the NumPy
    # error model (see test_error_model.py), so the kernels are not the same dispatchers.
    user: Any = (custom_ratio, custom_kinetic)  # dispatchers; the annotations hide their type
    built_: Any = (kernels.log_ratio, kernels.kinetic_local)
    assert built_[0].py_func is user[0].py_func
    assert built_[1].py_func is user[1].py_func


def test_params_reassignment_does_not_recompile():  # Numba-only: params are a call argument
    """``params`` is a runtime argument: new values of the same types reuse the compiled
    kernels, and the results follow the new values."""
    system = make_system("open", 3)
    trial = built("both", "open", "numba")[0]
    kernels = make_trial_kernels(trial, OpenBoundary().build_kernels(3))
    species, work = system.species_array(), np.empty(3)
    lam, B = system.lam_array(), system.B_array()
    x, u = configuration(system, 10)
    x_new, u_new = configuration(system, 11)
    xp, up = x_new[0], u_new[0]
    kernels.log_ratio(x, u, 0, xp, up, species, trial.params, work)
    kernels.kinetic_local(x, u, lam, B, species, trial.params)
    new = make_params(1.7)
    dispatchers: Any = (kernels.log_ratio, kernels.kinetic_local)  # Callable-typed in the API
    with no_new_compilation(*dispatchers):
        r = kernels.log_ratio(x, u, 0, xp, up, species, new, work)
        k = kernels.kinetic_local(x, u, lam, B, species, new)
    x2, u2 = x.copy(), u.copy()
    x2[0], u2[0] = xp, up
    want_r = ln_psi(x2, u2, species, new, "open") - ln_psi(x, u, species, new, "open")
    assert r == pytest.approx(want_r, rel=1e-10, abs=1e-12)
    assert k == pytest.approx(ref_kinetic(x, u, lam, B, species, new, "open"), rel=1e-10)


@njit(nogil=True)
def scaled_ratio(x_end, u_end, p, xp, up, species, params, work):  # compiled test kernel
    s = 0.0
    for a in range(xp.shape[0]):
        s += xp[a] * xp[a] - x_end[p, a] * x_end[p, a]
    return params[0][0] * s + params[1][species[p]]


@njit(nogil=True)
def scaled_kinetic(x_end, u_end, lam, B, species, params):  # compiled test kernel
    return params[0][0] * np.sum(x_end) - np.sum(lam) * params[1][0] + np.sum(B * u_end[:, 0])


@pytest.mark.parametrize("backend", BACKENDS)
def test_custom_trial_uses_its_params_and_arguments(backend):
    """A ``CustomTrial`` with a tuple of params: both kernels see the arguments (including
    ``species``, ``lam``, ``B``) and the params, on both backends."""
    params = (np.array([0.7]), np.array([0.2, -1.3]))
    trial = CustomTrial(scaled_ratio, scaled_kinetic, params=params)
    kernels = _Kernels(backend, trial, OpenBoundary().build_kernels(3))
    system = make_system("open", 3)
    species, lam, B = system.species_array(), system.lam_array(), system.B_array()
    x, u = configuration(system, 12)
    xp = np.array([0.3, -0.2, 0.5])
    got = kernels.log_ratio(x, u, 1, xp, u[1].copy(), species)
    assert got == pytest.approx(0.7 * (xp @ xp - x[1] @ x[1]) + params[1][species[1]], rel=1e-12)
    want = 0.7 * x.sum() - lam.sum() * 0.2 + (B * u[:, 0]).sum()
    assert kernels.kinetic_local(x, u, lam, B, species) == pytest.approx(want, rel=1e-12)
