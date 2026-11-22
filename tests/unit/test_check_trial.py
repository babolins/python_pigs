"""Tests for pigs.testing.check_trial (Phase 4, Jastrow trials with analytic derivatives).

Notation. ``Psi = exp(F)``, ``F = sum_i f(x_i, u_i) + sum_{i<j} w(dr_ij, u_i, u_j)``, and
``nabla^2 Psi / Psi = nabla^2 F + |grad F|^2``. The derivative functions below are
written out here, nothing is copied from the library. ``L^2 = -nabla_S^2`` on the unit
sphere; ``grad_S`` is the tangential gradient.

One-body controls (``f = -a r^2`` and ``f = c . u``):

* ``f = -a r^2``: ``grad f = -2 a x``, ``nabla^2 f = -2 a d``.
* ``f = c . u``: ``grad_S f = c - (c . u) u`` and ``nabla_S^2 f = -2 c . u`` (``c . u`` is
  an ``l = 1`` harmonic). The legacy B15 bug is the flat-space pair ``grad = c``,
  ``nabla^2 = 0``, which overestimates ``|grad_S f|^2`` by ``(c . u)^2``.

Gaussian pair ``w = -b |dr|^2``: ``grad_dr w = -2 b dr``, ``nabla_dr^2 w = -2 b d``, no
orientation dependence. Each pair puts ``+g`` on particle i and ``-g`` on j. Because
``|G|^2`` is even in the sign of ``g``, a wrong sign of ``grad_dr`` is invisible for a
pair term alone; it shows only through the cross term ``2 G_one . G_pair`` with a
one-body term (``sum_i x_i . sum_j dr_ij = sum_{i<j} |dr_ij|^2 != 0``).

Non-separable pair ``w = -b (ui . uj) exp(-r^2)``, ``r^2 = |dr|^2``, ``c = ui . uj``,
``e = exp(-r^2)``:

* ``grad_dr w = -b c e (-2 dr) = 2 b c e dr``;
* ``nabla_dr^2 w = 2 b c div(e dr) = 2 b c e (d - 2 r^2)``  (``div(e dr) = e d - 2 r^2 e``);
* ``grad_{S,ui} w = -b e (uj - c ui)``, ``grad_{S,uj} w = -b e (ui - c uj)``;
* ``nabla_S^2`` with respect to ui (and uj) ``= -b e (-2 c) = 2 b c e``.

It is symmetric under ``(dr, ui, uj) -> (-dr, uj, ui)``.

Periodic compact pair ``w = -b (rc^2 - r^2)^3`` for ``r < rc``, else 0; ``s = rc^2 - r^2``:

* ``grad_dr w = -3 b s^2 (-2 dr) = 6 b s^2 dr``;
* ``nabla_dr^2 w = 6 b (d s^2 + dr . 2 s (-2 dr)) = 6 b s (d s - 4 r^2)``.

Since ``s^3`` vanishes with its first two derivatives at ``r = rc``, there is no kink.

CustomTrial Gaussian ``f = -a r^2`` for particle i has kinetic term
``-lam_i (-2 a d + 4 a^2 r^2) = lam_i (2 a d - 4 a^2 r^2)``.
"""

import numpy as np
import pytest
from numba import njit
from numpy.typing import ArrayLike

from pigs import LinearRotor, OpenBoundary, PeriodicBox, System, Translation
from pigs.testing import check_trial
from pigs.trial import (
    ConstantTrial,
    CustomTrial,
    ExponentialTrial,
    FieldAlignedRotorTrial,
    GaussianTrial,
    TrialWavefunction,
)

N_TRIALS = 20


def make_system(
    n: int = 3,
    ndim: int = 2,
    rotation: bool = True,
    boundary: PeriodicBox | OpenBoundary | None = None,
    lam: ArrayLike = 1.0,
    B: ArrayLike = 1.0,
) -> System:
    return System(
        n,
        translation=Translation(ndim, lam, boundary) if ndim else None,
        rotation=LinearRotor(B) if rotation else None,
    )


# ------------------------------------------------------- hand-written Jastrow terms


@njit(nogil=True)
def gauss_f(x, u, p, species_p, params):
    r2 = 0.0
    for a in range(x.shape[0]):
        r2 += x[a] * x[a]
    return -params[0] * r2


@njit(nogil=True)
def gauss_f_derivs(x, u, p, species_p, params, grad_x, grad_u):
    for a in range(x.shape[0]):
        grad_x[a] += -2.0 * params[0] * x[a]
    return -2.0 * params[0] * x.shape[0], 0.0


@njit(nogil=True)
def gauss_f_derivs_bad_lap(x, u, p, species_p, params, grad_x, grad_u):
    # Laplacian off by a factor of two: -a d instead of -2 a d
    for a in range(x.shape[0]):
        grad_x[a] += -2.0 * params[0] * x[a]
    return -params[0] * x.shape[0], 0.0


@njit(nogil=True)
def dot_f(x, u, p, species_p, params):
    return params[0] * u[0] + params[1] * u[1] + params[2] * u[2]


@njit(nogil=True)
def dot_f_derivs_sphere(x, u, p, species_p, params, grad_x, grad_u):
    cu = dot_f(x, u, p, species_p, params)
    for k in range(3):
        grad_u[k] += params[k] - cu * u[k]
    return 0.0, -2.0 * cu


@njit(nogil=True)
def dot_f_derivs_flat(x, u, p, species_p, params, grad_x, grad_u):
    # legacy B15: flat-space gradient c and zero Laplacian
    for k in range(3):
        grad_u[k] += params[k]
    return 0.0, 0.0


@njit(nogil=True)
def dot_f_derivs_not_tangent(x, u, p, species_p, params, grad_x, grad_u):
    # correct Laplace-Beltrami value, but the gradient is c instead of c - (c . u) u
    cu = dot_f(x, u, p, species_p, params)
    for k in range(3):
        grad_u[k] += params[k]
    return 0.0, -2.0 * cu


@njit(nogil=True)
def gauss_pair(dr, ui, uj, i, j, si, sj, params):
    r2 = 0.0
    for a in range(dr.shape[0]):
        r2 += dr[a] * dr[a]
    return -params[0] * r2


@njit(nogil=True)
def gauss_pair_derivs(dr, ui, uj, i, j, si, sj, params, grad_dr, grad_ui, grad_uj):
    for a in range(dr.shape[0]):
        grad_dr[a] += -2.0 * params[0] * dr[a]
    return -2.0 * params[0] * dr.shape[0], 0.0, 0.0


@njit(nogil=True)
def gauss_pair_derivs_wrong_sign(dr, ui, uj, i, j, si, sj, params, grad_dr, grad_ui, grad_uj):
    for a in range(dr.shape[0]):
        grad_dr[a] += 2.0 * params[0] * dr[a]
    return -2.0 * params[0] * dr.shape[0], 0.0, 0.0


@njit(nogil=True)
def odd_pair(dr, ui, uj, i, j, si, sj, params):
    # w(-dr) = -w(dr): not symmetric
    return params[0] * dr[0]


@njit(nogil=True)
def odd_pair_derivs(dr, ui, uj, i, j, si, sj, params, grad_dr, grad_ui, grad_uj):
    grad_dr[0] += params[0]
    return 0.0, 0.0, 0.0


@njit(nogil=True)
def even_pair(dr, ui, uj, i, j, si, sj, params):
    return params[0] * dr[0] * dr[0]


@njit(nogil=True)
def even_pair_derivs(dr, ui, uj, i, j, si, sj, params, grad_dr, grad_ui, grad_uj):
    grad_dr[0] += 2.0 * params[0] * dr[0]
    return 2.0 * params[0], 0.0, 0.0


@njit(nogil=True)
def nonsep_pair(dr, ui, uj, i, j, si, sj, params):
    r2 = 0.0
    for a in range(dr.shape[0]):
        r2 += dr[a] * dr[a]
    c = ui[0] * uj[0] + ui[1] * uj[1] + ui[2] * uj[2]
    return -params[0] * c * np.exp(-r2)


@njit(nogil=True)
def nonsep_pair_derivs(dr, ui, uj, i, j, si, sj, params, grad_dr, grad_ui, grad_uj):
    b = params[0]
    d = dr.shape[0]
    r2 = 0.0
    for a in range(d):
        r2 += dr[a] * dr[a]
    c = ui[0] * uj[0] + ui[1] * uj[1] + ui[2] * uj[2]
    e = np.exp(-r2)
    for a in range(d):
        grad_dr[a] += 2.0 * b * c * e * dr[a]
    for k in range(3):
        grad_ui[k] += -b * e * (uj[k] - c * ui[k])
        grad_uj[k] += -b * e * (ui[k] - c * uj[k])
    lap_u = 2.0 * b * c * e
    return 2.0 * b * c * e * (d - 2.0 * r2), lap_u, lap_u


@njit(nogil=True)
def compact_pair(dr, ui, uj, i, j, si, sj, params):
    b = params[0]
    s = params[1] * params[1]
    for a in range(dr.shape[0]):
        s -= dr[a] * dr[a]
    if s <= 0.0:
        return 0.0
    return -b * s * s * s


@njit(nogil=True)
def compact_pair_derivs(dr, ui, uj, i, j, si, sj, params, grad_dr, grad_ui, grad_uj):
    b = params[0]
    d = dr.shape[0]
    r2 = 0.0
    for a in range(d):
        r2 += dr[a] * dr[a]
    s = params[1] * params[1] - r2
    if s <= 0.0:
        return 0.0, 0.0, 0.0
    for a in range(d):
        grad_dr[a] += 6.0 * b * s * s * dr[a]
    return 6.0 * b * s * (d * s - 4.0 * r2), 0.0, 0.0


def gauss_jastrow(b: float = 0.4) -> TrialWavefunction:
    return TrialWavefunction(pair=gauss_pair, pair_derivs=gauss_pair_derivs, params=np.array([b]))


def gauss_one_body(a: float = 0.5, derivs=gauss_f_derivs) -> TrialWavefunction:
    return TrialWavefunction(one_body=gauss_f, one_body_derivs=derivs, params=np.array([a]))


# ------------------------------------------------------------------ built-in trials pass


def test_constant_trial_passes_on_every_kind_of_system(rng):
    """Psi = 1 has K = 0 = K_fd, including without translation, rotation, or with N = 1."""
    for system in (
        make_system(rotation=False),
        make_system(ndim=0),
        make_system(),
        make_system(n=1),
    ):
        check_trial(ConstantTrial(), system, rng, n_trials=N_TRIALS)


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_gaussian_trial_passes_in_every_dimension(rng, ndim):
    """GaussianTrial with per-particle lam in d = 1, 2, 3, and for N = 1."""
    system = make_system(ndim=ndim, rotation=False, lam=[0.5, 1.0, 2.0])
    check_trial(GaussianTrial(0.7), system, rng, n_trials=N_TRIALS)
    check_trial(GaussianTrial(0.7), make_system(n=1, ndim=ndim, rotation=False), rng, n_trials=5)


@pytest.mark.parametrize("ndim", [2, 3])
def test_exponential_trial_passes(rng, ndim):
    """ExponentialTrial with per-particle lam in d = 2, 3."""
    system = make_system(ndim=ndim, rotation=False, lam=[0.5, 1.0, 2.0])
    check_trial(ExponentialTrial(0.8), system, rng, n_trials=N_TRIALS)


def test_field_aligned_trial_passes_with_non_unit_axis(rng):
    """FieldAlignedRotorTrial with an unnormalised axis, per-particle B, with and without
    a spectator translation, for a negative strength, and for N = 1."""
    trial = FieldAlignedRotorTrial(0.9, axis=np.array([1.0, -2.0, 0.5]))
    check_trial(trial, make_system(ndim=0, B=[1.0, 0.25, 3.0]), rng, n_trials=N_TRIALS)
    check_trial(trial, make_system(ndim=2, B=[1.0, 0.25, 3.0]), rng, n_trials=N_TRIALS)
    check_trial(FieldAlignedRotorTrial(-0.6), make_system(ndim=0, B=2.5), rng, n_trials=N_TRIALS)
    check_trial(trial, make_system(n=1, ndim=0), rng, n_trials=5)


def test_product_of_gaussian_and_field_aligned_passes(rng):
    """Translation and rotation are independent, so GaussianTrial * FieldAlignedRotorTrial
    passes on a system with both and per-particle lam and B."""
    trial = GaussianTrial(0.5) * FieldAlignedRotorTrial(0.8, axis=[0.0, 1.0, 1.0])
    system = make_system(ndim=3, lam=[0.5, 1.0, 2.0], B=[1.0, 0.25, 3.0])
    check_trial(trial, system, rng, n_trials=N_TRIALS)


# ------------------------------------------------- user Jastrow terms that must pass


def test_gaussian_pair_jastrow_passes_alone_and_with_one_body(rng):
    """w = -b |dr|^2 alone, times GaussianTrial (cross terms in |G|^2), with a rotation
    spectator, and for N = 1 (no pairs)."""
    system = make_system(n=4, ndim=2, rotation=False, lam=[0.5, 1.0, 2.0, 1.5])
    check_trial(gauss_jastrow(), system, rng, n_trials=N_TRIALS)
    check_trial(gauss_jastrow() * GaussianTrial(0.5), system, rng, n_trials=N_TRIALS)
    with_rotor = make_system(n=3, ndim=3)
    check_trial(gauss_jastrow() * GaussianTrial(0.5), with_rotor, rng, n_trials=N_TRIALS)
    check_trial(gauss_jastrow(), make_system(n=1, rotation=False), rng, n_trials=5)


def test_non_separable_pair_term_passes(rng):
    """w = -b (ui . uj) exp(-|dr|^2) couples translation and rotation; alone, times
    one-body terms, in d = 2 and 3 with per-particle lam and B."""
    pair = TrialWavefunction(
        pair=nonsep_pair, pair_derivs=nonsep_pair_derivs, params=np.array([0.8])
    )
    for ndim in (2, 3):
        system = make_system(n=3, ndim=ndim, lam=[0.5, 1.0, 2.0], B=[1.0, 0.25, 3.0])
        check_trial(pair, system, rng, n_trials=N_TRIALS, length_scale=0.7)
        both = pair * GaussianTrial(0.4) * FieldAlignedRotorTrial(0.7, axis=[1.0, 1.0, 0.0])
        check_trial(both, system, rng, n_trials=N_TRIALS, length_scale=0.7)


@pytest.mark.parametrize("ndim", [2, 3])
def test_periodic_compact_pair_jastrow_passes(rng, ndim):
    """w = -b (rc^2 - r^2)^3 with rc = 1.9 <= L/2 in a periodic box of L = 4, where pairs
    across the box edge use the minimum image and some are inside the cutoff."""
    pair = TrialWavefunction(
        pair=compact_pair,
        pair_derivs=compact_pair_derivs,
        params=np.array([0.3, 1.9]),
        cutoff=1.9,
    )
    system = make_system(n=4, ndim=ndim, rotation=False, boundary=PeriodicBox(4.0))
    check_trial(pair, system, rng, n_trials=30)


# ------------------------------------------------------------------- positive controls


def test_wrong_one_body_laplacian_raises(rng):
    """A one-body Laplacian off by a factor of two (-a d instead of -2 a d) is caught;
    the correct twin passes."""
    system = make_system(ndim=2, rotation=False)
    check_trial(gauss_one_body(0.6), system, rng, n_trials=N_TRIALS)
    with pytest.raises(AssertionError, match="K"):
        check_trial(gauss_one_body(0.6, gauss_f_derivs_bad_lap), system, rng, n_trials=N_TRIALS)


def _dot_trial(derivs) -> TrialWavefunction:
    return TrialWavefunction(
        one_body=dot_f, one_body_derivs=derivs, params=np.array([0.6, -0.4, 0.8])
    )


def test_b15_flat_space_rotor_derivatives_raise(rng):
    """B15: f = c . u with grad = c and Laplacian 0 (flat space) is caught; the sphere
    derivatives (c - (c . u) u, -2 c . u) pass."""
    system = make_system(n=3, ndim=0, B=[1.0, 0.5, 2.0])
    check_trial(_dot_trial(dot_f_derivs_sphere), system, rng, n_trials=N_TRIALS)
    with pytest.raises(AssertionError, match="K"):
        check_trial(_dot_trial(dot_f_derivs_flat), system, rng, n_trials=N_TRIALS)


def test_non_tangent_gradient_raises(rng):
    """The right Laplace-Beltrami value with a non-tangent gradient (c, not c - (c . u) u)
    gives |G|^2 too large by (c . u)^2 and is caught."""
    system = make_system(n=3, ndim=0, B=[1.0, 0.5, 2.0])
    with pytest.raises(AssertionError, match="K"):
        check_trial(_dot_trial(dot_f_derivs_not_tangent), system, rng, n_trials=N_TRIALS)


def test_wrong_pair_gradient_sign_needs_a_one_body_term(rng):
    """A wrong sign of grad_dr in a Gaussian pair term. Alone it is invisible to any
    check, because |G|^2 is even in the sign; combined with a one-body term the cross
    term 2 G_one . G_pair flips and it is caught. The correct twin passes."""
    wrong = TrialWavefunction(
        pair=gauss_pair, pair_derivs=gauss_pair_derivs_wrong_sign, params=np.array([0.4])
    )
    system = make_system(n=3, ndim=2, rotation=False)
    check_trial(GaussianTrial(0.5) * gauss_jastrow(0.4), system, rng, n_trials=N_TRIALS)
    with pytest.raises(AssertionError, match="K"):
        check_trial(GaussianTrial(0.5) * wrong, system, rng, n_trials=N_TRIALS)


def test_asymmetric_pair_term_raises(rng):
    """w = b dr_0 is odd under exchange (the derivatives are right) and is caught as not
    symmetric; the even twin w = b dr_0^2 passes."""
    system = make_system(n=3, ndim=2, rotation=False)
    params = np.array([0.5])
    even = TrialWavefunction(pair=even_pair, pair_derivs=even_pair_derivs, params=params)
    odd = TrialWavefunction(pair=odd_pair, pair_derivs=odd_pair_derivs, params=params)
    check_trial(even, system, rng, n_trials=N_TRIALS)
    with pytest.raises(AssertionError, match="symmetric"):
        check_trial(odd, system, rng, n_trials=N_TRIALS)


# ------------------------------------------------------------ CustomTrial controls


@njit(nogil=True)
def custom_log_ratio(x_end, u_end, p, xp, up, species, params, work):
    new = 0.0
    old = 0.0
    for a in range(xp.shape[0]):
        new += xp[a] * xp[a]
        old += x_end[p, a] * x_end[p, a]
    return -params[0] * (new - old)


@njit(nogil=True)
def custom_kinetic(x_end, u_end, lam, B, species, params):
    a = params[0]
    total = 0.0
    for i in range(x_end.shape[0]):
        r2 = 0.0
        for k in range(x_end.shape[1]):
            r2 += x_end[i, k] * x_end[i, k]
        total += lam[i] * (2.0 * a * x_end.shape[1] - 4.0 * a * a * r2)
    return total


@njit(nogil=True)
def custom_kinetic_lam0(x_end, u_end, lam, B, species, params):
    a = params[0]
    total = 0.0
    for i in range(x_end.shape[0]):
        r2 = 0.0
        for k in range(x_end.shape[1]):
            r2 += x_end[i, k] * x_end[i, k]
        total += lam[0] * (2.0 * a * x_end.shape[1] - 4.0 * a * a * r2)
    return total


@njit(nogil=True)
def custom_kinetic_double(x_end, u_end, lam, B, species, params):
    return 2.0 * custom_kinetic(x_end, u_end, lam, B, species, params)


@njit(nogil=True)
def custom_kinetic_nan(x_end, u_end, lam, B, species, params):
    if x_end[0, 0] > 0.0:
        return np.nan
    return custom_kinetic(x_end, u_end, lam, B, species, params)


@njit(nogil=True)
def ratio_with_offset(x_end, u_end, p, xp, up, species, params, work):
    return custom_log_ratio(x_end, u_end, p, xp, up, species, params, work) + 0.5


@njit(nogil=True)
def ratio_new_only(x_end, u_end, p, xp, up, species, params, work):
    r2 = 0.0
    for a in range(xp.shape[0]):
        r2 += xp[a] * xp[a]
    return -params[0] * r2


@njit(nogil=True)
def ratio_not_antisymmetric(x_end, u_end, p, xp, up, species, params, work):
    # zero for a null move, but delta + 0.3 delta^2 is not odd under new <-> old
    delta = custom_log_ratio(x_end, u_end, p, xp, up, species, params, work)
    return delta + 0.3 * delta * delta


def _custom(log_ratio=custom_log_ratio, kinetic=custom_kinetic) -> CustomTrial:
    return CustomTrial(log_ratio, kinetic, params=np.array([0.6]))


def test_correct_custom_trial_passes(rng):
    """The CustomTrial Gaussian with per-particle lam passes (the twin of the controls)."""
    system = make_system(n=3, ndim=2, rotation=False, lam=[0.5, 1.0, 2.0])
    check_trial(_custom(), system, rng, n_trials=N_TRIALS)


def test_custom_kinetic_using_first_lam_for_all_raises(rng):
    """kinetic_local that uses lam[0] for every particle is caught with per-particle lam."""
    system = make_system(n=3, ndim=2, rotation=False, lam=[0.5, 1.0, 2.0])
    with pytest.raises(AssertionError, match="K"):
        check_trial(_custom(kinetic=custom_kinetic_lam0), system, rng, n_trials=N_TRIALS)


def test_custom_kinetic_nan_raises(rng):
    """A NaN kinetic energy in part of configuration space is caught as not finite."""
    system = make_system(n=2, ndim=2, rotation=False)
    with pytest.raises(AssertionError, match="finite"):
        check_trial(_custom(kinetic=custom_kinetic_nan), system, rng, n_trials=N_TRIALS)


@pytest.mark.parametrize("bad", [ratio_with_offset, ratio_new_only])
def test_custom_log_ratio_not_zero_for_null_move_raises(rng, bad):
    """log_ratio with an offset, or f(new) only, is nonzero for a null move."""
    system = make_system(n=3, ndim=2, rotation=False)
    with pytest.raises(AssertionError, match="log_ratio"):
        check_trial(_custom(log_ratio=bad), system, rng, n_trials=N_TRIALS)


def test_custom_log_ratio_not_antisymmetric_raises(rng):
    """log_ratio(old -> new) != -log_ratio(new -> old) is caught."""
    system = make_system(n=3, ndim=2, rotation=False)
    with pytest.raises(AssertionError, match="log_ratio"):
        check_trial(_custom(log_ratio=ratio_not_antisymmetric), system, rng, n_trials=N_TRIALS)


# ---------------------------------------------------------------- errors and messages


def test_validation_errors_propagate(rng):
    """trial.validate(system) errors reach the caller: missing DOFs, a periodic box for
    a built-in that is discontinuous at the edge, a pair cutoff beyond L/2, and a
    CustomTrial validator."""
    with pytest.raises(ValueError, match="translation"):
        check_trial(GaussianTrial(1.0), make_system(ndim=0), rng)
    with pytest.raises(ValueError, match="rotation"):
        check_trial(FieldAlignedRotorTrial(1.0), make_system(rotation=False), rng)
    with pytest.raises(ValueError, match="discontinuous"):
        check_trial(GaussianTrial(1.0), make_system(rotation=False, boundary=PeriodicBox(3.0)), rng)
    wide = TrialWavefunction(
        pair=compact_pair,
        pair_derivs=compact_pair_derivs,
        params=np.array([0.3, 2.5]),
        cutoff=2.5,
    )
    with pytest.raises(ValueError, match="cutoff"):
        check_trial(wide, make_system(rotation=False, boundary=PeriodicBox(4.0)), rng)

    def reject(system: System) -> None:
        raise ValueError("custom validator says no")

    trial = CustomTrial(custom_log_ratio, custom_kinetic, np.array([0.6]), validator=reject)
    with pytest.raises(ValueError, match="custom validator says no"):
        check_trial(trial, make_system(rotation=False), rng)


@pytest.mark.parametrize(
    "kwargs", [{"n_trials": 0}, {"h": 0.0}, {"h": -1e-4}, {"rtol": 0.0}, {"length_scale": 0.0}]
)
def test_argument_errors(rng, kwargs):
    """n_trials < 1 and non-positive h, rtol or length_scale raise ValueError."""
    with pytest.raises(ValueError):
        check_trial(ConstantTrial(), make_system(), rng, **kwargs)


def test_failure_message_reports_the_kinetic_values_and_configuration(rng):
    """The message holds K, K_fd and the configuration."""
    system = make_system(n=2, ndim=2, rotation=False)
    with pytest.raises(AssertionError) as info:
        check_trial(_custom(kinetic=custom_kinetic_double), system, rng, n_trials=N_TRIALS)
    message = str(info.value)
    assert "K =" in message
    assert "K_fd =" in message
    assert "configuration x=" in message


# ------------------------------------------- the finite-difference steps stay in the domain


@njit(nogil=True)
def ratio_nan_outside_unit_box(x_end, u_end, p, xp, up, species, params, work):
    """Psi = 1, but NaN for a proposed position outside [0, 1) in any dimension."""
    for a in range(xp.shape[0]):
        if not 0.0 <= xp[a] < 1.0:
            return np.nan
    return 0.0


@njit(nogil=True)
def ratio_nan_off_sphere(x_end, u_end, p, xp, up, species, params, work):
    """Psi = 1, but NaN for a proposed orientation that is not a unit vector."""
    norm_sq = up[0] * up[0] + up[1] * up[1] + up[2] * up[2]
    if abs(norm_sq - 1.0) > 1e-12:
        return np.nan
    return 0.0


@njit(nogil=True)
def zero_kinetic(x_end, u_end, lam, B, species, params):
    return 0.0


def test_finite_difference_steps_are_wrapped_into_the_box(rng):
    """Every position passed to log_ratio is wrapped. With h = 0.05 in a unit box, about
    10% of the steps per coordinate cross an edge, so an unwrapped step is certain to be
    seen in 20 trials of 4 particles in 2D."""
    trial = CustomTrial(ratio_nan_outside_unit_box, zero_kinetic, np.array([0.0]))
    system = make_system(n=4, ndim=2, rotation=False, boundary=PeriodicBox(1.0))
    check_trial(trial, system, rng, n_trials=N_TRIALS, h=0.05)


def test_rotor_steps_stay_on_the_sphere(rng):
    """Every orientation passed to log_ratio is a unit vector (geodesic steps)."""
    trial = CustomTrial(ratio_nan_off_sphere, zero_kinetic, np.array([0.0]))
    check_trial(trial, make_system(n=3, ndim=0), rng, n_trials=N_TRIALS, h=0.05)


# ------------------------------------------------ steep Jastrow near contact (coordinator)


@njit(nogil=True)
def mcmillan(dr, ui, uj, i, j, si, sj, params):
    r2 = 0.0
    for a in range(dr.shape[0]):
        r2 += dr[a] * dr[a]
    return -((params[0] ** 2 / r2) ** 2.5)


@njit(nogil=True)
def mcmillan_derivs(dr, ui, uj, i, j, si, sj, params, grad_dr, grad_ui, grad_uj):
    """w = -(b/r)^5: grad w = 5 b^5 r^-7 dr, nabla^2 w = -5 (7 - d) b^5 r^-7
    (from nabla^2 r^k = k (k + d - 2) r^(k - 2))."""
    b5 = params[0] ** 5
    r2 = 0.0
    for a in range(dr.shape[0]):
        r2 += dr[a] * dr[a]
    r_7 = r2**-3.5
    for a in range(dr.shape[0]):
        grad_dr[a] += 5.0 * b5 * r_7 * dr[a]
    return -5.0 * (7.0 - dr.shape[0]) * b5 * r_7, 0.0, 0.0


@pytest.mark.parametrize("ndim", [2, 3])
def test_steep_mcmillan_jastrow_passes_near_contact(rng, ndim):
    """The README's McMillan Jastrow times a Gaussian. Configurations put particles well
    inside the repulsion (|grad ln Psi| ~ 10^3), where differencing Psi itself would be off
    by ~1e-3; the check differences ln Psi, whose error has no |grad ln Psi|^4 term."""
    jastrow = TrialWavefunction(pair=mcmillan, pair_derivs=mcmillan_derivs, params=np.array([1.1]))
    system = make_system(n=4, ndim=ndim, rotation=False, lam=0.5)
    check_trial(GaussianTrial(0.2) * jastrow, system, rng, n_trials=30, length_scale=2.0)
