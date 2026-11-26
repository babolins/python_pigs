"""``pigs.testing.check_trial``: built-in and hand-written trials pass, and one positive
control per kind of mistake it must catch.

Notation. ``Psi = exp(F)``, ``F = sum_i f(x_i, u_i) + sum_{i<j} w(dr_ij, u_i, u_j)``, and
``nabla^2 Psi / Psi = nabla^2 F + |grad F|^2``. The derivative functions are written out
here; nothing is copied from the library. For ``f = c . u`` on the unit sphere
``grad_S f = c - (c . u) u`` and ``nabla_S^2 f = -2 c . u`` (the flat-space pair ``c``, 0 is
the classic mistake). The non-separable pair ``w = -b (ui . uj) exp(-r^2)`` has
``grad_dr w = 2 b c e dr``, ``nabla_dr^2 w = 2 b c e (d - 2 r^2)``,
``grad_S,ui w = -b e (uj - c ui)`` and ``nabla_S^2 w = 2 b c e`` (``c = ui . uj``,
``e = exp(-r^2)``). The compact pair ``w = -b s^3``, ``s = rc^2 - r^2``, has
``grad_dr w = 6 b s^2 dr`` and ``nabla_dr^2 w = 6 b s (d s - 4 r^2)``.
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
    PairGaussianTrial,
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
    # wrong on purpose: flat-space gradient c and zero Laplacian
    for k in range(3):
        grad_u[k] += params[k]
    return 0.0, 0.0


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


def test_builtin_trials_pass(rng):
    """Constant, Gaussian (d = 1, 3), Exponential (d = 2), field-aligned (unnormalised axis,
    per-particle B) and a product of Gaussian and field-aligned, with per-particle lam and B,
    and N = 1."""
    for system in (make_system(rotation=False), make_system(ndim=0), make_system(n=1)):
        check_trial(ConstantTrial(), system, rng, n_trials=5)
    lam = [0.5, 1.0, 2.0]
    for ndim in (1, 3):
        check_trial(
            GaussianTrial(0.7),
            make_system(ndim=ndim, rotation=False, lam=lam),
            rng,
            n_trials=N_TRIALS,
        )
    check_trial(
        ExponentialTrial(0.8), make_system(ndim=2, rotation=False, lam=lam), rng, n_trials=N_TRIALS
    )
    axis = np.array([1.0, -2.0, 0.5])
    check_trial(
        FieldAlignedRotorTrial(0.9, axis=axis), make_system(ndim=0, B=[1.0, 0.25, 3.0]), rng,
        n_trials=N_TRIALS,
    )  # fmt: skip
    for c_pair in (0.35, -0.15):
        check_trial(PairGaussianTrial(c_pair), make_system(rotation=False), rng, n_trials=N_TRIALS)
    product = GaussianTrial(0.5) * FieldAlignedRotorTrial(0.8, axis=[0.0, 1.0, 1.0])
    system = make_system(ndim=3, lam=lam, B=[1.0, 0.25, 3.0])
    check_trial(product, system, rng, n_trials=N_TRIALS)


# ------------------------------------------------- user Jastrow terms that must pass


def test_gaussian_pair_jastrow_passes_alone_and_with_one_body(rng):
    """w = -b |dr|^2 alone, times GaussianTrial (cross terms in |G|^2), with a rotation
    spectator, and for N = 1 (no pairs)."""
    system = make_system(n=4, ndim=2, rotation=False, lam=[0.5, 1.0, 2.0, 1.5])
    check_trial(gauss_jastrow(), system, rng, n_trials=N_TRIALS)
    check_trial(gauss_jastrow() * GaussianTrial(0.5), system, rng, n_trials=N_TRIALS)
    check_trial(gauss_jastrow(), make_system(n=1, rotation=False), rng, n_trials=5)


def test_non_separable_pair_term_passes(rng):
    """w = -b (ui . uj) exp(-|dr|^2) couples translation and rotation; alone, times
    one-body terms, in d = 2 and 3 with per-particle lam and B."""
    pair = TrialWavefunction(
        pair=nonsep_pair, pair_derivs=nonsep_pair_derivs, params=np.array([0.8])
    )
    system = make_system(n=3, ndim=3, lam=[0.5, 1.0, 2.0], B=[1.0, 0.25, 3.0])
    check_trial(pair, system, rng, n_trials=N_TRIALS, length_scale=0.7)
    both = pair * GaussianTrial(0.4) * FieldAlignedRotorTrial(0.7, axis=[1.0, 1.0, 0.0])
    check_trial(both, system, rng, n_trials=N_TRIALS, length_scale=0.7)


def test_periodic_compact_pair_jastrow_passes(rng):
    """w = -b (rc^2 - r^2)^3 with rc = 1.9 <= L/2 in a periodic box of L = 4, where pairs
    across the box edge use the minimum image and some are inside the cutoff."""
    pair = TrialWavefunction(
        pair=compact_pair,
        pair_derivs=compact_pair_derivs,
        params=np.array([0.3, 1.9]),
        cutoff=1.9,
    )
    system = make_system(n=4, ndim=2, rotation=False, boundary=PeriodicBox(4.0))
    check_trial(pair, system, rng, n_trials=30)


# ------------------------------------------------------------------- positive controls


def test_wrong_one_body_laplacian_raises(rng):
    """A one-body Laplacian off by a factor of two is caught; the correct twin passes."""
    system = make_system(ndim=2, rotation=False)
    check_trial(gauss_one_body(0.6), system, rng, n_trials=N_TRIALS)
    with pytest.raises(AssertionError, match="K"):
        check_trial(gauss_one_body(0.6, gauss_f_derivs_bad_lap), system, rng, n_trials=N_TRIALS)


def test_flat_space_rotor_derivatives_raise(rng):
    """f = c . u with grad = c and Laplacian 0 (flat space) is caught; the sphere
    derivatives (c - (c . u) u, -2 c . u) pass."""
    system = make_system(n=3, ndim=0, B=[1.0, 0.5, 2.0])

    def trial(derivs):
        return TrialWavefunction(
            one_body=dot_f, one_body_derivs=derivs, params=np.array([0.6, -0.4, 0.8])
        )

    check_trial(trial(dot_f_derivs_sphere), system, rng, n_trials=N_TRIALS)
    with pytest.raises(AssertionError, match="K"):
        check_trial(trial(dot_f_derivs_flat), system, rng, n_trials=N_TRIALS)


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


def _custom(log_ratio=custom_log_ratio, kinetic=custom_kinetic) -> CustomTrial:
    return CustomTrial(log_ratio, kinetic, params=np.array([0.6]))


def test_correct_custom_trial_passes(rng):
    """The CustomTrial Gaussian with per-particle lam passes (the twin of the controls)."""
    system = make_system(n=3, ndim=2, rotation=False, lam=[0.5, 1.0, 2.0])
    check_trial(_custom(), system, rng, n_trials=N_TRIALS)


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


# ------------------------------------------- the finite-difference steps stay in the domain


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


def test_steep_mcmillan_jastrow_passes_near_contact(rng):
    """The README's McMillan Jastrow times a Gaussian. Configurations put particles well
    inside the repulsion (|grad ln Psi| ~ 10^3), where differencing Psi itself would be off
    by ~1e-3; the check differences ln Psi, whose error has no |grad ln Psi|^4 term."""
    jastrow = TrialWavefunction(pair=mcmillan, pair_derivs=mcmillan_derivs, params=np.array([1.1]))
    system = make_system(n=4, ndim=3, rotation=False, lam=0.5)
    check_trial(GaussianTrial(0.2) * jastrow, system, rng, n_trials=30, length_scale=2.0)
