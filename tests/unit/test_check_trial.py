"""``pigs.testing.check_trial``: built-in and hand-written trials pass, and one positive
control per check it makes (finite K, pair symmetry, log-ratio consistency, K against
finite differences, argument and validation errors).

Notation. ``Psi = exp(F)`` and ``nabla^2 Psi / Psi = nabla^2 F + |grad F|^2``. The derivative
functions are written out here; nothing is copied from the library. The non-separable pair
``w = -b (ui . uj) exp(-r^2)`` has ``grad_dr w = 2 b c e dr``, ``nabla_dr^2 w = 2 b c e (d - 2
r^2)``, ``grad_S,ui w = -b e (uj - c ui)`` and ``nabla_S^2 w = 2 b c e`` (``c = ui . uj``,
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

N_TRIALS = 15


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
def odd_pair(dr, ui, uj, i, j, si, sj, params):  # not symmetric under i <-> j
    return -params[0] * dr[0]


@njit(nogil=True)
def odd_pair_derivs(dr, ui, uj, i, j, si, sj, params, grad_dr, grad_ui, grad_uj):
    grad_dr[0] += -params[0]
    return 0.0, 0.0, 0.0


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
    return -b * s * s * s


@njit(nogil=True)
def compact_pair_derivs(dr, ui, uj, i, j, si, sj, params, grad_dr, grad_ui, grad_uj):
    b = params[0]
    d = dr.shape[0]
    r2 = 0.0
    for a in range(d):
        r2 += dr[a] * dr[a]
    s = params[1] * params[1] - r2
    for a in range(d):
        grad_dr[a] += 6.0 * b * s * s * dr[a]
    return 6.0 * b * s * (d * s - 4.0 * r2), 0.0, 0.0


@njit(nogil=True)
def custom_log_ratio(x_end, u_end, p, xp, up, species, params, work):
    new = 0.0
    old = 0.0
    for a in range(xp.shape[0]):
        new += xp[a] * xp[a]
        old += x_end[p, a] * x_end[p, a]
    return -params[0] * (new - old)


@njit(nogil=True)
def custom_log_ratio_biased(x_end, u_end, p, xp, up, species, params, work):
    return custom_log_ratio(x_end, u_end, p, xp, up, species, params, work) + 0.1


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
def custom_kinetic_nan(x_end, u_end, lam, B, species, params):
    return np.nan


def jastrow(pair, derivs, *params: float, cutoff: float = np.inf) -> TrialWavefunction:
    return TrialWavefunction(pair=pair, pair_derivs=derivs, params=np.array(params), cutoff=cutoff)


def test_builtin_trials_pass(rng):
    """Constant (incl. N = 1), Gaussian , Exponential, PairGaussian, field-aligned
    (unnormalised axis, per-particle B) and a product, with per-particle lam and B."""
    lam, B = [0.5, 1.0, 2.0], [1.0, 0.25, 3.0]
    check_trial(ConstantTrial(), make_system(n=1), rng, n_trials=5)
    system = make_system(ndim=2, rotation=False, lam=lam)
    check_trial(GaussianTrial(0.7), system, rng, n_trials=N_TRIALS)
    check_trial(ExponentialTrial(0.8), system, rng, n_trials=N_TRIALS)
    check_trial(PairGaussianTrial(-0.15), system, rng, n_trials=N_TRIALS)
    rotor = FieldAlignedRotorTrial(0.9, axis=[1.0, -2.0, 0.5])
    check_trial(rotor, make_system(ndim=0, B=B), rng, n_trials=N_TRIALS)
    product = GaussianTrial(0.5) * FieldAlignedRotorTrial(0.8, axis=[0.0, 1.0, 1.0])
    check_trial(product, make_system(ndim=3, lam=lam, B=B), rng, n_trials=N_TRIALS)


def test_user_terms_pass(rng):
    """User Jastrows: a Gaussian pair times a Gaussian (cross terms in |G|^2); a
    non-separable pair coupling translation and rotation; a compact pair across the edge of
    a periodic box; a CustomTrial."""
    lam = [0.5, 1.0, 2.0]
    system = make_system(n=3, ndim=2, rotation=False, lam=lam)
    check_trial(jastrow(gauss_pair, gauss_pair_derivs, 0.4) * GaussianTrial(0.5), system, rng)
    nonsep = jastrow(nonsep_pair, nonsep_pair_derivs, 0.8)
    both = nonsep * GaussianTrial(0.4)
    check_trial(both, make_system(ndim=3, lam=lam, B=[1.0, 0.25, 3.0]), rng, length_scale=0.7)
    compact = jastrow(compact_pair, compact_pair_derivs, 0.3, 1.9, cutoff=1.9)
    box = make_system(n=4, rotation=False, boundary=PeriodicBox(4.0))
    check_trial(compact, box, rng, n_trials=30)
    custom = CustomTrial(custom_log_ratio, custom_kinetic, params=np.array([0.6]))
    check_trial(custom, system, rng, n_trials=N_TRIALS)


def test_each_check_catches_its_mistake(rng):
    """Positive controls: non-finite K, a Laplacian off by two (K against finite
    differences), a pair term that is not symmetric, a log-ratio with a nonzero null move."""
    system = make_system(ndim=2, rotation=False)
    params = np.array([0.6])
    good = TrialWavefunction(one_body=gauss_f, one_body_derivs=gauss_f_derivs, params=params)
    check_trial(good, system, rng, n_trials=N_TRIALS)
    bad_lap = TrialWavefunction(
        one_body=gauss_f, one_body_derivs=gauss_f_derivs_bad_lap, params=params
    )
    with pytest.raises(AssertionError, match="K"):
        check_trial(bad_lap, system, rng, n_trials=N_TRIALS)
    with pytest.raises(AssertionError, match="not finite"):
        check_trial(CustomTrial(custom_log_ratio, custom_kinetic_nan, params), system, rng)
    with pytest.raises(AssertionError, match="symmetr"):
        check_trial(jastrow(odd_pair, odd_pair_derivs, 0.5), system, rng, n_trials=N_TRIALS)
    with pytest.raises(AssertionError):
        check_trial(CustomTrial(custom_log_ratio_biased, custom_kinetic, params), system, rng)


def test_errors_propagate(rng):
    """A bad n_trials (ValueError) and trial.validate(system) errors (a missing DOF, a
    CustomTrial validator)."""
    with pytest.raises(ValueError, match="n_trials"):
        check_trial(ConstantTrial(), make_system(), rng, n_trials=0)
    with pytest.raises(ValueError, match="translation"):
        check_trial(GaussianTrial(1.0), make_system(ndim=0), rng)

    def reject(system: System) -> None:
        raise ValueError("custom validator says no")

    trial = CustomTrial(custom_log_ratio, custom_kinetic, np.array([0.6]), validator=reject)
    with pytest.raises(ValueError, match="custom validator says no"):
        check_trial(trial, make_system(rotation=False), rng)
