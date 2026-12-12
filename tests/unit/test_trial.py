"""Trial wavefunctions: containers, composition, cutoffs, validation, and built-in trials."""

import math
from typing import Any

import numpy as np
import pytest
from numba import njit

from helpers.harness import cpp_trial
from helpers.sphere import random_unit
from pigs import OpenBoundary, PairGaussianTrial
from pigs.boundary import PeriodicBox
from pigs.dof import LinearRotor, Translation
from pigs.system import System
from pigs.trial import CustomTrial, TrialWavefunction
from pigs.trial.library import ExponentialTrial, FieldAlignedRotorTrial, GaussianTrial

INF = float("inf")


@njit(nogil=True)
def f_x0(x, u, p, species_p, params):
    return params[0] * x[0]


@njit(nogil=True)
def f_x0_derivs(x, u, p, species_p, params, grad_x, grad_u):
    grad_x[0] += params[0]
    return 2.0 * params[0], 3.0 * params[0]


@njit(nogil=True)
def f_x1(x, u, p, species_p, params):
    return params[0] * x[1]


@njit(nogil=True)
def f_x1_derivs(x, u, p, species_p, params, grad_x, grad_u):
    grad_x[1] += 10.0 * params[0]
    return 5.0 * params[0], 7.0 * params[0]


@njit(nogil=True)
def w_far_nan(dr, ui, uj, i, j, species_i, species_j, params):
    if dr[0] * dr[0] + dr[1] * dr[1] > 2.25:  # a user function that fails beyond r = 1.5
        return np.nan
    return params[0]


@njit(nogil=True)
def w_far_nan_derivs(dr, ui, uj, i, j, species_i, species_j, params, grad_dr, grad_ui, grad_uj):
    if dr[0] * dr[0] + dr[1] * dr[1] > 2.25:
        grad_dr[0] += np.nan
        return np.nan, np.nan, np.nan
    grad_dr[0] += params[0]
    return params[0], 2.0 * params[0], 3.0 * params[0]


@njit(nogil=True)
def custom_log_ratio(x_end, u_end, p, xp, up, species, params, work):
    return 0.0


@njit(nogil=True)
def custom_kinetic(x_end, u_end, lam, B, species, params):
    return 0.0


def not_njit(*args):
    return 0.0


X = np.array([0.3, -0.4])
U = np.array([0.0, 0.6, 0.8])


def term_a(a=2.0, **kw):
    return TrialWavefunction(one_body=f_x0, one_body_derivs=f_x0_derivs, params=np.array([a]), **kw)


def term_b(b=3.0, **kw):
    return TrialWavefunction(one_body=f_x1, one_body_derivs=f_x1_derivs, params=np.array([b]), **kw)


def term_p(c=5.0, **kw):
    return TrialWavefunction(
        pair=w_far_nan, pair_derivs=w_far_nan_derivs, params=np.array([c]), **kw
    )


def periodic(length=10.0, n=2):
    return System(n, translation=Translation(2, 1.0, PeriodicBox(length)))


def test_bad_arguments_raise():
    bad: list[dict[str, Any]] = [{"one_body": f_x0}, {"pair_derivs": w_far_nan_derivs}]
    for kwargs in bad:
        with pytest.raises(ValueError):
            TrialWavefunction(**kwargs)
    good: dict[str, Any] = {
        "one_body": f_x0,
        "one_body_derivs": f_x0_derivs,
        "pair": w_far_nan,
        "pair_derivs": w_far_nan_derivs,
    }
    for arg in good:
        with pytest.raises(TypeError, match="not_njit"):
            TrialWavefunction(**{**good, arg: not_njit})
    with pytest.raises(ValueError, match="cutoff"):
        TrialWavefunction(pair=w_far_nan, pair_derivs=w_far_nan_derivs, cutoff=-1.0)
    with pytest.raises(ValueError, match="cutoff"):  # a finite cutoff needs a pair term
        TrialWavefunction(one_body=f_x0, one_body_derivs=f_x0_derivs, cutoff=1.0)
    with pytest.raises(TypeError, match="not_njit"):
        CustomTrial(not_njit, custom_kinetic)


def test_product_is_flat_routes_params_and_keeps_each_terms_declaration():
    """Term k of a product receives params[k]; values are summed; nested products are flat;
    cutoffs and names are kept per term."""
    a, b = term_a(2.0), term_b(3.0)
    total = a * b
    assert total.params[0] is a.params
    assert total.params[1] is b.params
    assert total.one_body(X, U, 0, 0, total.params) == pytest.approx(2.0 * 0.3 + 3.0 * -0.4)
    gx, gu = np.zeros(2), np.zeros(3)
    laps = total.one_body_derivs(X, U, 0, 0, total.params, gx, gu)
    assert laps == (pytest.approx(2 * 2.0 + 5 * 3.0), pytest.approx(3 * 2.0 + 7 * 3.0))
    np.testing.assert_allclose(gx, [2.0, 30.0])
    assert len(((a * b) * a).terms) == len((a * (b * a)).terms) == 3
    mixed = term_p(1.0, cutoff=1.5, name="short") * term_p(1.0, name="long")
    assert [(t.cutoff, t.name) for t in mixed.terms] == [(1.5, "short"), (INF, "long")]
    assert mixed.name is None


def test_pair_cutoff_skips_the_user_function_beyond_it():
    """Within the cutoff (inclusive) the term is evaluated; beyond it the value is exactly 0
    and the derivs add nothing, without calling the user function (which returns NaN there)."""
    trial = term_p(7.0, cutoff=1.0)
    args = (U, U, 0, 1, 0, 0, trial.params)
    gdr, gui, guj = np.zeros(2), np.zeros(3), np.zeros(3)
    assert trial.pair(np.array([1.0, 0.0]), *args) == 7.0
    assert trial.pair_derivs(np.array([1.0, 0.0]), *args, gdr, gui, guj) == (7.0, 14.0, 21.0)
    assert gdr[0] == 7.0
    far = np.array([1.2, 0.0])
    gdr[:] = 9.0
    assert trial.pair(far, *args) == 0.0
    assert trial.pair_derivs(far, *args, gdr, gui, guj) == (0.0, 0.0, 0.0)
    np.testing.assert_array_equal(gdr, [9.0, 9.0])


def test_validate_periodic_pair_cutoff_limit():
    """A pair term needs cutoff <= L_min/2; the message names the term and the limit, and
    an unbounded pair term is rejected. Rotation-only systems are free."""
    system = periodic(10.0)
    term_p(cutoff=4.9).validate(system)
    with pytest.raises(ValueError, match=r"cutoff.*5\.0"):
        term_p(cutoff=5.1).validate(system)
    with pytest.raises(ValueError, match="'jastrow'"):
        term_p(name="jastrow").validate(system)
    with pytest.raises(ValueError, match="cutoff"):
        (term_p(cutoff=1.0) * term_p()).validate(system)
    term_p().validate(System(2, rotation=LinearRotor(B=1.0)))


def test_validators_are_called_in_order_and_errors_propagate():
    calls = []
    a = term_a(validator=lambda s: calls.append("a"))
    b = term_p(cutoff=1.0, validator=lambda s: calls.append("b"))
    (a * b).validate(periodic())
    assert calls == ["a", "b"]

    def reject(system):
        raise ValueError("no rotation")

    with pytest.raises(ValueError, match="no rotation"):
        (term_a() * term_b(validator=reject)).validate(periodic())
    custom = CustomTrial(custom_log_ratio, custom_kinetic, validator=reject)
    with pytest.raises(ValueError, match="no rotation"):
        custom.validate(periodic())


# ------------------------------------------------------------------ built-in trials

NO_U = np.zeros(0)


def _sys_of(n=2, ndim=2, rotation=False, boundary=None):
    return System(
        n,
        translation=None if ndim == 0 else Translation(ndim, 1.0, boundary),
        rotation=LinearRotor(1.0) if rotation else None,
    )


def _kinetic(kernels, x, u, lam, B):
    return kernels.kinetic_local(x, u, lam, B, np.zeros(len(x), dtype=np.int64))


def _log_ratio(kernels, x, u, p, xp, up):
    return kernels.log_ratio(x, u, p, xp, up, np.zeros(len(x), dtype=np.int64))


def test_builtin_trial_constructors_and_validators():
    for cls in (GaussianTrial, ExponentialTrial):
        for bad in (-0.1, math.nan):
            with pytest.raises(ValueError, match="alpha"):
                cls(bad)
    aligned = FieldAlignedRotorTrial(-2.0, axis=[3.0, 0.0, 4.0])
    assert aligned.params["a"] == -2.0
    np.testing.assert_allclose(aligned.params["axis"], [0.6, 0.0, 0.8])
    with pytest.raises(ValueError, match="axis"):
        FieldAlignedRotorTrial(1.0, axis=[0.0, 0.0, 0.0])
    rotor_only = _sys_of(2, ndim=0, rotation=True)
    for trial in (GaussianTrial(1.0), ExponentialTrial(1.0), PairGaussianTrial(0.2)):
        with pytest.raises(ValueError, match="translational"):
            trial.validate(rotor_only)
        trial.validate(_sys_of(2, ndim=2))
        for boundary in (PeriodicBox(10.0), PeriodicBox([10.0, np.inf])):
            with pytest.raises(ValueError, match="discontinuous at the box edge"):
                trial.validate(_sys_of(2, ndim=2, boundary=boundary))
    FieldAlignedRotorTrial(1.0).validate(_sys_of(2, rotation=True, boundary=PeriodicBox(5.0)))
    with pytest.raises(ValueError, match="rotational"):
        FieldAlignedRotorTrial(1.0).validate(_sys_of(2, ndim=2))
    GaussianTrial(1.0).validate(_sys_of(2, ndim=1))
    with pytest.raises(ValueError, match="kink"):
        ExponentialTrial(1.0).validate(_sys_of(2, ndim=1))


def test_builtin_trials_match_exact_local_energies_and_log_ratios(rng):
    # FieldAlignedRotorTrial
    a, B, n = 1.2, 0.5, 3
    k_rot = cpp_trial(FieldAlignedRotorTrial(a), _sys_of(n, ndim=0, rotation=True))
    x0, u = np.zeros((n, 0)), random_unit(rng, n)
    expected_rot = B * a * sum(2 * ui[2] - a * (1 - ui[2] ** 2) for ui in u)
    assert _kinetic(k_rot, x0, u, np.zeros(n), np.full(n, B)) == pytest.approx(
        expected_rot, rel=1e-12
    )
    up = random_unit(rng)
    assert _log_ratio(k_rot, x0, u, 0, np.zeros(0), up) == pytest.approx(a * (up[2] - u[0, 2]))

    # GaussianTrial: exact 3D harmonic oscillator ground state
    k_trap, lam = 1.7, 0.45
    g_trial = GaussianTrial(math.sqrt(k_trap / (8 * lam)))
    k_g = cpp_trial(g_trial, _sys_of(n, ndim=3))
    x = 2.0 * rng.standard_normal((n, 3))
    v = 0.5 * k_trap * np.sum(x**2)
    assert v + _kinetic(k_g, x, np.zeros((n, 0)), np.full(n, lam), np.zeros(n)) == pytest.approx(
        n * 3 * math.sqrt(lam * k_trap / 2), rel=1e-10
    )
    xp = rng.standard_normal(3)
    assert _log_ratio(k_g, x, np.zeros((n, 0)), 2, xp, NO_U) == pytest.approx(
        -g_trial.params["alpha"] * (xp @ xp - x[2] @ x[2])
    )

    # ExponentialTrial: exact hydrogen-like ground state + origin singularity / lam == 0 skip
    z, lam_h = 2.0, 0.6
    alpha_h = z / (2 * lam_h)
    k_e = cpp_trial(ExponentialTrial(alpha_h), _sys_of(n, ndim=3))
    xh = rng.standard_normal((n, 3))
    vh = -z * np.sum(1 / np.linalg.norm(xh, axis=1))
    assert vh + _kinetic(
        k_e, xh, np.zeros((n, 0)), np.full(n, lam_h), np.zeros(n)
    ) == pytest.approx(-n * lam_h * alpha_h**2, rel=1e-10)

    k_e2 = cpp_trial(ExponentialTrial(0.8), _sys_of(3, ndim=3))
    xo = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    assert _kinetic(k_e2, xo, np.zeros((3, 0)), np.full(3, 0.5), np.zeros(3)) == math.inf
    lam_mix = np.array([0.5, 0.0, 0.25])
    exp_o = sum(lam_mix[i] * (2 * 0.8 / r - 0.8**2) for i, r in ((0, 1.0), (2, 2.0)))
    assert _kinetic(k_e2, xo, np.zeros((3, 0)), lam_mix, np.zeros(3)) == pytest.approx(
        exp_o, rel=1e-12
    )

    # PairGaussianTrial: exact ground state of two coupled 1D oscillators
    gamma, lam_c = 0.7, 0.5
    eta = math.sqrt(1.0 + 2.0 * gamma**2)
    sys_c = System(2, translation=Translation(1, lam_c, OpenBoundary()))
    exact = cpp_trial(GaussianTrial(0.5) * PairGaussianTrial((eta - 1.0) / 4.0), sys_c)
    no_pair = cpp_trial(GaussianTrial(0.5), sys_c)
    lam_arr, b_arr, u0 = np.full(2, lam_c), np.zeros(2), np.zeros((2, 0))
    spread = []
    for _ in range(4):
        xc = 1.5 * rng.standard_normal((2, 1))
        vc = 0.5 * np.sum(xc**2) + 0.5 * gamma**2 * (xc[0, 0] - xc[1, 0]) ** 2
        assert vc + _kinetic(exact, xc, u0, lam_arr, b_arr) == pytest.approx(
            (1.0 + eta) / 2.0, abs=1e-12, rel=0
        )
        spread.append(vc + _kinetic(no_pair, xc, u0, lam_arr, b_arr))
    assert np.ptp(spread) > 1e-3
