"""The trial wavefunction containers: composition, cutoffs, argument checks, validation.

The combined kernels are called directly on hand-written terms whose values are chosen so
that each term's contribution can be told apart.
"""

from typing import Any

import numpy as np
import pytest
from numba import njit

from pigs.boundary import PeriodicBox
from pigs.dof import LinearRotor, Translation
from pigs.system import System
from pigs.trial import CustomTrial, TrialWavefunction

INF = float("inf")


# --- one-body test terms: params = [a] ---------------------------------------------------


@njit(nogil=True)
def f_x0(x, u, p, species_p, params):
    return params[0] * x[0]


@njit(nogil=True)
def f_x0_derivs(x, u, p, species_p, params, grad_x, grad_u):
    grad_x[0] += params[0]
    grad_u[2] += params[0]
    return 2.0 * params[0], 3.0 * params[0]


@njit(nogil=True)
def f_x1(x, u, p, species_p, params):
    return params[0] * x[1]


@njit(nogil=True)
def f_x1_derivs(x, u, p, species_p, params, grad_x, grad_u):
    grad_x[1] += 10.0 * params[0]
    grad_u[1] += 10.0 * params[0]
    return 5.0 * params[0], 7.0 * params[0]


# --- pair test terms: params = [c] -------------------------------------------------------


@njit(nogil=True)
def w_dr0(dr, ui, uj, i, j, species_i, species_j, params):
    return params[0] * dr[0]


@njit(nogil=True)
def w_dr0_derivs(dr, ui, uj, i, j, species_i, species_j, params, grad_dr, grad_ui, grad_uj):
    grad_dr[0] += params[0]
    grad_ui[0] += params[0]
    grad_uj[1] += 2.0 * params[0]
    return 3.0 * params[0], 4.0 * params[0], 5.0 * params[0]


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


def not_njit(*args):
    return 0.0


X = np.array([0.3, -0.4])
U = np.array([0.0, 0.6, 0.8])
UJ = np.array([0.6, 0.0, 0.8])


def one(trial, params=None):
    return trial.one_body(X, U, 0, 0, trial.params if params is None else params)


def one_derivs(trial, gx=None, gu=None):
    gx = np.zeros(2) if gx is None else gx
    gu = np.zeros(3) if gu is None else gu
    laps = trial.one_body_derivs(X, U, 0, 0, trial.params, gx, gu)
    return laps, gx, gu


def pair(trial, dr):
    return trial.pair(dr, U, UJ, 0, 1, 0, 0, trial.params)


def pair_derivs(trial, dr, gdr=None, gui=None, guj=None):
    gdr = np.zeros(2) if gdr is None else gdr
    gui = np.zeros(3) if gui is None else gui
    guj = np.zeros(3) if guj is None else guj
    laps = trial.pair_derivs(dr, U, UJ, 0, 1, 0, 0, trial.params, gdr, gui, guj)
    return laps, gdr, gui, guj


def term_a(a=2.0, **kw):
    return TrialWavefunction(one_body=f_x0, one_body_derivs=f_x0_derivs, params=np.array([a]), **kw)


def term_b(b=3.0, **kw):
    return TrialWavefunction(one_body=f_x1, one_body_derivs=f_x1_derivs, params=np.array([b]), **kw)


def term_p(c=5.0, **kw):
    return TrialWavefunction(pair=w_dr0, pair_derivs=w_dr0_derivs, params=np.array([c]), **kw)


def test_one_body_only_and_empty_trials():
    """A one-body term has no pair part (zero values, nothing added); TrialWavefunction() is
    all zeros and leaves the buffers untouched."""
    trial = term_a()
    assert trial.has_one_body
    assert not trial.has_pair
    assert one(trial) == pytest.approx(0.6)
    assert pair(trial, X) == 0.0
    laps, *_ = pair_derivs(trial, X)
    assert laps == (0.0, 0.0, 0.0)
    empty = TrialWavefunction()
    assert empty.terms == ()
    assert one(empty) == pair(empty, X) == 0.0
    laps, gx, gu = one_derivs(empty, np.full(2, 1.5), np.full(3, 2.5))
    assert laps == (0.0, 0.0)
    assert (gx == 1.5).all()
    assert (gu == 2.5).all()
    empty.validate(System(2, translation=Translation(2, 1.0, PeriodicBox(4.0))))


def test_bad_arguments_raise():
    """Value without derivative (or the reverse), non-dispatchers, bad cutoffs."""
    value_without_derivative: list[dict[str, Any]] = [
        {"one_body": f_x0},
        {"one_body_derivs": f_x0_derivs},
        {"pair": w_dr0},
        {"pair_derivs": w_dr0_derivs},
    ]
    for kwargs in value_without_derivative:
        with pytest.raises(ValueError):
            TrialWavefunction(**kwargs)
    good: dict[str, Any] = {
        "one_body": f_x0,
        "one_body_derivs": f_x0_derivs,
        "pair": w_dr0,
        "pair_derivs": w_dr0_derivs,
    }
    for arg in good:
        with pytest.raises(TypeError, match="not_njit"):
            TrialWavefunction(**{**good, arg: not_njit})
    for cutoff in (-1.0, 0.0, float("nan"), -INF):
        with pytest.raises(ValueError, match="cutoff"):
            TrialWavefunction(pair=w_dr0, pair_derivs=w_dr0_derivs, cutoff=cutoff)
    with pytest.raises(ValueError, match="cutoff"):  # a finite cutoff needs a pair term
        TrialWavefunction(one_body=f_x0, one_body_derivs=f_x0_derivs, cutoff=1.0)
    with pytest.raises(TypeError, match="not_njit"):
        CustomTrial(not_njit, custom_kinetic)
    with pytest.raises(TypeError, match="not_njit"):
        CustomTrial(custom_log_ratio, not_njit)


# --- combined kernels ---------------------------------------------------------------------


def test_sum_values_use_each_terms_params():
    """Combined values are summed and term k receives params[k]."""
    a, b = term_a(2.0), term_b(3.0)
    total = a * b
    assert isinstance(total.params, tuple)
    assert total.params[0] is a.params
    assert total.params[1] is b.params
    assert one(total) == pytest.approx(2.0 * 0.3 + 3.0 * -0.4)
    both = term_p(5.0) * term_p(7.0)
    assert pair(both, X) == pytest.approx(12.0 * 0.3)
    mixed = a * term_p(5.0) * b
    assert one(mixed) == pytest.approx(0.6 - 1.2)
    assert pair(mixed, X) == pytest.approx(1.5)


def test_one_body_derivs_accumulate_and_sum_laplacians():
    """Gradients are added to a pre-filled buffer by every term; Laplacians are summed."""
    total = term_a(2.0) * term_b(3.0)
    gx = np.array([100.0, 200.0])
    gu = np.array([1000.0, 2000.0, 3000.0])
    laps, gx, gu = one_derivs(total, gx, gu)
    assert laps == (pytest.approx(2 * 2.0 + 5 * 3.0), pytest.approx(3 * 2.0 + 7 * 3.0))
    np.testing.assert_allclose(gx, [100.0 + 2.0, 200.0 + 30.0])
    np.testing.assert_allclose(gu, [1000.0, 2000.0 + 30.0, 3000.0 + 2.0])


def test_pair_cutoff_both_sides_and_user_function_not_called():
    """Within the cutoff (inclusive) the term is evaluated; beyond it the value is exactly 0
    and the derivs add nothing, without calling the user function (which returns NaN there)."""
    trial = TrialWavefunction(
        pair=w_far_nan, pair_derivs=w_far_nan_derivs, params=np.array([7.0]), cutoff=1.0
    )
    for dr in (np.array([0.6, 0.6]), np.array([1.0, 0.0])):
        assert pair(trial, dr) == 7.0
        laps, gdr, _, _ = pair_derivs(trial, dr)
        assert laps == (7.0, 14.0, 21.0)
        assert gdr[0] == 7.0
    for dr in (np.array([1.2, 0.0]), np.array([2.0, 1.0])):
        assert pair(trial, dr) == 0.0
        laps, gdr, gui, guj = pair_derivs(trial, dr, np.full(2, 9.0))
        assert laps == (0.0, 0.0, 0.0)
        np.testing.assert_array_equal(gdr, [9.0, 9.0])
        assert not gui.any()
        assert not guj.any()


# --- products ------------------------------------------------------------------------------


def test_product_of_three_is_flat_and_keeps_each_terms_declaration():
    a, b, c = term_a(1.0), term_a(2.0), term_a(4.0)
    for total in ((a * b) * c, a * (b * c)):
        assert len(total.terms) == 3
        assert len(total.params) == 3
        assert one(total) == pytest.approx(7.0 * 0.3)
    total = term_p(1.0, cutoff=1.5, name="short") * term_p(1.0, name="long")
    assert [(t.cutoff, t.name) for t in total.terms] == [(1.5, "short"), (INF, "long")]
    assert total.name is None


# --- validate ------------------------------------------------------------------------------


def periodic(length=10.0, n=2):
    return System(n, translation=Translation(2, 1.0, PeriodicBox(length)))


def test_validate_periodic_pair_cutoff_limit():
    """A pair term needs cutoff <= L_min/2; the message names the term and the limit, and
    an unbounded pair term is rejected. One-body terms and rotation-only systems are free."""
    system = periodic(10.0)
    term_p(cutoff=4.9).validate(system)
    with pytest.raises(ValueError, match=r"cutoff.*5\.0"):
        term_p(cutoff=5.1).validate(system)
    with pytest.raises(ValueError, match="'jastrow'"):
        term_p(name="jastrow").validate(system)
    with pytest.raises(ValueError, match="cutoff"):
        (term_p(cutoff=1.0) * term_p()).validate(system)
    term_a().validate(system)
    term_p().validate(System(2, rotation=LinearRotor(B=1.0)))


def test_validate_calls_every_validator_in_order_and_propagates_errors():
    calls = []
    a = term_a(validator=lambda s: calls.append(("a", s)))
    b = term_p(cutoff=1.0, validator=lambda s: calls.append(("b", s)))
    c = term_b(validator=lambda s: calls.append(("c", s)))
    system = periodic()
    (a * b * c).validate(system)
    assert calls == [("a", system), ("b", system), ("c", system)]

    def reject(system):
        raise ValueError("no rotation")

    with pytest.raises(ValueError, match="no rotation"):
        (term_a() * term_b(validator=reject)).validate(system)
    with pytest.raises(ValueError, match="no rotation"):
        _custom(validator=reject).validate(system)


# --- CustomTrial ---------------------------------------------------------------------------


@njit(nogil=True)
def custom_log_ratio(x_end, u_end, p, xp, up, species, params, work):
    return 0.0


@njit(nogil=True)
def custom_kinetic(x_end, u_end, lam, B, species, params):
    return 0.0


def _custom(**kw):
    return CustomTrial(custom_log_ratio, custom_kinetic, **kw)
