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
