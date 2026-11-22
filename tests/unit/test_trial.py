"""Tests for the trial wavefunction containers and composition (Phase 4, team A).

The combined kernels are called directly on hand-written terms whose values are chosen so
that each term's contribution can be told apart.
"""

import numpy as np
import pytest
from numba import njit

from helpers.harness import no_new_compilation
from pigs.boundary import OpenBoundary, PeriodicBox
from pigs.dof import LinearRotor, Translation
from pigs.system import System
from pigs.trial import ConstantTrial, CustomTrial, TrialWavefunction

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


# --- construction -----------------------------------------------------------------------


def test_one_body_only():
    """A one-body term sets has_one_body, not has_pair, and the pair kernels give zero."""
    trial = term_a()
    assert trial.has_one_body
    assert not trial.has_pair
    assert one(trial) == pytest.approx(0.6)
    assert pair(trial, X) == 0.0
    laps, *_ = pair_derivs(trial, X)
    assert laps == (0.0, 0.0, 0.0)


def test_pair_only():
    """A pair term sets has_pair, not has_one_body, and the one-body kernels give zero."""
    trial = term_p()
    assert trial.has_pair
    assert not trial.has_one_body
    assert pair(trial, X) == pytest.approx(1.5)
    assert one(trial) == 0.0
    laps, *_ = one_derivs(trial)
    assert laps == (0.0, 0.0)


def test_both_kinds_and_terms_tuple():
    """One term can hold all four functions; terms, params and name are stored."""
    params = np.array([2.0])
    trial = TrialWavefunction(
        f_x0, f_x0_derivs, w_dr0, w_dr0_derivs, params=params, name="both", cutoff=3.0
    )
    assert trial.has_one_body
    assert trial.has_pair
    assert trial.name == "both"
    assert trial.params is params
    (term,) = trial.terms
    assert term.one_body is f_x0
    assert term.one_body_derivs is f_x0_derivs
    assert term.pair is w_dr0
    assert term.pair_derivs is w_dr0_derivs
    assert (term.cutoff, term.name) == (3.0, "both")
    assert one(trial) == pytest.approx(0.6)
    assert pair(trial, X) == pytest.approx(0.6)


def test_empty_trial_is_one():
    """TrialWavefunction() has no terms: zero values, nothing added, always valid."""
    trial = TrialWavefunction()
    assert trial.terms == ()
    assert not trial.has_one_body
    assert not trial.has_pair
    assert trial.params is None
    assert one(trial) == 0.0
    assert pair(trial, X) == 0.0
    laps, gx, gu = one_derivs(trial, np.full(2, 1.5), np.full(3, 2.5))
    assert laps == (0.0, 0.0)
    assert (gx == 1.5).all()
    assert (gu == 2.5).all()
    laps, gdr, gui, guj = pair_derivs(trial, X, np.full(2, 1.5), np.full(3, 2.5), np.full(3, 3.5))
    assert laps == (0.0, 0.0, 0.0)
    assert (gdr == 1.5).all()
    assert (gui == 2.5).all()
    assert (guj == 3.5).all()
    trial.validate(System(2, translation=Translation(2, 1.0, PeriodicBox(4.0))))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"one_body": f_x0},
        {"one_body_derivs": f_x0_derivs},
        {"pair": w_dr0},
        {"pair_derivs": w_dr0_derivs},
    ],
)
def test_value_and_derivative_come_together(kwargs):
    """A value function without its derivative function, or the reverse, is a ValueError."""
    with pytest.raises(ValueError):
        TrialWavefunction(**kwargs)


@pytest.mark.parametrize("arg", ["one_body", "one_body_derivs", "pair", "pair_derivs"])
def test_non_dispatcher_raises_naming_function(arg):
    """Each of the four TrialWavefunction functions must be a dispatcher (TypeError)."""
    kwargs = {
        "one_body": f_x0,
        "one_body_derivs": f_x0_derivs,
        "pair": w_dr0,
        "pair_derivs": w_dr0_derivs,
    }
    kwargs[arg] = not_njit
    with pytest.raises(TypeError, match="not_njit"):
        TrialWavefunction(**kwargs)


@pytest.mark.parametrize("cutoff", [-1.0, 0.0, float("nan"), -INF])
def test_bad_cutoff_raises(cutoff):
    """The cutoff must be > 0; NaN raises too."""
    with pytest.raises(ValueError, match="cutoff"):
        TrialWavefunction(pair=w_dr0, pair_derivs=w_dr0_derivs, cutoff=cutoff)


def test_finite_cutoff_needs_pair_term():
    """A finite cutoff without a pair term is a ValueError; with one it is accepted."""
    with pytest.raises(ValueError, match="cutoff"):
        TrialWavefunction(one_body=f_x0, one_body_derivs=f_x0_derivs, cutoff=1.0)
    with pytest.raises(ValueError, match="cutoff"):
        TrialWavefunction(cutoff=1.0)
    TrialWavefunction(pair=w_dr0, pair_derivs=w_dr0_derivs, cutoff=1.0)


# --- combined kernels ---------------------------------------------------------------------


def test_sum_values_use_each_terms_params():
    """Combined values are summed and term k receives params[k]."""
    a, b = term_a(2.0), term_b(3.0)
    total = a * b
    assert isinstance(total.params, tuple)
    assert total.params[0] is a.params
    assert total.params[1] is b.params
    assert one(total) == pytest.approx(2.0 * 0.3 + 3.0 * -0.4)
    p, q = term_p(5.0), term_p(7.0)
    both = p * q
    assert pair(both, X) == pytest.approx(12.0 * 0.3)
    mixed = a * p * b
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


def test_pair_derivs_accumulate_and_sum_laplacians():
    """The pair derivs add into all three buffers and sum the three Laplacians."""
    total = term_p(5.0) * term_p(7.0)
    gdr = np.array([100.0, 200.0])
    gui = np.array([1000.0, 2000.0, 3000.0])
    guj = np.array([4000.0, 5000.0, 6000.0])
    laps, gdr, gui, guj = pair_derivs(total, X, gdr, gui, guj)
    assert laps == (pytest.approx(36.0), pytest.approx(48.0), pytest.approx(60.0))
    np.testing.assert_allclose(gdr, [112.0, 200.0])
    np.testing.assert_allclose(gui, [1012.0, 2000.0, 3000.0])
    np.testing.assert_allclose(guj, [4000.0, 5024.0, 6000.0])


def test_single_term_derivs_add_to_prefilled_buffers():
    """A single term's derivs are added to, not overwritten (no combination involved)."""
    laps, gx, gu = one_derivs(term_a(2.0), np.array([1.0, 1.0]), np.array([1.0, 1.0, 1.0]))
    assert laps == (4.0, 6.0)
    np.testing.assert_allclose(gx, [3.0, 1.0])
    np.testing.assert_allclose(gu, [1.0, 1.0, 3.0])


def test_pair_cutoff_both_sides_and_user_function_not_called():
    """Within the cutoff (inclusive) the term is evaluated; beyond it the value is exactly 0
    and the derivs add nothing, without calling the user function (which returns NaN there)."""
    trial = TrialWavefunction(
        pair=w_far_nan, pair_derivs=w_far_nan_derivs, params=np.array([7.0]), cutoff=1.0
    )
    inside = np.array([0.6, 0.6])
    on_boundary = np.array([1.0, 0.0])
    outside = np.array([1.2, 0.0])  # beyond the cutoff 1.0, but inside the NaN radius 1.5
    far = np.array([2.0, 1.0])  # beyond the NaN radius too
    for dr in (inside, on_boundary):
        assert pair(trial, dr) == 7.0
        laps, gdr, _, _ = pair_derivs(trial, dr)
        assert laps == (7.0, 14.0, 21.0)
        assert gdr[0] == 7.0
    for dr in (outside, far, -far):
        assert pair(trial, dr) == 0.0
        laps, gdr, gui, guj = pair_derivs(trial, dr, np.full(2, 9.0))
        assert laps == (0.0, 0.0, 0.0)
        np.testing.assert_array_equal(gdr, [9.0, 9.0])
        assert not gui.any()
        assert not guj.any()


def test_cutoff_applies_per_term():
    """In a product each pair term uses its own cutoff; the one-body terms have none."""
    short = TrialWavefunction(
        pair=w_dr0, pair_derivs=w_dr0_derivs, params=np.array([5.0]), cutoff=1.0
    )
    unbounded = term_p(7.0)
    total = short * unbounded
    near = np.array([0.5, 0.0])
    far = np.array([3.0, 0.0])
    assert pair(total, near) == pytest.approx(12.0 * 0.5)
    assert pair(total, far) == pytest.approx(7.0 * 3.0)
    laps, gdr, _, _ = pair_derivs(total, far)
    assert laps == (pytest.approx(21.0), pytest.approx(28.0), pytest.approx(35.0))
    assert gdr[0] == pytest.approx(7.0)


# --- products ------------------------------------------------------------------------------


def test_product_of_three_is_flat_and_associative():
    """(A*B)*C and A*(B*C) both have three terms and a flat params tuple."""
    a, b, c = term_a(1.0), term_a(2.0), term_a(4.0)
    for total in ((a * b) * c, a * (b * c)):
        assert len(total.terms) == 3
        assert len(total.params) == 3
        assert one(total) == pytest.approx(7.0 * 0.3)
        laps, gx, _ = one_derivs(total)
        assert laps[0] == pytest.approx(14.0)
        assert gx[0] == pytest.approx(7.0)


def test_product_keeps_each_terms_declaration():
    """Cutoffs and names stay with their term; the product itself is unnamed."""
    a = term_p(1.0, cutoff=1.5, name="short")
    b = term_p(1.0, name="long")
    total = a * b
    assert [(t.cutoff, t.name) for t in total.terms] == [(1.5, "short"), (INF, "long")]
    assert total.name is None


def test_constant_trial_is_the_identity():
    """ConstantTrial() has no terms and params None, and is neutral in a product."""
    const = ConstantTrial()
    assert isinstance(const, TrialWavefunction)
    assert const.terms == ()
    assert const.params is None
    assert const.name == "ConstantTrial"
    assert one(const) == 0.0
    a = term_a(2.0)
    for total in (const * a, a * const):
        assert len(total.terms) == 1
        assert one(total) == pytest.approx(0.6)
        laps, gx, _ = one_derivs(total)
        assert laps == (4.0, 6.0)
        assert gx[0] == 2.0
    both = const * a * term_b(3.0)
    assert len(both.terms) == 2
    assert one(both) == pytest.approx(0.6 - 1.2)


def test_multiplying_by_other_types_raises():
    """A CustomTrial (either side) or any other object cannot be multiplied in."""
    custom = _custom()
    a = term_a()
    with pytest.raises(TypeError):
        a * custom  # type: ignore[operator]  # the error is the point
    with pytest.raises(TypeError):
        custom * a  # type: ignore[operator]  # the error is the point
    with pytest.raises(TypeError):
        a * 2.0  # type: ignore[operator]  # the error is the point


def test_params_change_without_recompile():
    """params are runtime arguments: reassigning them recompiles no combined kernel."""
    a = term_a(2.0)
    total = term_a(2.0) * term_b(3.0) * term_p(5.0)
    for t in (a, total):
        one(t)
        one_derivs(t)
        pair(t, X)
        pair_derivs(t, X)
    kernels = (
        a.one_body,
        a.one_body_derivs,
        total.one_body,
        total.one_body_derivs,
        total.pair,
        total.pair_derivs,
    )
    with no_new_compilation(*kernels):
        a.params = np.array([4.0])
        assert one(a) == pytest.approx(1.2)
        one_derivs(a)
        total.params = (np.array([1.0]), np.array([1.0]), np.array([1.0]))
        assert one(total) == pytest.approx(0.3 - 0.4)
        assert pair(total, X) == pytest.approx(0.3)
        one_derivs(total)
        pair_derivs(total, X)


def test_combined_kernels_callable_from_njit():
    """The combined kernels can be called from other compiled code."""
    total = term_a(2.0) * term_p(5.0)
    one_body, pair_kernel = total.one_body, total.pair

    @njit(nogil=True)
    def both(x, u, params):
        return one_body(x, u, 0, 0, params) + pair_kernel(x, u, u, 0, 1, 0, 0, params)

    assert both(X, U, total.params) == pytest.approx(0.6 + 1.5)


# --- validate ------------------------------------------------------------------------------


def periodic(length=10.0, n=2):
    return System(n, translation=Translation(2, 1.0, PeriodicBox(length)))


def test_validate_open_box_accepts_anything():
    """With an open boundary there is no cutoff limit."""
    system = System(2, translation=Translation(2, 1.0, OpenBoundary()))
    term_p().validate(system)
    term_p(cutoff=1e9).validate(system)


def test_validate_periodic_pair_cutoff_limit():
    """A pair term needs cutoff <= L_min/2; the message names the term and the limit, and
    an unbounded pair term is rejected."""
    system = periodic(10.0)
    term_p(cutoff=5.0).validate(system)
    term_p(cutoff=4.9).validate(system)
    with pytest.raises(ValueError, match=r"cutoff.*5\.0"):
        term_p(cutoff=5.1).validate(system)
    with pytest.raises(ValueError, match="'jastrow'"):
        term_p(name="jastrow").validate(system)
    with pytest.raises(ValueError, match="cutoff"):
        (term_a() * term_p()).validate(system)
    with pytest.raises(ValueError, match="cutoff"):
        (term_p(cutoff=1.0) * term_p()).validate(system)


def test_validate_periodic_ignores_one_body_and_rotation_only():
    """One-body terms have no cutoff, and without translation there is no limit."""
    term_a().validate(periodic())
    TrialWavefunction().validate(periodic())
    term_p().validate(System(2, rotation=LinearRotor(B=1.0)))


def test_validate_calls_every_validator_in_order():
    """Each term's validator runs, in term order, with the system."""
    calls = []
    a = term_a(validator=lambda s: calls.append(("a", s)))
    b = term_p(cutoff=1.0, validator=lambda s: calls.append(("b", s)))
    c = term_b(validator=lambda s: calls.append(("c", s)))
    system = periodic()
    (a * b * c).validate(system)
    assert calls == [("a", system), ("b", system), ("c", system)]


def test_validate_propagates_validator_error():
    """An error raised by a composed term's validator reaches the caller."""

    class Rejected(Exception):
        pass

    def reject(system):
        raise Rejected("no rotation")

    with pytest.raises(Rejected, match="no rotation"):
        (term_a() * term_b(validator=reject)).validate(periodic())


# --- CustomTrial ---------------------------------------------------------------------------


@njit(nogil=True)
def custom_log_ratio(x_end, u_end, p, xp, up, species, params, work):
    return 0.0


@njit(nogil=True)
def custom_kinetic(x_end, u_end, lam, B, species, params):
    return 0.0


def _custom(**kw):
    return CustomTrial(custom_log_ratio, custom_kinetic, **kw)


def test_custom_trial_container():
    """CustomTrial stores the kernels, params and name; params and name default to None."""
    params = np.array([1.0])
    custom = CustomTrial(custom_log_ratio, custom_kinetic, params=params, name="c")
    assert custom.log_ratio is custom_log_ratio
    assert custom.kinetic_local is custom_kinetic
    assert custom.params is params
    assert custom.name == "c"
    default = _custom()
    assert default.params is None
    assert default.name is None
    default.validate(periodic())


@pytest.mark.parametrize("which", [0, 1])
def test_custom_trial_rejects_non_dispatchers(which):
    """Both CustomTrial kernels must be dispatchers (TypeError naming the function)."""
    args = [custom_log_ratio, custom_kinetic]
    args[which] = not_njit
    with pytest.raises(TypeError, match="not_njit"):
        CustomTrial(*args)


def test_custom_trial_runs_validator():
    """CustomTrial.validate calls the validator with the system and propagates its error."""
    calls = []
    system = periodic()
    _custom(validator=calls.append).validate(system)
    assert calls == [system]

    def reject(system):
        raise ValueError("unsupported")

    with pytest.raises(ValueError, match="unsupported"):
        _custom(validator=reject).validate(system)
