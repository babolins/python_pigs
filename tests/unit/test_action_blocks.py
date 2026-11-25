"""Tests for the factored block numerics of the extrapolated action: ``log_shape`` and
``block_log_weight`` in ``pigs.action.extrapolated``.

References: ``log_shape`` is compared with a 60-digit decimal evaluation of ``ln f`` (local
helper below, unbounded exponent range); ``block_log_weight`` with
``extrapolated_log_weight_exact`` from ``tests/helpers/reference.py``.

Tolerances follow from float64 rounding: absolute budget ``32 eps * (scale + 1) * cond``,
where ``scale`` is ``tau * sum|V|`` over the slices involved (``|x| + |y|`` for
``log_shape``) and ``cond = sum|terms| / |f|`` is the conditioning of ``ln f`` near its
sign change. Points with ``cond > 1e6`` are skipped except in the sign tests.

C++ API relied on (``pigs._core.testing``, mirroring the Numba kernels argument for argument;
arrays are C-contiguous float64, ints are Python ints; ``ok`` is a Python ``bool``):

* ``PrimitiveAction(tau, n_slices)`` with methods ``log_ratio_coarse(v_old, v_new, s0, s1, k)
  -> float``, ``log_ratio_full(v_old, v_new, s0, s1) -> (float, bool)`` (always ``ok = True``),
  ``coarse_dominated(v_old, v_new, s0, s1) -> bool`` (always ``False``).
* ``ExtrapolatedAction(tau, n_slices, raise_on_negative)`` with the same three methods.
* ``log_shape(x, y) -> (float, bool)``, ``block_log_weight(v, i, tau) -> (float, bool)``,
  ``block_coarse_dominated(v, i, tau) -> bool``.

Errors: bad range (``0 <= s0 <= s1 <= M - 1`` violated), misalignment ``(s1 - s0) % 2**k`` or
``k < 0`` raise ``ValueError``; a non-positive old weight raises ``RuntimeError`` whose message
contains "current configuration" and the block's first and last slice; a non-positive proposal
under ``raise_on_negative`` raises ``RuntimeError`` containing "negative_policy='raise'".
Deterministic results agree with Numba to 1e-12 relative (``ok`` flags and ``-inf`` exactly).
"""

import decimal
import importlib
import itertools
import math
from decimal import Decimal

import numpy as np
import pytest

from helpers.harness import BACKENDS
from helpers.reference import extrapolated_log_weight_exact
from pigs.action import extrapolated

EPS = float(np.finfo(np.float64).eps)
_C = (Decimal(64) / 45, Decimal(-4) / 9, Decimal(1) / 45)


def _impl(backend, name):
    """``name`` from ``pigs.action.extrapolated`` (Numba) or ``pigs._core.testing`` (C++)."""
    if backend == "numba":
        return getattr(extrapolated, name)
    return getattr(importlib.import_module("pigs._core").testing, name)


def log_shape(backend, x, y):
    return _impl(backend, "log_shape")(x, y)


def block_log_weight(backend, v, i, tau):
    return _impl(backend, "block_log_weight")(v, i, tau)


# ------------------------------------------------------------- decimal references


def _shape_ref(x: float, y: float) -> tuple[Decimal, Decimal]:
    """``(f, sum |terms|)`` for ``f = 64/45 - 4/9 e^x + 1/45 e^y``, in decimal."""
    with decimal.localcontext() as ctx:
        ctx.prec = 60
        ctx.Emax = decimal.MAX_EMAX
        ctx.Emin = decimal.MIN_EMIN
        terms = (
            _C[0],
            _C[1] * Decimal(x).exp(),
            _C[2] * Decimal(y).exp(),
        )
        return sum(terms, Decimal(0)), sum((abs(t) for t in terms), Decimal(0))


def _shape_ln(x: float, y: float) -> tuple[float, float] | None:
    """``(ln f, cond)`` as floats, or ``None`` if ``f <= 0``."""
    f, s = _shape_ref(x, y)
    if f <= 0:
        return None
    with decimal.localcontext() as ctx:
        ctx.prec = 60
        ctx.Emax = decimal.MAX_EMAX
        ctx.Emin = decimal.MIN_EMIN
        return float(f.ln()), float(s / f)


def _block_cond(v: np.ndarray, tau: float) -> float:
    """``sum|terms| / |w|`` of the block weight (conditioning near ``w = 0``)."""
    with decimal.localcontext() as ctx:
        ctx.prec = 60
        ctx.Emax = decimal.MAX_EMAX
        ctx.Emin = decimal.MIN_EMIN
        t = Decimal(tau)
        v0, v1, v2, v3, v4 = (Decimal(float(x)) for x in v)
        a = (v0 + v4) / 2 + v1 + v2 + v3
        b = v0 + 2 * v2 + v4
        c = 2 * (v0 + v4)
        # Factor out the smallest exponent so that nothing under/overflows.
        m = min(a, b, c)
        terms = [k * (-t * (e - m)).exp() for k, e in zip(_C, (a, b, c), strict=True)]
        w = sum(terms, Decimal(0))
        return float(sum((abs(q) for q in terms), Decimal(0)) / abs(w)) if w != 0 else math.inf


def _ref(v: np.ndarray, tau: float) -> float | None:
    r = extrapolated_log_weight_exact(v, tau)
    return None if r is None else float(r)


def _budget(v: np.ndarray, tau: float, cond: float = 1.0) -> float:
    """Absolute tolerance for a block log weight (see module docstring)."""
    return 32 * EPS * (tau * float(np.sum(np.abs(v))) + 1.0) * max(cond, 1.0)


# ------------------------------------------------------------- log_shape

_X_GRID = [*np.linspace(-50.0, 50.0, 21), -1e6, -700.0, 700.0, 1e6, 0.3, -0.7]


@pytest.mark.parametrize("backend", BACKENDS)
def test_log_shape_matches_decimal_on_grid(backend):
    """log_shape equals the decimal ln f over x, y in [-50, 50] and at +-700, +-1e6."""
    n_checked = 0
    for x, y in itertools.product(_X_GRID, _X_GRID):
        x, y = float(x), float(y)
        ref = _shape_ln(x, y)
        if ref is None or ref[1] > 1e6:
            continue
        ln_f, cond = ref
        got, ok = log_shape(backend, x, y)
        assert ok, (x, y)
        assert math.isfinite(got), (x, y)
        # Budget: 32 eps (|x| + |y| + 1) cond; the |x|, |y| terms cover the factored-out exponent.
        assert abs(got - ln_f) <= 32 * EPS * (abs(x) + abs(y) + 1.0) * max(
            cond, 1.0
        ) + 32 * EPS * abs(ln_f), (
            x,
            y,
            got,
            ln_f,
        )
        n_checked += 1
    assert n_checked > 200


@pytest.mark.parametrize("backend", BACKENDS)
def test_log_shape_sign_agrees_with_f_on_grid(backend):
    """ok is True exactly when decimal f > 0, and f <= 0 gives exactly (-inf, False)."""
    n_neg = n_pos = 0
    for x, y in itertools.product(_X_GRID, _X_GRID):
        x, y = float(x), float(y)
        f, s = _shape_ref(x, y)
        if abs(f) < Decimal("1e-6") * s:
            continue  # too close to the sign change for a float evaluation to be decisive
        got, ok = log_shape(backend, x, y)
        if f > 0:
            assert ok and math.isfinite(got), (x, y)
            n_pos += 1
        else:
            assert (got, ok) == (-math.inf, False), (x, y)
            n_neg += 1
    assert n_neg > 20
    assert n_pos > 20


@pytest.mark.parametrize("backend", BACKENDS)
def test_log_shape_sign_just_either_side_of_zero(backend):
    """Across the root of f (y = 0, e^x = 13/4) ok flips from True to False."""
    x0 = math.log(3.25)  # f(x0, 0) = 64/45 - 4/9 * 13/4 + 1/45 = 0
    for dx in (-1e-3, -1e-4):
        got, ok = log_shape(backend, x0 + dx, 0.0)
        assert ok and math.isfinite(got)
    for dx in (1e-3, 1e-4):
        assert log_shape(backend, x0 + dx, 0.0) == (-math.inf, False)


@pytest.mark.parametrize("backend", BACKENDS)
def test_log_shape_origin_and_far_negative(backend):
    """f(0, 0) = 1 gives ln f = 0, and x, y -> -inf gives ln(64/45)."""
    got, ok = log_shape(backend, 0.0, 0.0)
    assert ok
    assert got == pytest.approx(0.0, abs=64 * EPS)  # a few roundings of 64/45 - 4/9 + 1/45
    got, ok = log_shape(backend, -1e6, -1e6)
    assert ok
    assert got == pytest.approx(math.log(64 / 45), abs=4 * EPS)


@pytest.mark.parametrize("backend", BACKENDS)
def test_log_shape_no_overflow_when_exp_would_overflow(backend):
    """Positive f with one huge exponent stays finite: y = 1e6 gives ln f = y - ln 45."""
    got, ok = log_shape(backend, 0.0, 1e6)
    assert ok
    assert got == pytest.approx(1e6 - math.log(45), abs=32 * EPS * 1e6)
    # e^x ~ e^y overflow together, with f > 0 because the y term dominates.
    got, ok = log_shape(backend, 700.0, 800.0)
    ref = _shape_ln(700.0, 800.0)
    assert ref is not None
    assert ok
    assert got == pytest.approx(ref[0], abs=32 * EPS * 1500.0 * ref[1])


@pytest.mark.parametrize("backend", BACKENDS)
def test_log_shape_negative_returns_exactly_minus_inf(backend):
    """A negative f (x = 5, y = 0) returns exactly (-inf, False), not NaN."""
    got, ok = log_shape(backend, 5.0, 0.0)
    assert got == -math.inf
    assert ok is False
    got, ok = log_shape(backend, 1e6, 1e6)  # -19/45 e^1e6 < 0, would overflow if evaluated directly
    assert got == -math.inf
    assert ok is False


# ------------------------------------------------------------- block_log_weight


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("value", [0.0, 1.0, -1.0, 1e3, -1e3, 1e8, -1e8])
@pytest.mark.parametrize("tau", [0.01, 0.3])
def test_constant_potential_gives_minus_four_tau_v(backend, value, tau):
    """A block of constant V has ln w = -4 tau V to rounding."""
    v = np.full(5, value)
    got, ok = block_log_weight(backend, v, 0, tau)
    assert ok
    # Budget: 32 eps (tau * 5|V| + 1); ln f = 0 up to a few roundings.
    assert got == pytest.approx(-4 * tau * value, abs=_budget(v, tau), rel=0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_random_moderate_blocks_match_exact_reference(backend):
    """On random moderate blocks block_log_weight equals the decimal reference, sign included."""
    rng = np.random.default_rng(20240511)
    n_checked = 0
    for _ in range(300):
        tau = float(rng.uniform(0.01, 0.8))
        v = rng.uniform(-8.0, 8.0, size=5)
        cond = _block_cond(v, tau)
        if cond > 1e6:
            continue
        ref = _ref(v, tau)
        got, ok = block_log_weight(backend, v, 0, tau)
        if ref is None:
            assert (got, ok) == (-math.inf, False)
        else:
            assert ok
            assert got == pytest.approx(ref, abs=_budget(v, tau, cond), rel=0)
        n_checked += 1
    assert n_checked > 250


@pytest.mark.parametrize("backend", BACKENDS)
def test_random_blocks_with_negative_weight_are_found(backend):
    """Strongly varying random blocks include negative weights, and ok follows the reference."""
    rng = np.random.default_rng(7)
    n_neg = n_pos = 0
    for _ in range(300):
        tau = 0.5
        v = rng.uniform(0.0, 40.0, size=5)
        if _block_cond(v, tau) > 1e6:
            continue
        ref = _ref(v, tau)
        got, ok = block_log_weight(backend, v, 0, tau)
        assert ok == (ref is not None)
        if ref is None:
            assert got == -math.inf
            n_neg += 1
        else:
            assert got == pytest.approx(ref, abs=_budget(v, tau, _block_cond(v, tau)), rel=0)
            n_pos += 1
    assert n_neg > 5
    assert n_pos > 5


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("offset", [1e8, -1e8])
def test_common_large_offset_matches_exact_reference(backend, offset):
    """Blocks at a common offset of +-1e8 (with O(1) structure) match the decimal reference."""
    rng = np.random.default_rng(11)
    tau = 0.01
    n_checked = 0
    for _ in range(40):
        # Multiples of 1/8 so that offset + structure is exactly representable.
        v = offset + np.round(rng.uniform(-40.0, 40.0, size=5) * 8) / 8
        cond = _block_cond(v, tau)
        if cond > 1e6:
            continue
        ref = _ref(v, tau)
        got, ok = block_log_weight(backend, v, 0, tau)
        assert ok == (ref is not None)
        if ref is not None:
            # Budget: 32 eps (tau * sum|V| + 1) cond, tau sum|V| ~ 5e6.
            assert got == pytest.approx(ref, abs=_budget(v, tau, cond), rel=0)
            n_checked += 1
    assert n_checked > 20


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("scale", [1e3, 1e5, 1e8])
def test_underflowing_direct_form_is_still_finite_and_exact(backend, scale):
    """Large tau V (e^{-tau a} underflows to 0 in the direct form) still matches the reference."""
    tau = 1.0
    rng = np.random.default_rng(int(scale))
    n_checked = 0
    for _ in range(20):
        v = scale + np.round(rng.uniform(-1.0, 1.0, size=5) * 8) / 8
        assert tau * (v[0] + v[4]) / 2 + tau * (v[1] + v[2] + v[3]) > 745  # direct exp underflows
        cond = _block_cond(v, tau)
        if cond > 1e6:
            continue
        ref = _ref(v, tau)
        got, ok = block_log_weight(backend, v, 0, tau)
        assert ok == (ref is not None)
        if ref is not None:
            assert math.isfinite(got)
            assert got == pytest.approx(ref, abs=_budget(v, tau, cond), rel=0)
            n_checked += 1
    assert n_checked > 5


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("big", [1e3, 1e6, 1e8])
@pytest.mark.parametrize("base", [0.0, 0.5])
def test_hard_core_bead_at_each_interior_position(backend, big, base):
    """A huge V at slice i+1 or i+3 gives a negative weight; at i+2 a finite positive one."""
    tau = 0.01
    expected_ok = {1: False, 2: True, 3: False}
    for pos in (1, 2, 3):
        v = np.full(5, base)
        v[pos] = big
        ref = _ref(v, tau)
        # The decimal reference decides which positions are valid (checked, not assumed).
        assert (ref is not None) == expected_ok[pos]
        got, ok = block_log_weight(backend, v, 0, tau)
        assert ok == expected_ok[pos], pos
        if ref is None:
            assert got == -math.inf
        else:
            assert math.isfinite(got)
            # Budget: 32 eps (tau * sum|V| + 1); cancellation -tau a + y is eps * tau * big.
            assert got == pytest.approx(ref, abs=_budget(v, tau), rel=0)
    if big * tau < 1e3:
        return  # e^{-tau big} corrections to the asymptote are not yet below 1e-6
    # At i+2: b = 2 big, c = 2 (v0 + v4) = 4 base, so ln w -> -tau c + ln(1/45).
    v = np.full(5, base)
    v[2] = big
    got, ok = block_log_weight(backend, v, 0, tau)
    assert ok
    assert got == pytest.approx(-tau * 4 * base - math.log(45), abs=1e-6)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("shift", [1e3, -1e3, 1e8, -1e8])
def test_shift_of_all_energies_shifts_log_weight_by_minus_four_tau_c(backend, shift):
    """Adding C to all five energies shifts ln w by -4 tau C to rounding."""
    rng = np.random.default_rng(5)
    tau = 0.01
    n_checked = 0
    for _ in range(30):
        v = np.round(rng.uniform(-20.0, 20.0, size=5) * 8) / 8  # exact in binary
        if _block_cond(v, tau) > 1e6:
            continue
        g0, ok0 = block_log_weight(backend, v, 0, tau)
        g1, ok1 = block_log_weight(backend, v + shift, 0, tau)
        assert ok0 == ok1 is True or (ok0 is False and ok1 is False)
        if ok0:
            # Budget: 32 eps (tau * sum|V + C| + 1) for the shifted block (v + C is exact).
            assert g1 - g0 == pytest.approx(-4 * tau * shift, abs=_budget(v + shift, tau), rel=0)
            n_checked += 1
    assert n_checked > 20


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("i", [0, 4, 8])
def test_index_selects_block_in_longer_array(backend, i):
    """A block embedded at offset i of a longer array equals the same block at offset 0."""
    rng = np.random.default_rng(100 + i)
    tau = 0.05
    for _ in range(10):
        long_v = rng.uniform(-3.0, 3.0, size=13)
        block = long_v[i : i + 5].copy()
        assert block_log_weight(backend, long_v, i, tau) == block_log_weight(backend, block, 0, tau)
        ref = _ref(block, tau)
        assert ref is not None
        assert block_log_weight(backend, long_v, i, tau)[0] == pytest.approx(
            ref, abs=_budget(block, tau), rel=0
        )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("i", [0, 4, 8])
def test_slices_outside_block_are_not_read(backend, i):
    """NaN in every slice outside i..i+4 leaves the result finite and exact."""
    rng = np.random.default_rng(300 + i)
    tau = 0.05
    block = rng.uniform(-3.0, 3.0, size=5)
    v = np.full(13, np.nan)
    v[i : i + 5] = block
    ref = _ref(block, tau)
    assert ref is not None
    got, ok = block_log_weight(backend, v, i, tau)
    assert ok
    assert got == pytest.approx(ref, abs=_budget(block, tau), rel=0)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("big", [1e3, 1e4, 1e8])
def test_known_negative_block_returns_minus_inf(backend, big):
    """v = (0, L, 0, L, 0) with large tau L has w < 0 and gives exactly (-inf, False)."""
    tau = 0.01
    v = np.array([0.0, big, 0.0, big, 0.0])
    assert _ref(v, tau) is None
    assert block_log_weight(backend, v, 0, tau) == (-math.inf, False)
