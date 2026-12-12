"""Python action configuration tests and 60-digit ``Decimal`` precision tests for the
extrapolated action where float64 direct evaluation overflows, underflows, or cancels.

Routine C++ unit tests for ``PrimitiveAction``, ``ExtrapolatedAction``, range errors,
and ``block_coarse_dominated`` live in CTest (``cpp/tests/test_action.cpp``).
"""

import decimal
import importlib
import itertools
import math
import re
from decimal import Decimal
from typing import Any

import numpy as np
import pytest

from helpers.reference import extrapolated_log_weight_exact
from pigs.action.extrapolated import ExtrapolatedAction
from pigs.action.primitive import PrimitiveAction
from pigs.path import TimeGrid

EPS = float(np.finfo(np.float64).eps)
BETA = 2.0
_C = (Decimal(64) / 45, Decimal(-4) / 9, Decimal(1) / 45)
core: Any = importlib.import_module("pigs._core")
testing: Any = core.testing


def ext(m: int, beta: float = BETA, raise_on_negative: bool = False) -> Any:
    return core.ExtrapolatedAction(beta / (m - 1), m, raise_on_negative)


def tau_of(m: int, beta: float = BETA) -> float:
    return beta / (m - 1)


def moderate(rng, n):
    return 1.0 + rng.random(n)


def proposed_path(v_old, v_new, s0, s1):
    p = np.array(v_old, dtype=float)
    p[s0 : s1 + 1] = v_new[s0 : s1 + 1]
    return p


def exact_delta(v_old, v_new, s0, s1, tau) -> float | None:
    """Decimal difference converted to float; ``None`` if the proposal has ``w <= 0``."""
    old = extrapolated_log_weight_exact(v_old, tau)
    assert old is not None, "test setup: current configuration must have w > 0"
    new = extrapolated_log_weight_exact(proposed_path(v_old, v_new, s0, s1), tau)
    return None if new is None else float(new - old)


def tol(v_old, v_new, s0, s1, tau) -> float:
    p = proposed_path(v_old, v_new, s0, s1)
    return 32 * EPS * (tau * (np.abs(v_old).sum() + np.abs(p).sum()) + 1)


def _wide() -> Any:
    return decimal.localcontext(
        decimal.Context(prec=60, Emax=decimal.MAX_EMAX, Emin=decimal.MIN_EMIN)
    )


def shape_ref(x: float, y: float) -> tuple[Decimal, Decimal]:
    with _wide():
        terms = (_C[0], _C[1] * Decimal(x).exp(), _C[2] * Decimal(y).exp())
        return sum(terms, Decimal(0)), sum((abs(t) for t in terms), Decimal(0))


def block_cond(v: np.ndarray, tau: float) -> float:
    with _wide():
        t = Decimal(tau)
        v0, v1, v2, v3, v4 = (Decimal(float(x)) for x in v)
        e = ((v0 + v4) / 2 + v1 + v2 + v3, v0 + 2 * v2 + v4, 2 * (v0 + v4))
        m = min(e)
        terms = [k * (-t * (x - m)).exp() for k, x in zip(_C, e, strict=True)]
        w = sum(terms, Decimal(0))
        return float(sum((abs(q) for q in terms), Decimal(0)) / abs(w)) if w != 0 else math.inf


def block_ref(v: np.ndarray, tau: float) -> float | None:
    r = extrapolated_log_weight_exact(v, tau)
    return None if r is None else float(r)


def budget(v: np.ndarray, tau: float, cond: float = 1.0) -> float:
    return 32 * EPS * (tau * float(np.sum(np.abs(v))) + 1.0) * max(cond, 1.0)


# -------------------------------------------------------------- Python configuration


@pytest.mark.parametrize("m", [7, 11, 19])
def test_extrapolated_validate_suggests_valid_grids(m):
    """An M with (M - 1) % 8 != 0 is rejected, suggesting only valid M."""
    with pytest.raises(ValueError) as info:
        ExtrapolatedAction().validate(TimeGrid(1.0, m))
    msg = str(info.value)
    suggested = [int(s) for s in re.findall(r"\d+", msg.split("nearest valid")[1])]
    assert suggested
    assert all(s >= 9 and (s - 1) % 8 == 0 for s in suggested)
    ExtrapolatedAction().validate(TimeGrid(1.0, 17))
    PrimitiveAction().validate(TimeGrid(1.0, m))


@pytest.mark.parametrize("bad", ["Reject", None, True])
def test_extrapolated_rejects_unknown_negative_policy(bad):
    with pytest.raises(ValueError, match="reject") as info:
        ExtrapolatedAction(bad)
    assert "raise" in str(info.value)


# -------------------------------------------------- 60-digit Decimal stability checks

_X_GRID = [float(x) for x in (*np.linspace(-50.0, 50.0, 11), -1e6, -700.0, 700.0, 1e6, 0.3, -0.7)]


def test_log_shape_matches_decimal_and_sign():
    """log_shape equals the 60-digit decimal ln f where f > 0 and (-inf, False) where f <= 0,
    including overflow/underflow exponents (+-700, +-1e6)."""
    n_pos = n_neg = 0
    for x, y in itertools.product(_X_GRID, _X_GRID):
        f, s = shape_ref(x, y)
        if abs(f) < Decimal("1e-6") * s:
            continue
        got, ok = testing.log_shape(x, y)
        if f <= 0:
            assert (got, ok) == (-math.inf, False), (x, y)
            n_neg += 1
            continue
        with _wide():
            ln_f = float(f.ln())
        cond = float(s / f)
        assert ok and math.isfinite(got), (x, y)
        assert abs(got - ln_f) <= 32 * EPS * (abs(x) + abs(y) + 1.0) * max(cond, 1.0) + (
            32 * EPS * abs(ln_f)
        ), (x, y)
        n_pos += 1
    assert n_pos > 50 and n_neg > 10


def test_block_log_weight_matches_decimal_reference():
    """Random blocks (moderate, strongly varying, and large offsets where naive exp underflows)
    match the 60-digit decimal reference."""
    rng = np.random.default_rng(20240511)
    cases = []
    for _ in range(120):
        cases.append((float(rng.uniform(0.01, 0.8)), rng.uniform(-8.0, 8.0, 5)))
        cases.append((0.5, rng.uniform(0.0, 40.0, 5)))
    for offset in (1e8, -1e8):
        cases.append((0.01, offset + np.round(rng.uniform(-40.0, 40.0, 5) * 8) / 8))
    cases.append((1.0, 1e5 + np.round(rng.uniform(-1.0, 1.0, 5) * 8) / 8))
    n_neg = 0
    for tau, v in cases:
        cond = block_cond(v, tau)
        if cond > 1e6:
            continue
        ref = block_ref(v, tau)
        got, ok = testing.block_log_weight(v, 0, tau)
        assert ok == (ref is not None)
        if ref is None:
            assert got == -math.inf
            n_neg += 1
        else:
            assert got == pytest.approx(ref, abs=budget(v, tau, cond), rel=0)
    assert n_neg > 5


def test_ratio_is_exact_where_direct_evaluation_fails():
    """Large common offsets, tau V ~ 500 per slice, and a hard-core bead (dV = 1e8) match
    the 60-digit decimal difference."""
    rng = np.random.default_rng(600)
    m, tau = 17, tau_of(17)
    for offset in (3e4, 1e8, -1e8):
        for s0, s1 in [(0, 16), (2, 6), (8, 8)]:
            v_old, v_new = offset + rng.random(m), offset + rng.random(m)
            want = exact_delta(v_old, v_new, s0, s1, tau)
            d, ok = ext(m).log_ratio_full(v_old, v_new, s0, s1)
            assert ok and want is not None
            assert abs(d - want) <= tol(v_old, v_new, s0, s1, tau)
        for s0, s1 in [(0, 16), (3, 9), (16, 16)]:
            v = moderate(rng, m)
            v_new = moderate(rng, m)
            d, _ = ext(m).log_ratio_full(v + offset, v_new + offset, s0, s1)
            want = exact_delta(v, v_new, s0, s1, tau)
            assert want is not None
            assert abs(d - want) <= 32 * EPS * (tau * 2 * m * (abs(offset) + 2) + 1)
    m, beta = 9, 80.0
    tau = tau_of(m, beta)
    v_old, v_new = 50.0 + 0.03 * rng.random(m), 50.0 + 0.03 * rng.random(m)
    d, ok = ext(m, beta).log_ratio_full(v_old, v_new, 1, 6)
    want = exact_delta(v_old, v_new, 1, 6, tau)
    assert ok and want is not None and abs(d - want) <= tol(v_old, v_new, 1, 6, tau)
    m, tau = 17, tau_of(17)
    for s in range(m):
        v_old = moderate(rng, m)
        v_new = v_old.copy()
        v_new[s] += 1e8
        d, ok = ext(m).log_ratio_full(v_old, v_new, s, s)
        want = exact_delta(v_old, v_new, s, s, tau)
        assert (want is None) == (s % 4 in (1, 3))
        if want is None:
            assert (d, ok) == (-np.inf, False)
        else:
            assert ok and abs(d - want) <= 64 * EPS * (tau * 1e8 + 1)
