"""The primitive and extrapolated actions (``pigs._core.testing``) against references.

The references are a plain NumPy evaluation of the defining formulas, the blocks of
``tests/helpers/reference.py`` and, where a direct float evaluation would overflow, underflow
or cancel, the 60-digit decimal ``extrapolated_log_weight_exact`` (subtracting as Decimals
before converting). Tolerances are float64 rounding: ``32 eps (tau sum|V| + 1)`` (times the
conditioning of ``ln w`` near its sign change where that matters).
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

from helpers.reference import EXTRAPOLATED, PRIMITIVE, ActionBlock, extrapolated_log_weight_exact
from pigs.action.extrapolated import ExtrapolatedAction
from pigs.action.primitive import PrimitiveAction
from pigs.path import TimeGrid

EPS = float(np.finfo(np.float64).eps)
BETA = 2.0
_C = (Decimal(64) / 45, Decimal(-4) / 9, Decimal(1) / 45)
core: Any = importlib.import_module("pigs._core")
testing: Any = core.testing


def prim(m: int) -> Any:
    return core.PrimitiveAction(BETA / (m - 1), m)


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


def poisoned(v_old, v_new, s0, s1, block: int):
    """NaN in ``v_old`` outside the blocks (of ``block`` links) that ``s0..s1`` touches and
    in ``v_new`` outside ``s0..s1``: the action may read nothing else."""
    n = len(v_old)
    po = np.full(n, np.nan)
    for b in range((n - 1) // block):
        if block * b <= s1 and block * b + block >= s0:
            po[block * b : block * b + block + 1] = v_old[block * b : block * b + block + 1]
    pn = np.full(n, np.nan)
    pn[s0 : s1 + 1] = v_new[s0 : s1 + 1]
    return po, pn


def random_ranges(rng, n, count):
    out = []
    for _ in range(count):
        s0 = int(rng.integers(0, n))
        out.append((s0, int(rng.integers(s0, n))))
    return out


def action_log_weight(v: np.ndarray, block: ActionBlock, tau: float) -> float:
    """``sum_blocks ln sum_k c_k prod_j exp(-tau a_kj V_j)`` by the defining formula
    (moderate ``tau V`` only)."""
    total = 0.0
    for start in range(0, len(v) - 1, block.links):
        beads = v[start : start + block.links + 1]
        total += np.log(sum(c * np.exp(-tau * np.dot(a, beads)) for c, a in block.terms))
    return float(total)


def reference_delta(v_old, v_new, s0, s1, block, tau) -> float:
    p = proposed_path(v_old, v_new, s0, s1)
    return action_log_weight(p, block, tau) - action_log_weight(v_old, block, tau)


def exact_delta(v_old, v_new, s0, s1, tau) -> float | None:
    """Decimal difference converted to float; ``None`` if the proposal has ``w <= 0``."""
    old = extrapolated_log_weight_exact(v_old, tau)
    assert old is not None, "test setup: current configuration must have w > 0"
    new = extrapolated_log_weight_exact(proposed_path(v_old, v_new, s0, s1), tau)
    return None if new is None else float(new - old)


def tol(v_old, v_new, s0, s1, tau) -> float:
    p = proposed_path(v_old, v_new, s0, s1)
    return 32 * EPS * (tau * (np.abs(v_old).sum() + np.abs(p).sum()) + 1)


def negative_block(scale=1.0):
    """A block with ``w < 0`` at tau L = 5 (tau = 0.125): ``(0, L, 0, L, 0)``."""
    return np.array([0.0, 40.0, 0.0, 40.0, 0.0]) * scale


def _wide() -> Any:
    """Decimal context with 60 digits and an unbounded exponent range."""
    return decimal.localcontext(
        decimal.Context(prec=60, Emax=decimal.MAX_EMAX, Emin=decimal.MIN_EMIN)
    )


def shape_ref(x: float, y: float) -> tuple[Decimal, Decimal]:
    """``(f, sum |terms|)`` for ``f = 64/45 - 4/9 e^x + 1/45 e^y``, in decimal."""
    with _wide():
        terms = (_C[0], _C[1] * Decimal(x).exp(), _C[2] * Decimal(y).exp())
        return sum(terms, Decimal(0)), sum((abs(t) for t in terms), Decimal(0))


def block_cond(v: np.ndarray, tau: float) -> float:
    """``sum|terms| / |w|`` of a block weight (conditioning of ``ln w`` near ``w = 0``)."""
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


# ---------------------------------------------------------------- primitive action


@pytest.mark.parametrize("m", [3, 9, 17])
def test_primitive_full_is_the_trapezoid_difference_and_reads_only_the_range(m):
    """log_ratio_full = -(S_new - S_old) of the trapezoid sum on the proposed path, for
    random ranges and the edge ranges, with NaN outside s0..s1."""
    tau = tau_of(m)
    rng = np.random.default_rng(100 + m)
    ranges = [(0, m // 2), (m // 2, m - 1), (0, m - 1), (0, 0), (m - 1, m - 1), (m // 2,) * 2]
    for s0, s1 in ranges + random_ranges(rng, m, 30):
        v_old, v_new = rng.normal(size=m), rng.normal(size=m)
        keep = np.arange(s0, s1 + 1)
        po, pn = np.full(m, np.nan), np.full(m, np.nan)
        po[keep], pn[keep] = v_old[keep], v_new[keep]
        value, ok = prim(m).log_ratio_full(po, pn, s0, s1)
        assert ok is True
        want = reference_delta(v_old, v_new, s0, s1, PRIMITIVE, tau)
        assert abs(value - want) <= 32 * EPS * (tau * (abs(v_old).sum() + abs(v_new).sum()) + 1)


@pytest.mark.parametrize("m", [9, 17])
def test_primitive_coarse_uses_only_coarse_beads(m):
    """log_ratio_coarse at level k is -(2^k tau) sum c_s dV over s0, s0 + 2^k, ..., s1 with
    weight 1/2 at the path ends, reading nothing else; k = 0 equals log_ratio_full."""
    tau = tau_of(m)
    rng = np.random.default_rng(300 + m)
    for level in range(4):
        h = 2**level
        for s0, s1 in [
            (0, m - 1),
            (0, 0),
            (m - 1, m - 1),
            (h, h * max(1, (m - 1) // h - 1)),
            (1, 1),
        ]:
            if (s1 - s0) % h:
                continue
            v_old, v_new = rng.normal(size=m), rng.normal(size=m)
            keep = list(range(s0, s1 + 1, h))
            po, pn = np.full(m, np.nan), np.full(m, np.nan)
            po[keep], pn[keep] = v_old[keep], v_new[keep]
            got = prim(m).log_ratio_coarse(po, pn, s0, s1, level)
            want = (
                -h
                * tau
                * sum((0.5 if s in (0, m - 1) else 1.0) * (v_new[s] - v_old[s]) for s in keep)
            )
            assert abs(got - want) <= 32 * EPS * (
                h * tau * (abs(v_old).sum() + abs(v_new).sum()) + 1
            )
            if level == 0:
                assert got == pytest.approx(prim(m).log_ratio_full(v_old, v_new, s0, s1)[0])


# ----------------------------------------------------------- range errors (both)


@pytest.mark.parametrize("make", [prim, ext], ids=["primitive", "extrapolated"])
def test_bad_ranges_raise_value_error(make):
    """Ranges outside 0 <= s0 <= s1 <= M-1 and misaligned or negative levels are rejected."""
    a, v = make(17), np.ones(17)
    for s0, s1 in [(3, 2), (-1, 2), (0, 17), (0, 20), (17, 17)]:
        with pytest.raises(ValueError):
            a.log_ratio_full(v, v, s0, s1)
        for level in (0, 1):
            with pytest.raises(ValueError):
                a.log_ratio_coarse(v, v, s0, s1, level)
    for s0, s1, level in [(0, 3, 1), (4, 2, 0), (0, 6, 3), (0, 8, -1)]:
        with pytest.raises(ValueError):
            a.log_ratio_coarse(v, v, s0, s1, level)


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


# ------------------------------------------------------------ extrapolated: log_shape

_X_GRID = [float(x) for x in (*np.linspace(-50.0, 50.0, 11), -1e6, -700.0, 700.0, 1e6, 0.3, -0.7)]


def test_log_shape_matches_decimal_and_sign():
    """log_shape equals the decimal ln f where f > 0 (finite, ok) and is exactly (-inf, False)
    where f <= 0, over a grid including overflow/underflow exponents (+-700, +-1e6)."""
    n_pos = n_neg = 0
    for x, y in itertools.product(_X_GRID, _X_GRID):
        f, s = shape_ref(x, y)
        if abs(f) < Decimal("1e-6") * s:
            continue  # too close to the sign change for a float evaluation to be decisive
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
    # across the root of f at y = 0, e^x = 13/4 the flag flips
    x0 = math.log(3.25)
    assert testing.log_shape(x0 - 1e-4, 0.0)[1] and not testing.log_shape(x0 + 1e-4, 0.0)[1]
    assert testing.log_shape(0.0, 0.0)[0] == pytest.approx(0.0, abs=64 * EPS)


# ------------------------------------------------------- extrapolated: block weights


def test_block_log_weight_matches_decimal_reference():
    """Random blocks (moderate, strongly varying, with large common offsets whose direct
    form underflows) match the decimal reference; ok follows its sign; negative blocks give
    exactly (-inf, False)."""
    rng = np.random.default_rng(20240511)
    cases = []
    for _ in range(120):
        cases.append((float(rng.uniform(0.01, 0.8)), rng.uniform(-8.0, 8.0, 5)))
        cases.append((0.5, rng.uniform(0.0, 40.0, 5)))
    for offset in (1e8, -1e8):
        cases.append((0.01, offset + np.round(rng.uniform(-40.0, 40.0, 5) * 8) / 8))
    cases.append((1.0, 1e5 + np.round(rng.uniform(-1.0, 1.0, 5) * 8) / 8))  # exp(-tau a) underflows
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


# ------------------------------------------------------- extrapolated: log_ratio_full


@pytest.mark.parametrize("m", [9, 33])
def test_ratio_matches_from_scratch_block_sums(m):
    """log_ratio_full is the from-scratch difference of sum_blocks ln w over the proposed
    path, for edge ranges (path ends, block boundaries, inside a block, straddling) and
    random ranges, reading only the touched blocks (NaN elsewhere); a constant shift of the
    whole path gives -4 tau dV per block."""
    rng = np.random.default_rng(200 + m)
    tau = tau_of(m)
    edges = [(0, 0), (m - 1, m - 1), (4, 4), (5, 5), (0, 4), (1, 3), (3, 5), (2, 11), (0, m - 1)]
    ranges = [r for r in edges if r[1] < m] + random_ranges(rng, m, 40)
    if m == 9:
        ranges += [(a, b) for a in range(m) for b in range(a, m)]
    for s0, s1 in ranges:
        v_old, v_new = moderate(rng, m), moderate(rng, m)
        po, pn = poisoned(v_old, v_new, s0, s1, 4)
        d, ok = ext(m).log_ratio_full(po, pn, s0, s1)
        assert ok is True
        want = reference_delta(v_old, v_new, s0, s1, EXTRAPOLATED, tau)
        assert abs(d - want) <= tol(v_old, v_new, s0, s1, tau), (s0, s1)
    d, _ = ext(m).log_ratio_full(np.full(m, 1e3), np.full(m, 1e3 + 1), 0, m - 1)
    assert d == pytest.approx(-4 * tau * ((m - 1) // 4), rel=1e-12)


def test_ratio_is_exact_where_direct_evaluation_fails():
    """Large common offsets (a naive form overflows near 2e4), tau V ~ 500 per slice (the
    direct form underflows) and a hard-core bead (dV = 1e8) match the decimal difference;
    adding C to every slice changes nothing; a null proposal is exactly +0.0."""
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
        v_new = np.full(m, np.nan)
        v_new[3:10] = (v_old := offset + moderate(rng, m))[3:10]
        assert str(ext(m).log_ratio_full(v_old, v_new, 3, 9)[0]) == "0.0"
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


# ---------------------------------------------------------- extrapolated: negative weights


def test_negative_proposal_follows_the_policy():
    """A proposal with w < 0 gives (-inf, False) under 'reject' (also in a second touched
    block) and raises naming negative_policy='raise' under 'raise'; positive proposals give
    the same value under both."""
    rng = np.random.default_rng(11)
    m = 17
    v_old = moderate(rng, m)
    v_new = v_old.copy()
    v_new[4:9] = negative_block()
    assert ext(m).log_ratio_full(v_old, v_new, 2, 8) == (-np.inf, False)
    with pytest.raises(RuntimeError, match="negative_policy='raise'"):
        ext(m, raise_on_negative=True).log_ratio_full(v_old, v_new, 2, 8)
    v_new = moderate(rng, m)
    assert ext(m).log_ratio_full(v_old, v_new, 3, 9) == ext(
        m, raise_on_negative=True
    ).log_ratio_full(v_old, v_new, 3, 9)


@pytest.mark.parametrize("raise_on_negative", [False, True])
def test_negative_current_weight_raises_with_slices(raise_on_negative):
    """A negative current weight raises, with the block's first and last slice in the
    message, whatever the proposal is; a negative block the range does not touch is ignored."""
    rng = np.random.default_rng(13)
    m = 17
    a = ext(m, raise_on_negative=raise_on_negative)
    v_old = moderate(rng, m)
    v_old[8:13] = negative_block()
    v_new = moderate(rng, m)
    with pytest.raises(RuntimeError, match="current configuration") as info:
        a.log_ratio_full(v_old, v_new, 10, 10)
    assert re.search(r"\b8\b", str(info.value)) and re.search(r"\b12\b", str(info.value))
    with pytest.raises(RuntimeError, match="current configuration"):
        a.log_ratio_full(v_old, v_old.copy(), 10, 10)  # even for a null proposal
    d, ok = a.log_ratio_full(v_old, v_new, 0, 3)
    assert ok and np.isfinite(d)
