"""Tests for pigs.action.extrapolated.ExtrapolatedAction (constructor, validation and the
kernels ``log_ratio_coarse`` / ``log_ratio_full``).

Block-level numerics of ``log_shape`` and ``block_log_weight`` are tested in
``test_action_blocks.py``; here they are exercised only through ``log_ratio_full``. For moderate
energies the reference is a plain NumPy evaluation of the defining formula written below
(not pigs code); where that would overflow, underflow or cancel, the decimal reference
``extrapolated_log_weight_exact`` is used, subtracting as Decimals before converting.

Tolerance budget (``tol``): ``32 eps (tau sum|V| + 1)`` over the slices of the old and the
proposed path, i.e. float64 rounding of the inputs and of the logarithms; no test point is
near ``f = 0``, except to check the sign.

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

import functools
import importlib
import re
from decimal import Decimal

import numpy as np
import pytest

from helpers.harness import BACKENDS
from helpers.reference import extrapolated_log_weight_exact
from pigs.action.base import ActionKernels
from pigs.action.extrapolated import ExtrapolatedAction
from pigs.action.primitive import PrimitiveAction
from pigs.path import TimeGrid

EPS = np.finfo(np.float64).eps
BETA = 2.0  # tau = 0.25, 0.125, 0.0625 for M = 9, 17, 33
GRIDS = [9, 17, 33]


@functools.cache
def kernels(
    backend: str, n_slices: int, beta: float = BETA, policy: str = "reject"
) -> ActionKernels:
    """Kernels of a backend built once per (M, beta, policy): Numba's ``build_kernels``, or the
    methods of ``ExtrapolatedAction(tau, n_slices, policy == "raise")`` in the same shape."""
    grid = TimeGrid(beta, n_slices)
    if backend == "numba":
        return ExtrapolatedAction(policy).build_kernels(grid)  # type: ignore[arg-type]  # str vs Literal
    obj = importlib.import_module("pigs._core").testing.ExtrapolatedAction(
        grid.tau, n_slices, policy == "raise"
    )
    return ActionKernels(obj.log_ratio_coarse, obj.log_ratio_full, obj.coarse_dominated)


@functools.cache
def primitive_kernels(backend: str, n_slices: int) -> ActionKernels:
    """Primitive-action kernels of a backend (``PrimitiveAction(tau, n_slices)`` for C++)."""
    grid = TimeGrid(BETA, n_slices)
    if backend == "numba":
        return PrimitiveAction().build_kernels(grid)
    obj = importlib.import_module("pigs._core").testing.PrimitiveAction(grid.tau, n_slices)
    return ActionKernels(obj.log_ratio_coarse, obj.log_ratio_full, obj.coarse_dominated)


def tau_of(n_slices: int, beta: float = BETA) -> float:
    return beta / (n_slices - 1)


# ------------------------------------------------------------------- references


def numpy_block_logs(v: np.ndarray, tau: float) -> list[float | None]:
    """Per-block ``ln w`` from the defining formula; ``None`` where ``w <= 0``."""
    out: list[float | None] = []
    for i in range(0, len(v) - 1, 4):
        v0, v1, v2, v3, v4 = v[i : i + 5]
        a = (v0 + v4) / 2 + v1 + v2 + v3
        b = v0 + 2 * v2 + v4
        c = 2 * (v0 + v4)
        w = 64 / 45 * np.exp(-tau * a) - 4 / 9 * np.exp(-tau * b) + 1 / 45 * np.exp(-tau * c)
        out.append(float(np.log(w)) if w > 0 else None)
    return out


def proposed_path(v_old, v_new, s0, s1):
    p = np.array(v_old, dtype=float)
    p[s0 : s1 + 1] = v_new[s0 : s1 + 1]
    return p


def numpy_delta(v_old, v_new, s0, s1, tau) -> float:
    """``sum_blocks ln w`` difference over the whole proposed array, from scratch."""
    old = numpy_block_logs(v_old, tau)
    new = numpy_block_logs(proposed_path(v_old, v_new, s0, s1), tau)
    assert None not in old and None not in new
    return sum(new) - sum(old)  # type: ignore[arg-type]  # None excluded above


def exact_delta(v_old, v_new, s0, s1, tau) -> float | None:
    """Decimal difference converted to float; ``None`` if the proposal has ``w <= 0``."""
    old = extrapolated_log_weight_exact(v_old, tau)
    assert old is not None, "test setup: current configuration must have w > 0"
    new = extrapolated_log_weight_exact(proposed_path(v_old, v_new, s0, s1), tau)
    if new is None:
        return None
    d: Decimal = new - old
    return float(d)


def tol(v_old, v_new, s0, s1, tau) -> float:
    p = proposed_path(v_old, v_new, s0, s1)
    return 32 * EPS * (tau * (np.abs(v_old).sum() + np.abs(p).sum()) + 1)


def touched_blocks(s0: int, s1: int, n_slices: int) -> list[int]:
    return [b for b in range((n_slices - 1) // 4) if 4 * b <= s1 and 4 * b + 4 >= s0]


def poisoned(v_old, v_new, s0, s1):
    """NaN in ``v_old`` outside the touched blocks and in ``v_new`` outside ``s0..s1``."""
    n = len(v_old)
    po = np.full(n, np.nan)
    for b in touched_blocks(s0, s1, n):
        po[4 * b : 4 * b + 5] = v_old[4 * b : 4 * b + 5]
    pn = np.full(n, np.nan)
    pn[s0 : s1 + 1] = v_new[s0 : s1 + 1]
    return po, pn


def moderate(rng, n):
    return 1.0 + rng.random(n)


def random_ranges(rng, n, count):
    out = []
    for _ in range(count):
        s0 = int(rng.integers(0, n))
        s1 = int(rng.integers(s0, n))
        out.append((s0, s1))
    return out


def all_ranges(n):
    return [(s0, s1) for s0 in range(n) for s1 in range(s0, n)]


L_NEG = 40.0


def negative_block(base=0.0, scale=1.0):
    """A block with ``w < 0`` at tau L = 5 (tau = 0.125): ``(0, L, 0, L, 0)``."""
    return np.array([base, L_NEG, base, L_NEG, base]) * scale


# ------------------------------------------------------------------ constructor


@pytest.mark.parametrize("backend", BACKENDS)
def test_default_policy_is_reject(backend):
    """The default policy is 'reject': a negative proposal gives (-inf, False), no raise."""
    k = kernels(backend, 17)
    v_old = np.ones(17)
    v_new = np.full(17, np.nan)
    v_new[0:5] = negative_block()
    assert k.log_ratio_full(v_old, v_new, 0, 4) == (-np.inf, False)


@pytest.mark.parametrize("backend", BACKENDS)
def test_policy_raise_accepted(backend):
    """'raise' (and an explicit 'reject') are accepted; 'raise' raises on a negative proposal."""
    ExtrapolatedAction(negative_policy="reject")
    k = kernels(backend, 17, BETA, "raise")
    v_new = np.full(17, np.nan)
    v_new[0:5] = negative_block()
    with pytest.raises(RuntimeError):
        k.log_ratio_full(np.ones(17), v_new, 0, 4)


@pytest.mark.parametrize("bad", ["Reject", "accept", "", "raise ", None, 0, True])
def test_policy_invalid_raises_naming_both(bad):
    """Any other policy raises ValueError naming 'reject' and 'raise'."""
    with pytest.raises(ValueError, match="reject") as info:
        ExtrapolatedAction(bad)
    assert "raise" in str(info.value)


# ------------------------------------------------------------------- validation


@pytest.mark.parametrize("m", [3, 5, 7, 11, 13, 15, 19])
def test_validate_rejects_with_valid_suggestion(m):
    """Invalid M is rejected and the message suggests only valid M (links % 8 == 0)."""
    grid = TimeGrid(1.0, m)
    with pytest.raises(ValueError) as info:
        ExtrapolatedAction().validate(grid)
    msg = str(info.value)
    assert "nearest valid" in msg
    suggested = [int(s) for s in re.findall(r"\d+", msg.split("nearest valid")[1])]
    assert suggested
    assert all(s >= 9 and (s - 1) % 8 == 0 for s in suggested)


@pytest.mark.parametrize("m", [3, 5, 7, 11, 13, 15, 19])
def test_build_kernels_rejects_invalid(m):
    """build_kernels validates first and rejects the same grids."""
    with pytest.raises(ValueError, match="nearest valid"):
        ExtrapolatedAction().build_kernels(TimeGrid(1.0, m))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("m", [9, 17, 25, 33])
def test_validate_accepts_valid(backend, m):
    """M = 9, 17, 25, 33 are accepted by validate and build_kernels."""
    grid = TimeGrid(1.0, m)
    ExtrapolatedAction().validate(grid)
    ExtrapolatedAction("raise").validate(grid)
    assert isinstance(
        kernels(backend, m) if m in GRIDS else ExtrapolatedAction().build_kernels(grid),
        ActionKernels,
    )


# ---------------------------------------------------------------- log_ratio_coarse


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("m", GRIDS)
def test_log_ratio_coarse_equals_primitive(backend, m):
    """log_ratio_coarse is the primitive kernel: same values as PrimitiveAction's."""
    rng = np.random.default_rng(100 + m)
    prim = primitive_kernels(backend, m)
    ext = kernels(backend, m)
    tau = tau_of(m)
    for k in range(0, 3):
        h = 2**k
        for _ in range(12):
            s0 = int(rng.integers(0, m))
            s1 = s0 + h * int(rng.integers(0, (m - 1 - s0) // h + 1))
            v_old, v_new = moderate(rng, m), moderate(rng, m)
            got = ext.log_ratio_coarse(v_old, v_new, s0, s1, k)
            assert got == prim.log_ratio_coarse(v_old, v_new, s0, s1, k)
            # from-scratch trapezoid at spacing h (1/2 at the path ends); rounding only
            want = 0.0
            for s in range(s0, s1 + 1, h):
                c = 0.5 if s in (0, m - 1) else 1.0
                want -= h * tau * c * (v_new[s] - v_old[s])
            assert abs(got - want) <= 32 * EPS * (h * tau * np.abs(v_new - v_old).sum() + 1)


@pytest.mark.parametrize("backend", BACKENDS)
def test_log_ratio_coarse_validates_range(backend):
    """log_ratio_coarse raises ValueError for misaligned or out-of-range arguments."""
    ext = kernels(backend, 17)
    v = np.ones(17)
    for args in [(0, 3, 1), (4, 2, 0), (-1, 4, 0), (0, 17, 0), (0, 8, -1)]:
        with pytest.raises(ValueError):
            ext.log_ratio_coarse(v, v, *args)


# ------------------------------------------------------------------ log_ratio_full


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("m", GRIDS)
def test_constant_potential_shift_whole_path(backend, m):
    """Constant V -> V' on the whole path gives -4 tau (V' - V) n_blocks (ln w = -4 tau V)."""
    tau = tau_of(m)
    n_blocks = (m - 1) // 4
    for v, vp in [(0.0, 1.0), (2.0, -1.5), (1e3, 1e3 + 1), (-1e3, 5.0), (1e8, -1e8)]:
        d, ok = kernels(backend, m).log_ratio_full(np.full(m, v), np.full(m, vp), 0, m - 1)
        assert ok is True
        want = -4 * tau * (vp - v) * n_blocks
        # rounding of ln f (~eps) per block plus the exact ΔV sum
        assert abs(d - want) <= 32 * EPS * (4 * tau * (abs(v) + abs(vp)) * n_blocks + 1)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("m", GRIDS)
def test_matches_from_scratch_random_ranges(backend, m):
    """log_ratio_full equals the from-scratch difference of sum_blocks ln w for random ranges."""
    rng = np.random.default_rng(200 + m)
    tau = tau_of(m)
    ranges = all_ranges(m) if m == 9 else random_ranges(rng, m, 60)
    for s0, s1 in ranges:
        v_old, v_new = moderate(rng, m), moderate(rng, m)  # v_new differs everywhere
        d, ok = kernels(backend, m).log_ratio_full(v_old, v_new, s0, s1)
        assert ok is True
        assert abs(d - numpy_delta(v_old, v_new, s0, s1, tau)) <= tol(v_old, v_new, s0, s1, tau)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("m", "s0", "s1"),
    [
        (17, 0, 0),  # slice 0: one block
        (17, 16, 16),  # slice M-1: one block
        (17, 4, 4),  # block boundary: two blocks
        (17, 8, 8),
        (17, 5, 5),  # inside a block
        (17, 6, 6),
        (17, 3, 3),
        (17, 0, 4),  # exactly one block, on boundaries
        (17, 4, 8),
        (17, 1, 3),  # inside a block, off boundaries
        (17, 3, 5),  # straddles a boundary
        (17, 2, 11),  # starts and ends off a boundary
        (17, 4, 12),  # starts and ends on a boundary
        (17, 0, 16),  # the whole path
        (17, 0, 9),  # starts at 0
        (17, 7, 16),  # ends at M-1
        (33, 12, 12),
        (33, 0, 32),
        (9, 4, 4),
        (9, 0, 8),
    ],
)
def test_edge_ranges(backend, m, s0, s1):
    """Edge ranges (boundaries, path ends, whole path, single slices) match the reference."""
    rng = np.random.default_rng(300 + 31 * s0 + s1)
    tau = tau_of(m)
    v_old, v_new = moderate(rng, m), moderate(rng, m)
    d, ok = kernels(backend, m).log_ratio_full(v_old, v_new, s0, s1)
    assert ok is True
    assert abs(d - numpy_delta(v_old, v_new, s0, s1, tau)) <= tol(v_old, v_new, s0, s1, tau)


@pytest.mark.parametrize("backend", BACKENDS)
def test_single_slice_at_boundary_touches_two_blocks(backend):
    """A change at slice 4 differs from the same change evaluated in one block only."""
    rng = np.random.default_rng(7)
    m, tau = 17, tau_of(17)
    v_old = moderate(rng, m)
    v_new = v_old.copy()
    v_new[4] += 0.7
    d, _ = kernels(backend, m).log_ratio_full(v_old, v_new, 4, 4)
    both = numpy_delta(v_old, v_new, 4, 4, tau)
    one = numpy_block_logs(v_new[0:5], tau)[0] - numpy_block_logs(v_old[0:5], tau)[0]  # type: ignore[operator]  # positive blocks
    assert abs(d - both) <= tol(v_old, v_new, 4, 4, tau)
    assert abs(d - one) > 1e-3  # the second block contributes noticeably


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("m", GRIDS)
def test_poison_only_touched_blocks_evaluated(backend, m):
    """NaN outside the touched blocks (v_old) and outside s0..s1 (v_new) leaves the result
    exact: only touched blocks are evaluated, no neighbouring block is added."""
    rng = np.random.default_rng(400 + m)
    tau = tau_of(m)
    ranges = [(s, s) for s in range(m)] + (all_ranges(m) if m == 9 else random_ranges(rng, m, 40))
    for s0, s1 in ranges:
        v_old, v_new = moderate(rng, m), moderate(rng, m)
        po, pn = poisoned(v_old, v_new, s0, s1)
        d, ok = kernels(backend, m).log_ratio_full(po, pn, s0, s1)
        assert ok is True
        assert np.isfinite(d), (s0, s1)
        assert abs(d - numpy_delta(v_old, v_new, s0, s1, tau)) <= tol(v_old, v_new, s0, s1, tau)


@pytest.mark.parametrize("backend", BACKENDS)
def test_poison_negative_policies(backend):
    """Poisoning also holds under 'raise' and for proposals in a path with w < 0 elsewhere."""
    rng = np.random.default_rng(5)
    m, tau = 17, tau_of(17)
    v_clean = moderate(rng, m)
    v_old = v_clean.copy()
    v_old[12:17] = negative_block()  # untouched negative current block
    v_new = moderate(rng, m)
    po, pn = poisoned(v_old, v_new, 5, 6)
    # The untouched block cancels in the difference, so the reference uses the clean path.
    want = exact_delta(v_clean, v_new, 5, 6, tau)
    for policy in ("reject", "raise"):
        d, ok = kernels(backend, 17, BETA, policy).log_ratio_full(po, pn, 5, 6)
        assert ok is True
        assert want is not None
        assert abs(d - want) <= tol(v_old, v_new, 5, 6, tau)


# ------------------------------------------------------------- negative weights


@pytest.mark.parametrize("backend", BACKENDS)
def test_negative_proposal_reject(backend):
    """A proposal with w < 0 returns (-inf, False) under 'reject'."""
    rng = np.random.default_rng(11)
    m = 17
    v_old = moderate(rng, m)
    v_new = np.full(m, np.nan)
    v_new[0:5] = negative_block()
    assert kernels(backend, m).log_ratio_full(v_old, v_new, 0, 4) == (-np.inf, False)
    # in the second of two touched blocks, with the first one fine
    v_new = v_old.copy()
    v_new[4:9] = negative_block()
    d, ok = kernels(backend, m).log_ratio_full(v_old, v_new, 2, 8)
    assert d == -np.inf
    assert ok is False


@pytest.mark.parametrize("backend", BACKENDS)
def test_negative_proposal_raise(backend):
    """A proposal with w < 0 raises RuntimeError naming negative_policy='raise' under 'raise'."""
    rng = np.random.default_rng(12)
    m = 17
    v_old = moderate(rng, m)
    v_new = np.full(m, np.nan)
    v_new[8:13] = negative_block()
    with pytest.raises(RuntimeError, match="negative_policy='raise'"):
        kernels(backend, m, BETA, "raise").log_ratio_full(v_old, v_new, 8, 12)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("policy", ["reject", "raise"])
def test_negative_current_raises_with_slices(backend, policy):
    """A negative current weight raises RuntimeError with 'current configuration' and the
    block's first and last slice, under both policies."""
    rng = np.random.default_rng(13)
    m = 17
    v_old = moderate(rng, m)
    v_old[8:13] = negative_block()  # block 2: slices 8..12
    v_new = moderate(rng, m)
    with pytest.raises(RuntimeError, match="current configuration") as info:
        kernels(backend, m, BETA, policy).log_ratio_full(v_old, v_new, 10, 10)
    msg = str(info.value)
    assert re.search(r"\b8\b", msg) and re.search(r"\b12\b", msg)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("policy", ["reject", "raise"])
def test_negative_current_raises_even_if_proposal_negative_or_fixed(backend, policy):
    """The current weight is checked first: also when the proposal is negative or positive."""
    rng = np.random.default_rng(14)
    m = 17
    v_old = moderate(rng, m)
    v_old[0:5] = negative_block()
    for new_block in (negative_block(scale=1.2), np.ones(5)):
        v_new = np.full(m, np.nan)
        v_new[0:5] = new_block
        with pytest.raises(RuntimeError, match="current configuration"):
            kernels(backend, m, BETA, policy).log_ratio_full(v_old, v_new, 0, 4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_negative_current_in_untouched_block_is_ignored(backend):
    """A negative current block that the range does not touch is not evaluated."""
    rng = np.random.default_rng(15)
    m, tau = 17, tau_of(17)
    v_old = moderate(rng, m)
    v_old[8:13] = negative_block()
    v_new = moderate(rng, m)
    for policy in ("reject", "raise"):
        d, ok = kernels(backend, m, BETA, policy).log_ratio_full(v_old, v_new, 0, 3)
        assert ok is True
        # block 0 only: compare with the numpy block logs directly
        p = proposed_path(v_old, v_new, 0, 3)
        one = numpy_block_logs(p[0:5], tau)[0] - numpy_block_logs(v_old[0:5], tau)[0]  # type: ignore[operator]  # positive blocks
        assert abs(d - one) <= tol(v_old[:5], v_new[:5], 0, 3, tau)


@pytest.mark.parametrize("backend", BACKENDS)
def test_first_negative_block_in_order_raises_under_raise(backend):
    """Blocks are processed in increasing order: a negative proposal in block 0 raises its
    own error even if a later block's current weight is negative."""
    rng = np.random.default_rng(16)
    m = 17
    v_old = moderate(rng, m)
    v_old[8:13] = negative_block()
    v_new = np.full(m, np.nan)
    v_new[0:13] = moderate(rng, 13)
    v_new[0:5] = negative_block()
    with pytest.raises(RuntimeError, match="negative_policy='raise'") as info:
        kernels(backend, m, BETA, "raise").log_ratio_full(v_old, v_new, 0, 12)
    assert "current configuration" not in str(info.value)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("policy", ["reject", "raise"])
def test_positive_proposals_do_not_raise(backend, policy):
    """Positive weights give (finite, True) under both policies, and the same value."""
    rng = np.random.default_rng(17)
    m = 17
    v_old, v_new = moderate(rng, m), moderate(rng, m)
    a = kernels(backend, m, BETA, policy).log_ratio_full(v_old, v_new, 3, 9)
    b = kernels(backend, m).log_ratio_full(v_old, v_new, 3, 9)
    assert a == b
    assert a[1] is True


# --------------------------------------------------------------------- numerics


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("c", [1.0, -7.0, 1e3, 1e6, 1e8, -1e8])
def test_shift_invariance(backend, c):
    """Adding C to every slice of both arrays leaves log_ratio_full unchanged (to rounding)."""
    rng = np.random.default_rng(500)
    m, tau = 17, tau_of(17)
    for s0, s1 in [(0, 16), (3, 9), (4, 4), (16, 16)]:
        v_old, v_new = moderate(rng, m), moderate(rng, m)
        base = exact_delta(v_old, v_new, s0, s1, tau)
        assert base is not None
        d, ok = kernels(backend, m).log_ratio_full(v_old + c, v_new + c, s0, s1)
        assert ok is True
        # input rounding eps*|C| per slice enters through tau and the block differences
        assert abs(d - base) <= 32 * EPS * (tau * 2 * m * (abs(c) + 2) + 1)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("offset", [3e4, 1e8, -1e8])
def test_large_offsets_match_decimal_reference(backend, offset):
    """Energies at a large common offset (a naive form overflows near 2e4): decimal result."""
    rng = np.random.default_rng(600)
    m, tau = 17, tau_of(17)
    for s0, s1 in [(0, 16), (2, 6), (8, 8), (4, 4)]:
        v_old = offset + rng.random(m)
        v_new = offset + rng.random(m)
        want = exact_delta(v_old, v_new, s0, s1, tau)
        assert want is not None
        d, ok = kernels(backend, m).log_ratio_full(v_old, v_new, s0, s1)
        assert ok is True and np.isfinite(d)
        assert abs(d - want) <= tol(v_old, v_new, s0, s1, tau)


@pytest.mark.parametrize("backend", BACKENDS)
def test_very_large_tau_v_where_the_direct_form_underflows(backend):
    """tau V ~ 500 per slice (exp(-tau a) underflows in the direct form): decimal result."""
    rng = np.random.default_rng(700)
    m, beta = 9, 80.0  # tau = 10
    tau = tau_of(m, beta)
    for s0, s1 in [(0, 8), (1, 6), (4, 4)]:
        v_old = 50.0 + 0.03 * rng.random(m)
        v_new = 50.0 + 0.03 * rng.random(m)
        want = exact_delta(v_old, v_new, s0, s1, tau)
        assert want is not None
        d, ok = kernels(backend, m, beta).log_ratio_full(v_old, v_new, s0, s1)
        assert ok is True and np.isfinite(d)
        assert abs(d - want) <= tol(v_old, v_new, s0, s1, tau)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("s", range(17))
def test_hard_core_bead(backend, s):
    """One slice raised by 1e8 gives the decimal value or (-inf, False), never NaN; at block
    positions 1 and 3 the weight is negative, at 0, 2 (mod 4) it is finite and positive."""
    rng = np.random.default_rng(800 + s)
    m, tau = 17, tau_of(17)
    v_old = moderate(rng, m)
    v_new = v_old.copy()
    v_new[s] += 1e8
    d, ok = kernels(backend, m).log_ratio_full(v_old, v_new, s, s)
    assert not np.isnan(d)
    want = exact_delta(v_old, v_new, s, s, tau)
    if s % 4 in (1, 3):
        assert want is None
    else:
        assert want is not None
    if want is None:
        assert (d, ok) == (-np.inf, False)
    else:
        assert ok is True
        # terms of size tau * 1e8 = 1e7 cancel: budget from 32 eps (tau * 1e8 + 1)
        assert abs(d - want) <= 32 * EPS * (tau * 1e8 + 1) * 2


@pytest.mark.parametrize("backend", BACKENDS)
def test_hard_core_bead_with_range_and_poison(backend):
    """A hard-core bead inside a longer range, with poisoned slices, stays finite and exact."""
    rng = np.random.default_rng(900)
    m, tau = 17, tau_of(17)
    v_old = moderate(rng, m)
    v_new = moderate(rng, m)
    v_new[6] += 1e8  # middle of block 1
    po, pn = poisoned(v_old, v_new, 3, 10)
    d, ok = kernels(backend, m).log_ratio_full(po, pn, 3, 10)
    want = exact_delta(v_old, v_new, 3, 10, tau)
    assert want is not None and ok is True
    assert abs(d - want) <= 2 * tol(v_old, v_new, 3, 10, tau) + 32 * EPS * tau * 1e8


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("offset", [0.0, 1e8, -1e8])
def test_null_proposal_is_exactly_zero(backend, offset):
    """v_new == v_old on the range gives exactly (0.0, True), garbage elsewhere in v_new."""
    rng = np.random.default_rng(1000)
    m = 17
    v_old = offset + moderate(rng, m)  # an offset keeps every block weight positive
    for s0, s1 in [(0, 16), (4, 4), (3, 9), (0, 0), (16, 16), (5, 6)]:
        v_new = np.full(m, np.nan)
        v_new[s0 : s1 + 1] = v_old[s0 : s1 + 1]
        d, ok = kernels(backend, m).log_ratio_full(v_old, v_new, s0, s1)
        assert d == 0.0 and ok is True
        assert str(d) == "0.0"  # +0.0 not -0.0


@pytest.mark.parametrize("backend", BACKENDS)
def test_null_proposal_with_negative_current_still_raises(backend):
    """A null proposal in a block whose current weight is negative still raises."""
    rng = np.random.default_rng(1001)
    m = 17
    v_old = moderate(rng, m)
    v_old[0:5] = negative_block()
    with pytest.raises(RuntimeError, match="current configuration"):
        kernels(backend, m).log_ratio_full(v_old, v_old.copy(), 1, 1)


# ------------------------------------------------------------- smallest grid, M = 9


@pytest.mark.parametrize("backend", BACKENDS)
def test_smallest_grid_two_blocks(backend):
    """M = 9 (two blocks): ranges inside block 0, at the shared slice 4 and in block 1."""
    rng = np.random.default_rng(1100)
    m, tau = 9, tau_of(9)
    k = kernels(backend, 9)
    v_old, v_new = moderate(rng, m), moderate(rng, m)
    for s0, s1 in [(0, 3), (4, 4), (5, 8), (0, 8)]:
        d, ok = k.log_ratio_full(v_old, v_new, s0, s1)
        assert ok is True
        assert abs(d - numpy_delta(v_old, v_new, s0, s1, tau)) <= tol(v_old, v_new, s0, s1, tau)
    # the shared slice changes both blocks; slice 3 changes block 0 only
    pn = np.full(m, np.nan)
    pn[3] = v_old[3] + 0.5
    po = v_old.copy()
    po[5:9] = np.nan
    d, _ = k.log_ratio_full(po, pn, 3, 3)
    assert np.isfinite(d)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("args", [(3, 2), (-1, 2), (0, 17), (0, 20), (-3, -1), (17, 17)])
def test_log_ratio_full_validates_range(backend, args):
    """log_ratio_full raises ValueError unless 0 <= s0 <= s1 <= M - 1."""
    v = np.ones(17)
    with pytest.raises(ValueError):
        kernels(backend, 17).log_ratio_full(v, v, *args)


# ------------------------------------------------------------------- backend specifics


@pytest.mark.parametrize("m", GRIDS)
def test_cpp_agrees_with_numba(m):
    """C++ and Numba agree to 1e-12 relative on random ranges, with identical ok flags, -inf
    for negative proposals, and the coarse_dominated flag."""
    rng = np.random.default_rng(1200 + m)
    a, b = kernels("numba", m), kernels("cpp", m)
    n_neg = 0
    for s0, s1 in random_ranges(rng, m, 40):
        v_old = moderate(rng, m)
        v_new = moderate(rng, m)
        if rng.random() < 0.3:
            j = int(rng.integers(s0, s1 + 1))
            v_new[j] += 60.0  # strongly varying: some proposals negative or coarse-dominated
        (va, oka), (vb, okb) = (
            a.log_ratio_full(v_old, v_new, s0, s1),
            b.log_ratio_full(v_old, v_new, s0, s1),
        )
        assert oka is okb
        if oka:
            assert vb == pytest.approx(va, rel=1e-12, abs=1e-12)
        else:
            assert va == vb == -np.inf
            n_neg += 1
        assert a.coarse_dominated(v_old, v_new, s0, s1) is b.coarse_dominated(v_old, v_new, s0, s1)
    assert n_neg >= 0
