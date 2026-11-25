"""Tests for the primitive (trapezoid) action and the shared ``log_ratio_coarse`` kernel.

The reference is the trapezoid sum ``S = tau (V_0/2 + sum V_s + V_{M-1}/2)`` evaluated in
plain NumPy on the full proposed array (``v_new`` on ``s0..s1``, ``v_old`` elsewhere).

Tolerance budget: ``V`` is O(1), so each ``S`` is a sum of at most M terms of size tau V
and ``S_new - S_old`` is formed by cancellation. Rounding is bounded by
``32 eps (tau sum|V| + 1)``, which is what ``close`` uses.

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

import numpy as np
import pytest

from helpers.harness import BACKENDS
from pigs.action.base import ActionKernels
from pigs.action.primitive import PrimitiveAction, make_log_ratio_coarse
from pigs.path import TimeGrid

EPS = np.finfo(float).eps
BETA = 2.0
GRID_SIZES = (3, 9, 17)


@functools.cache
def kernels(backend: str, n_slices: int, beta: float = BETA) -> ActionKernels:
    """Primitive-action kernels of a backend for a grid, built once: Numba's ``build_kernels``,
    or the methods of ``pigs._core.testing.PrimitiveAction(tau, n_slices)`` in the same shape."""
    grid = TimeGrid(beta, n_slices)
    if backend == "numba":
        return PrimitiveAction().build_kernels(grid)
    obj = importlib.import_module("pigs._core").testing.PrimitiveAction(grid.tau, n_slices)
    return ActionKernels(obj.log_ratio_coarse, obj.log_ratio_full, obj.coarse_dominated)


def action_sum(v: np.ndarray, tau: float) -> float:
    """Trapezoid sum computed from scratch."""
    return tau * (0.5 * v[0] + v[1:-1].sum() + 0.5 * v[-1])


def reference(v_old: np.ndarray, v_new: np.ndarray, s0: int, s1: int, tau: float) -> float:
    """``-(S_new - S_old)`` on the full proposed array."""
    proposed = v_old.copy()
    proposed[s0 : s1 + 1] = v_new[s0 : s1 + 1]
    return -(action_sum(proposed, tau) - action_sum(v_old, tau))


def close(a: float, b: float, v_old: np.ndarray, v_new: np.ndarray, tau: float) -> bool:
    """Agreement within the rounding budget of the module docstring."""
    scale = tau * (np.abs(v_old).sum() + np.abs(v_new).sum()) + 1.0
    return abs(a - b) <= 32 * EPS * scale


def poisoned(v: np.ndarray, keep: np.ndarray | list[int]) -> np.ndarray:
    """Copy of ``v`` with NaN on every slice not in ``keep``."""
    out = np.full_like(v, np.nan)
    out[keep] = v[keep]
    return out


def random_arrays(rng: np.random.Generator, n_slices: int) -> tuple[np.ndarray, np.ndarray]:
    """Random ``v_old`` and ``v_new`` of O(1) energies."""
    return rng.normal(size=n_slices), rng.normal(size=n_slices)


# ----------------------------------------------------------------------------- validate


@pytest.mark.parametrize("n_slices", [3, 5, 9, 11, 101])
def test_validate_accepts_every_grid(n_slices: int) -> None:
    """Every odd M >= 3 is accepted by validate."""
    PrimitiveAction().validate(TimeGrid(1.0, n_slices))


@pytest.mark.parametrize("n_slices", [3, 5, 9, 11, 101])
def test_build_kernels_returns_action_kernels(n_slices: int) -> None:
    """build_kernels returns an ActionKernels with callable kernels."""
    k = PrimitiveAction().build_kernels(TimeGrid(1.0, n_slices))
    assert isinstance(k, ActionKernels)
    assert callable(k.log_ratio_coarse)
    assert callable(k.log_ratio_full)


# ------------------------------------------------------------------------- log_ratio_full


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("n_slices", GRID_SIZES)
def test_log_ratio_full_matches_from_scratch_sum(backend: str, n_slices: int) -> None:
    """log_ratio_full equals -(S_new - S_old) on the proposed array for random ranges, ok True."""
    tau = BETA / (n_slices - 1)
    rng = np.random.default_rng(100 + n_slices)
    k = kernels(backend, n_slices)
    for _ in range(40):
        s0 = int(rng.integers(0, n_slices))
        s1 = int(rng.integers(s0, n_slices))
        v_old, v_new = random_arrays(rng, n_slices)
        value, ok = k.log_ratio_full(v_old, v_new, s0, s1)
        assert ok is True
        assert close(value, reference(v_old, v_new, s0, s1, tau), v_old, v_new, tau)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("n_slices", GRID_SIZES)
def test_log_ratio_full_range_edges(backend: str, n_slices: int) -> None:
    """Ranges starting at 0, ending at M-1, covering the path, and single slices all work."""
    tau = BETA / (n_slices - 1)
    m = n_slices
    rng = np.random.default_rng(200 + m)
    k = kernels(backend, m)
    ranges = [(0, m // 2), (m // 2, m - 1), (0, m - 1), (0, 0), (m - 1, m - 1), (m // 2, m // 2)]
    for s0, s1 in ranges:
        v_old, v_new = random_arrays(rng, m)
        value, ok = k.log_ratio_full(v_old, v_new, s0, s1)
        assert ok is True
        assert close(value, reference(v_old, v_new, s0, s1, tau), v_old, v_new, tau)


@pytest.mark.parametrize("backend", BACKENDS)
def test_log_ratio_full_end_slices_have_half_weight(backend: str) -> None:
    """A unit shift on slice 0 or M-1 changes the action by tau/2, on an interior slice by tau."""
    m = 9
    tau = BETA / (m - 1)
    v_old = np.zeros(m)
    v_new = np.ones(m)
    k = kernels(backend, m)
    for s, weight in [(0, 0.5), (m - 1, 0.5), (1, 1.0), (m - 2, 1.0), (4, 1.0)]:
        value, _ = k.log_ratio_full(v_old, v_new, s, s)
        assert value == pytest.approx(-weight * tau, rel=1e-14)


@pytest.mark.parametrize("backend", BACKENDS)
def test_log_ratio_full_whole_path_constant_shift(backend: str) -> None:
    """A constant shift of the whole path changes ln W by -beta * shift (exact trapezoid)."""
    m = 17
    v_old = np.linspace(-1.0, 1.0, m)
    v_new = v_old + 0.3
    value, ok = kernels(backend, m).log_ratio_full(v_old, v_new, 0, m - 1)
    assert ok is True
    assert value == pytest.approx(-BETA * 0.3, rel=1e-13)


@pytest.mark.parametrize("backend", BACKENDS)
def test_log_ratio_full_null_proposal_is_exactly_zero(backend: str) -> None:
    """A proposal equal to the current energies gives exactly 0."""
    m = 9
    v = np.random.default_rng(1).normal(size=m)
    value, ok = kernels(backend, m).log_ratio_full(v, v.copy(), 2, 6)
    assert value == 0.0
    assert ok is True


@pytest.mark.parametrize("backend", BACKENDS)
def test_log_ratio_full_reads_only_the_range(backend: str) -> None:
    """NaN in v_new and v_old outside s0..s1 does not affect log_ratio_full."""
    m = 17
    tau = BETA / (m - 1)
    rng = np.random.default_rng(3)
    k = kernels(backend, m)
    for s0, s1 in [(0, 0), (5, 5), (3, 9), (0, 6), (10, 16), (16, 16), (0, 16)]:
        v_old, v_new = random_arrays(rng, m)
        keep = list(range(s0, s1 + 1))
        value, ok = k.log_ratio_full(poisoned(v_old, keep), poisoned(v_new, keep), s0, s1)
        assert ok is True
        assert np.isfinite(value)
        assert close(value, reference(v_old, v_new, s0, s1, tau), v_old, v_new, tau)


# ----------------------------------------------------------------------- log_ratio_coarse


def coarse_reference(
    v_old: np.ndarray, v_new: np.ndarray, s0: int, s1: int, level: int, tau: float
) -> float:
    """``-(h tau) sum c_s (v_new - v_old)`` over s0, s0+h, ..., s1 with ends at weight 1/2."""
    h = 2**level
    total = 0.0
    for s in range(s0, s1 + 1, h):
        c = 0.5 if s in (0, len(v_old) - 1) else 1.0
        total += c * (v_new[s] - v_old[s])
    return -(h * tau) * total


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("n_slices", GRID_SIZES)
def test_log_ratio_coarse_uses_only_coarse_beads(backend: str, n_slices: int) -> None:
    """log_ratio_coarse at level k matches the formula with every other slice poisoned."""
    m = n_slices
    tau = BETA / (m - 1)
    rng = np.random.default_rng(300 + m)
    k = kernels(backend, m)
    cases = 0
    for level in range(0, 5):
        h = 2**level
        for s0 in range(0, m, max(1, h // 2)):
            for s1 in range(s0, m, h):
                if (s1 - s0) % h:
                    continue
                v_old, v_new = random_arrays(rng, m)
                keep = list(range(s0, s1 + 1, h))
                value = k.log_ratio_coarse(
                    poisoned(v_old, keep), poisoned(v_new, keep), s0, s1, level
                )
                expected = coarse_reference(v_old, v_new, s0, s1, level, tau)
                assert np.isfinite(value)
                assert close(value, expected, v_old, v_new, tau)
                cases += 1
    assert cases >= 14


@pytest.mark.parametrize("backend", BACKENDS)
def test_log_ratio_coarse_step_and_end_weights(backend: str) -> None:
    """Level 2 on M=17, 0..16 uses step 4 tau and weight 1/2 at slices 0 and 16."""
    m = 17
    tau = BETA / (m - 1)
    v_old = np.zeros(m)
    v_new = np.ones(m)
    keep = [0, 4, 8, 12, 16]
    value = kernels(backend, m).log_ratio_coarse(
        poisoned(v_old, keep), poisoned(v_new, keep), 0, 16, 2
    )
    assert value == pytest.approx(-4 * tau * (0.5 + 1 + 1 + 1 + 0.5), rel=1e-14)


@pytest.mark.parametrize("backend", BACKENDS)
def test_log_ratio_coarse_interior_range_ends_have_full_weight(backend: str) -> None:
    """Range ends that are not path ends carry weight 1."""
    m = 17
    tau = BETA / (m - 1)
    v_old = np.zeros(m)
    v_new = np.ones(m)
    keep = [4, 6, 8]
    value = kernels(backend, m).log_ratio_coarse(
        poisoned(v_old, keep), poisoned(v_new, keep), 4, 8, 1
    )
    assert value == pytest.approx(-2 * tau * 3.0, rel=1e-14)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("n_slices", GRID_SIZES)
def test_log_ratio_coarse_level_zero_equals_log_ratio_full(backend: str, n_slices: int) -> None:
    """With k = 0, log_ratio_coarse equals log_ratio_full's value on random ranges."""
    rng = np.random.default_rng(400 + n_slices)
    tau = BETA / (n_slices - 1)
    k = kernels(backend, n_slices)
    for _ in range(20):
        s0 = int(rng.integers(0, n_slices))
        s1 = int(rng.integers(s0, n_slices))
        v_old, v_new = random_arrays(rng, n_slices)
        full, _ = k.log_ratio_full(v_old, v_new, s0, s1)
        assert close(k.log_ratio_coarse(v_old, v_new, s0, s1, 0), full, v_old, v_new, tau)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("level", [0, 1, 2, 3, 4])
def test_log_ratio_coarse_single_slice_any_level(backend: str, level: int) -> None:
    """s0 == s1 is valid for every k and gives -(h tau) c_s dv, others poisoned."""
    m = 17
    tau = BETA / (m - 1)
    rng = np.random.default_rng(500 + level)
    k = kernels(backend, m)
    for s in (0, 5, 16):
        v_old, v_new = random_arrays(rng, m)
        value = k.log_ratio_coarse(poisoned(v_old, [s]), poisoned(v_new, [s]), s, s, level)
        assert close(value, coarse_reference(v_old, v_new, s, s, level, tau), v_old, v_new, tau)


@pytest.mark.parametrize("backend", BACKENDS)
def test_make_log_ratio_coarse_matches_build_kernels(backend: str) -> None:
    """The factory kernel agrees with the one returned by build_kernels."""
    m = 9
    tau = BETA / (m - 1)
    direct = make_log_ratio_coarse(tau, m)
    rng = np.random.default_rng(7)
    v_old, v_new = random_arrays(rng, m)
    assert direct(v_old, v_new, 0, 8, 1) == kernels(backend, m).log_ratio_coarse(
        v_old, v_new, 0, 8, 1
    )


# ---------------------------------------------------------------------------- errors

BAD_RANGES = [
    (5, 4),  # s0 > s1
    (-1, 3),  # s0 < 0
    (2, 9),  # s1 >= M (M = 9)
    (0, 100),
]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(("s0", "s1"), BAD_RANGES)
def test_bad_range_raises_value_error_log_ratio_full(backend: str, s0: int, s1: int) -> None:
    """log_ratio_full rejects ranges outside 0 <= s0 <= s1 <= M-1."""
    v = np.zeros(9)
    with pytest.raises(ValueError):
        kernels(backend, 9).log_ratio_full(v, v.copy(), s0, s1)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(("s0", "s1"), BAD_RANGES)
def test_bad_range_raises_value_error_log_ratio_coarse(backend: str, s0: int, s1: int) -> None:
    """log_ratio_coarse rejects ranges outside 0 <= s0 <= s1 <= M-1, for k = 0 and k = 1."""
    v = np.zeros(9)
    for level in (0, 1):
        with pytest.raises(ValueError):
            kernels(backend, 9).log_ratio_coarse(v, v.copy(), s0, s1, level)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(("s0", "s1", "level"), [(0, 3, 1), (1, 4, 2), (0, 6, 3), (2, 3, 2)])
def test_misaligned_range_raises_value_error(backend: str, s0: int, s1: int, level: int) -> None:
    """log_ratio_coarse rejects (s1 - s0) % 2**k != 0."""
    v = np.zeros(9)
    with pytest.raises(ValueError):
        kernels(backend, 9).log_ratio_coarse(v, v.copy(), s0, s1, level)


@pytest.mark.parametrize("backend", BACKENDS)
def test_negative_level_raises_value_error(backend: str) -> None:
    """log_ratio_coarse rejects k < 0."""
    v = np.zeros(9)
    with pytest.raises(ValueError):
        kernels(backend, 9).log_ratio_coarse(v, v.copy(), 0, 4, -1)


# ------------------------------------------------------------------- backend specifics


@pytest.mark.parametrize("backend", BACKENDS)
def test_primitive_coarse_dominated_is_always_false(backend: str) -> None:
    """The primitive action has no coarse-dominated diagnostic: always False."""
    v_old, v_new = random_arrays(np.random.default_rng(9), 9)
    v_new[3] = 1e30
    assert kernels(backend, 9).coarse_dominated(v_old, v_new, 0, 8) is False


@pytest.mark.parametrize("n_slices", GRID_SIZES)
def test_cpp_agrees_with_numba(n_slices: int) -> None:
    """C++ and Numba kernels agree to 1e-12 relative on random ranges and levels."""
    rng = np.random.default_rng(600 + n_slices)
    a, b = kernels("numba", n_slices), kernels("cpp", n_slices)
    for _ in range(30):
        s0 = int(rng.integers(0, n_slices))
        s1 = int(rng.integers(s0, n_slices))
        v_old, v_new = random_arrays(rng, n_slices)
        (va, oka), (vb, okb) = (
            a.log_ratio_full(v_old, v_new, s0, s1),
            b.log_ratio_full(v_old, v_new, s0, s1),
        )
        assert oka is okb is True
        assert vb == pytest.approx(va, rel=1e-12, abs=1e-14)
        for level in (0, 1, 2):
            h = 2**level
            e = s0 + h * int(rng.integers(0, (n_slices - 1 - s0) // h + 1))
            assert b.log_ratio_coarse(v_old, v_new, s0, e, level) == pytest.approx(
                a.log_ratio_coarse(v_old, v_new, s0, e, level), rel=1e-12, abs=1e-14
            )
