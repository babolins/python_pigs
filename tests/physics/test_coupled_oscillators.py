"""Physics validation: two coupled 1D oscillators (the legacy ``int_1d_harmonic_oscillators``
problem).

System: ``V = x1^2/2 + x2^2/2 + GAMMA^2 (x1 - x2)^2 / 2`` with ``m = 1`` (``lam = 1/2``).
In the normal modes ``X = (x1 + x2)/sqrt 2`` and ``r = (x1 - x2)/sqrt 2`` it is two
independent oscillators with ``omega_c = 1`` and ``omega_r = sqrt(1 + 2 GAMMA^2)``, so
``E_0 = (1 + sqrt(1 + 2 GAMMA^2)) / 2``. The exact trial function is
``Psi_T = exp(-a (x1^2 + x2^2) - c (x1 - x2)^2)`` with the ``a`` and ``c`` of
:class:`helpers.physics.HarmonicCluster`.

References (all exact):

- zero variance: with the exact trial ``E_L = E_0`` for every configuration, so every
  ``E_mix`` sample equals ``E_0`` under any action;
- finite tau, primitive action: the path density is Gaussian and
  :class:`helpers.reference.GaussianPath` gives ``(V_c, T, E_mix)`` exactly at the same
  ``beta`` and ``M``, for any (non-exact) trial;
- extrapolated action, non-exact trial: ``E_mix(beta) -> E_0`` as ``beta -> infinity``.
  The beta error is bounded rigorously (see ``beta_bound``): ``0 <= E_mix - E_0 <=
  exp(-beta Delta) (<H>_T - E_0) / |c_0|^2``, with ``c_0`` the normalised overlap of the
  trial with the ground state. The trial is even in both normal modes, so it overlaps only
  states with even quanta in each mode, and the lowest excited one is two quanta of the
  slow mode: ``Delta = 2 omega_c``. ``<H>_T`` and ``c_0`` are exact (Gaussians, product
  over the modes). The tau error of the extrapolated action is *estimated* (not bounded)
  from the exact transfer matrix of one 1D oscillator per normal mode at the same tau; the
  action does not factorise over the modes exactly, so this is an order of magnitude.
"""

from __future__ import annotations

import functools

import numpy as np
import pytest

import pigs
from helpers.harness import SharedSimulation
from helpers.physics import HarmonicCluster, collect
from helpers.reference import EXTRAPOLATED, TransferMatrix
from helpers.stats import DEFAULT_ALPHA, assert_mean_close

pytestmark = pytest.mark.slow

GAMMA = 1.0
LAM = 0.5
CLUSTER = HarmonicCluster(n=2, ndim=1, lam=LAM, k_trap=1.0, k_pair=GAMMA**2)
N = CLUSTER.n

# Exact trial parameters and a deliberately different (non-exact) trial, c != 0.
TRIAL_A, TRIAL_C = 0.45, 0.3

# Zero-variance runs and the exact primitive comparison.
BETA_SHORT, M_SHORT = 1.0, 17  # tau = 0.0625
# Extrapolated action: (M - 1) % 8 == 0.
BETA_LONG, M_LONG = 5.0, 33  # tau = 0.15625

N_TUNE, N_BURN = 1000, 1000
N_BLOCKS, SWEEPS_PER_BLOCK = 512, 800
N_ZERO = 300  # per-sweep samples in the zero-variance runs

# Explicit 1-level schedules (covering the smallest bisection) for every run but the
# non-exact extrapolated one, which uses the default schedule.
SHORT_MOVES = pigs.MoveSchedule(
    [
        (pigs.Bisection("translation", levels=1), 1.0),
        (pigs.RigidMove("translation"), 1 / (9 * M_SHORT)),
    ]
)
LONG_MOVES = pigs.MoveSchedule(
    [
        (pigs.Bisection("translation", levels=1), 1.0),
        (pigs.RigidMove("translation"), 1 / (9 * M_LONG)),
    ]
)


@functools.cache
def _build(kind: str) -> SharedSimulation:
    """One build per configuration; ``kind`` names it."""
    exact = kind.startswith("exact")
    trial = CLUSTER.exact_trial() if exact else CLUSTER.trial(TRIAL_A, TRIAL_C)
    if kind == "exact-primitive":
        action, grid = pigs.PrimitiveAction(), pigs.TimeGrid(BETA_SHORT, M_SHORT)
    elif kind == "exact-extrapolated":
        action, grid = pigs.ExtrapolatedAction(), pigs.TimeGrid(BETA_LONG, M_LONG)
    elif kind == "primitive":
        action, grid = pigs.PrimitiveAction(), pigs.TimeGrid(BETA_SHORT, M_SHORT)
    else:
        assert kind == "extrapolated"
        action, grid = pigs.ExtrapolatedAction(), pigs.TimeGrid(BETA_LONG, M_LONG)
    if kind == "extrapolated":
        moves = None
    else:
        moves = SHORT_MOVES if grid.n_slices == M_SHORT else LONG_MOVES
    sim = pigs.Simulation(
        CLUSTER.system(),
        CLUSTER.potential(),
        trial,
        grid,
        action=action,
        moves=moves,
        observables=[pigs.MixedEnergy()],
        rng=2024,
    )
    return SharedSimulation(sim)


@functools.cache
def _zero_variance_samples(kind: str) -> tuple[np.ndarray, np.ndarray]:
    """Per-sweep total ``E_mix`` and ``V_c`` with the exact trial."""
    sim = _build(kind).fresh(7)
    sim.equilibrate(N_TUNE, tune=True)
    sim.equilibrate(N_BURN)
    out = np.empty((N_ZERO, 3))
    for i in range(N_ZERO):
        sim.sweep()
        out[i] = sim.measure()["energy"] * N
    return out[:, 2], out[:, 0]


@functools.cache
def _samples(kind: str) -> np.ndarray:
    """Block means of the per-particle ``(V_c, T, E_mix)``, shape ``(n_blocks, 3)``."""
    sim = _build(kind).fresh(11)
    sim.equilibrate(N_TUNE, tune=True)
    sim.equilibrate(N_BURN)
    return collect(sim, N_BLOCKS, SWEEPS_PER_BLOCK)["energy"]


def exact_e0() -> float:
    return (1.0 + np.sqrt(1.0 + 2.0 * GAMMA**2)) / 2.0


def test_ground_state_energy_formula():
    """``HarmonicCluster.e0`` is the legacy formula ``(1 + sqrt(1 + 2 gamma^2)) / 2``."""
    assert CLUSTER.e0 == pytest.approx(exact_e0(), rel=1e-14)
    assert CLUSTER.omega_c == pytest.approx(1.0)
    assert CLUSTER.omega_r == pytest.approx(np.sqrt(1.0 + 2.0 * GAMMA**2))


@pytest.mark.parametrize("kind", ["exact-primitive", "exact-extrapolated"])
def test_exact_trial_has_zero_variance(kind):
    """With the exact trial every per-sweep ``E_mix`` sample equals ``E_0`` (to 1e-12
    relative) for both actions, while ``V_c`` does fluctuate (the check is not vacuous)."""
    e_mix, v_c = _zero_variance_samples(kind)
    np.testing.assert_allclose(e_mix, CLUSTER.e0, rtol=1e-12, atol=0.0)
    assert v_c.std() > 0.05 * v_c.mean()


def test_primitive_action_exact_at_finite_tau():
    """Primitive action, non-exact trial with ``c != 0``: ``(V_c, T, E_mix)`` x N equal the
    exact ``GaussianPath`` values at the same ``beta`` and ``M``."""
    ref = np.array(CLUSTER.gaussian_path(BETA_SHORT, M_SHORT, TRIAL_A, TRIAL_C).energy())
    assert_mean_close(_samples("primitive") * N, ref)


def test_primitive_action_rejects_wrong_references():
    """The same samples are inconsistent with a wrong trial parameter (c = 0 in the
    reference) and a 5% larger pair spring."""
    samples = _samples("primitive") * N
    wrong_c = np.array(CLUSTER.gaussian_path(BETA_SHORT, M_SHORT, TRIAL_A, 0.0).energy())
    stiff = HarmonicCluster(N, 1, LAM, 1.0, 1.05 * GAMMA**2)
    wrong_k = np.array(stiff.gaussian_path(BETA_SHORT, M_SHORT, TRIAL_A, TRIAL_C).energy())
    for wrong in (wrong_c, wrong_k):
        with pytest.raises(AssertionError):
            assert_mean_close(samples, wrong, alpha=DEFAULT_ALPHA / 2)


# ------------------------------------------------------- extrapolated action, E_0


def beta_bound(beta: float) -> float:
    """Rigorous bound on ``E_mix(beta) - E_0``: ``exp(-beta Delta) (<H>_T - E_0) / c_0^2``.

    Per normal mode (``H = p^2/2 + omega^2 q^2/2``, ``Psi_T = exp(-alpha q^2)``):
    ``<H>_T = alpha/2 + omega^2/(8 alpha)`` and ``|c_0|^2 = sqrt(2 alpha omega) /
    (omega/2 + alpha)``; modes multiply for ``c_0`` and add for ``<H>_T``.
    ``alpha_c = a`` and ``alpha_r = a + 2 c``.
    """
    modes = [(CLUSTER.omega_c, TRIAL_A), (CLUSTER.omega_r, TRIAL_A + 2.0 * TRIAL_C)]
    h_t = sum(al / 2.0 + w**2 / (8.0 * al) for w, al in modes)
    c0_sq = np.prod([np.sqrt(2.0 * al * w) / (w / 2.0 + al) for w, al in modes])
    delta = 2.0 * CLUSTER.omega_c
    return float(np.exp(-beta * delta) * (h_t - CLUSTER.e0) / c0_sq)


def tau_error_estimate() -> float:
    """ESTIMATE (not a bound) of the tau error of ``E_mix`` with the extrapolated action:
    the sum over the two normal modes of ``E_mix`` from the 1D transfer matrix at the same
    ``beta`` and ``M`` minus ``omega / 2``, ignoring the (negligible) beta error."""
    total = 0.0
    for omega, alpha in ((CLUSTER.omega_c, TRIAL_A), (CLUSTER.omega_r, TRIAL_A + 2 * TRIAL_C)):
        k = omega**2  # V = k q^2 / 2 with m = 1
        tm = TransferMatrix.translation_1d(
            lam=LAM,
            potential=lambda x, k=k: 0.5 * k * x**2,
            log_psi=lambda x, alpha=alpha: -alpha * x**2,
            local_energy=lambda x, k=k, alpha=alpha: (
                LAM * (2 * alpha - 4 * alpha**2 * x**2) + 0.5 * k * x**2
            ),
            beta=BETA_LONG,
            n_slices=M_LONG,
            action=EXTRAPOLATED,
        )
        total += tm.energy()[2] - omega / 2.0
    return total


def test_extrapolated_action_reaches_ground_state_energy():
    """Extrapolated action, default schedule, non-exact trial: total ``E_mix`` agrees with
    ``E_0`` within the statistical error; the rigorous beta bound and the estimated tau
    error are each below 0.2 x the standard error."""
    samples = _samples("extrapolated") * N
    result = assert_mean_close(samples[:, 2], CLUSTER.e0)
    beta_err, tau_err = beta_bound(BETA_LONG), tau_error_estimate()
    assert 0.0 < beta_err < 0.2 * result.error[()]
    assert abs(tau_err) < 0.2 * result.error[()]
