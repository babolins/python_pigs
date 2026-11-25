"""Time-step and imaginary-time convergence: the simulation reproduces the exact finite-tau
and finite-beta energies of a 1D quartic oscillator, for both actions.

System: one particle, ``lam = 1/2``, ``V = x^4`` (``QuarticTrap(1.0)``), ``GaussianTrial``.
Exact references:

* ``TransferMatrix.translation_1d`` at finite ``tau`` and ``beta`` for the primitive and the
  extrapolated action: ``(V_c, T, E_mix)`` of the discrete path, exact up to a grid that
  the helper checks and which ``helpers`` tests show is converged to ~1e-9.
* ``grid_1d_energies`` (sinc-DVR): ``E_0 = 0.66799``, ``E_1 = 2.39364``, ``E_2 = 4.69680``.

Two points on what is tested and how:

* The orders (primitive error ``~ tau^2``, extrapolated ``tau^6`` or better) are properties
  of the action formulas, which the transfer matrix shares with ``pigs``; the fast suite
  asserts them on the reference (``tests/helpers/test_reference.py``). Fitting exponents to
  Monte Carlo data would be statistically fragile. This file shows instead that the
  *simulation* reproduces the exact finite-tau energy at several ``tau`` for each action
  (so it inherits the orders), and that the Monte Carlo resolves the effect: the primitive
  action at the coarsest ``tau`` is inconsistent with ``E_0``, the extrapolated action at a
  fine ``tau`` is consistent with it with an exactly known error far below the standard
  error. (Testing both at the same ``tau`` is not possible: the primitive/extrapolated error
  ratio is 3 at ``tau = 1/4`` and 10 at ``1/8``, so the two demands, error ``> 3.9 SE``
  and error ``< 0.2 SE``, cannot both hold at one ``tau`` for the affordable ``SE``.)
* With a symmetric trial and an even potential the odd first excited state has zero
  overlap with the trial, so ``E_mix(beta) - E_0`` decays at rate ``E_2 - E_0``, not
  ``E_1 - E_0``. This is checked deterministically on the transfer matrix (log-linear fit
  over a window where it is resolvable), and statistically by the Monte Carlo agreeing with
  the transfer matrix at ``beta = 1/2, 1, 2`` (the first two are far from ``E_0``).

Systematic errors: none are left in the comparisons with the transfer matrix (same ``tau``,
``beta`` and action). The comparisons with ``E_0`` use ``beta = 8``, where
``exp(-beta (E_2 - E_0)) ~ 1e-14``, and the finite-tau error is the transfer matrix's own,
asserted against the standard error.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import numpy as np
import pytest

import pigs
from helpers.physics import collect
from helpers.reference import (
    EXTRAPOLATED,
    PRIMITIVE,
    ActionBlock,
    TransferMatrix,
    grid_1d_energies,
)
from helpers.stats import DEFAULT_ALPHA, assert_mean_close, binning_analysis

pytestmark = pytest.mark.slow

LAM = 0.5
X_MAX = 6.0
Z_WRONG = 3.9  # a wrong reference must be rejected at least this strongly
N_TUNE = 2000
N_BURN = 2000
N_BLOCKS = 400

E_LEVELS = grid_1d_energies(lambda x: x**4, lam=LAM, x_max=X_MAX, n_grid=301, n_levels=3)
E0, E1, E2 = (float(e) for e in E_LEVELS)

ALPHA_TAU = 0.8  # trial for the tau series: near-optimal for E_mix variance (0.6-1.0 flat)
ALPHA_BETA = 0.3  # deliberately poor, so that the beta error is resolvable
BETA_TAU = 8.0  # exp(-8 (E_2 - E_0)) ~ 1e-14


@dataclass(frozen=True)
class Config:
    """One build. ``levels = None`` is the default schedule (``moves=None``)."""

    action: str  # "primitive" or "extrapolated"
    beta: float
    n_slices: int
    alpha: float
    sweeps_per_block: int
    seed: int
    levels: int | None = 1
    tune: bool = True

    @property
    def tau(self) -> float:
        return self.beta / (self.n_slices - 1)


CONFIGS = {
    # tau series at beta = 8: tau = 1/2, 1/4 (primitive); 1/4, 1/8 (extrapolated)
    "prim_tau_1/2": Config("primitive", BETA_TAU, 17, ALPHA_TAU, 1000, 5001),
    "prim_tau_1/4": Config("primitive", BETA_TAU, 33, ALPHA_TAU, 1500, 5002),
    "extr_tau_1/4": Config("extrapolated", BETA_TAU, 33, ALPHA_TAU, 1250, 5003),
    "extr_tau_1/8": Config("extrapolated", BETA_TAU, 65, ALPHA_TAU, 1500, 5004, levels=None),
    # beta series at tau = 1/16, extrapolated; beta = 1/2 is also the smallest valid M = 9
    "beta_1/2": Config("extrapolated", 0.5, 9, ALPHA_BETA, 1250, 5005),
    "beta_1": Config("extrapolated", 1.0, 17, ALPHA_BETA, 1250, 5006),
    "beta_2": Config("extrapolated", 2.0, 33, ALPHA_BETA, 1250, 5007, levels=2),
    # smallest valid primitive M = 3 (the default schedule: one bisection level)
    "prim_M3": Config("primitive", 1.0, 3, ALPHA_TAU, 1000, 5008, levels=None),
}
PRIM_TAU = ("prim_tau_1/2", "prim_tau_1/4")
EXTR_TAU = ("extr_tau_1/4", "extr_tau_1/8")
BETA_SERIES = ("beta_1/2", "beta_1", "beta_2")

ACTIONS: dict[str, ActionBlock] = {"primitive": PRIMITIVE, "extrapolated": EXTRAPOLATED}


# ------------------------------------------------------------------ builders


def _moves(levels: int | None) -> pigs.MoveSchedule | None:
    if levels is None:
        return None
    return pigs.MoveSchedule(
        [
            (pigs.Bisection("translation", levels=levels), 1.0),
            (pigs.RigidMove("translation"), 0.1),
        ]
    )


@functools.cache
def _samples(name: str) -> np.ndarray:
    """Block means of ``(V_c, T, E_mix)``, shape ``(n_blocks, 3)``; run once per module."""
    c = CONFIGS[name]
    action = pigs.PrimitiveAction() if c.action == "primitive" else pigs.ExtrapolatedAction()
    sim = pigs.Simulation(
        pigs.System(1, translation=pigs.Translation(1, LAM)),
        pigs.QuarticTrap(1.0),
        pigs.GaussianTrial(c.alpha),
        pigs.TimeGrid(c.beta, c.n_slices),
        action=action,
        moves=_moves(c.levels),
        observables=[pigs.MixedEnergy()],
        rng=c.seed,
    )
    if c.tune:
        sim.equilibrate(N_TUNE, tune=True)
    sim.equilibrate(N_BURN)
    return collect(sim, N_BLOCKS, c.sweeps_per_block)["energy"]


def _tm(beta: float, n_slices: int, action: str, alpha: float) -> TransferMatrix:
    return TransferMatrix.translation_1d(
        lam=LAM,
        potential=lambda x: x**4,
        log_psi=lambda x: -alpha * x**2,
        local_energy=lambda x: LAM * (2 * alpha - 4 * alpha**2 * x**2) + x**4,
        beta=beta,
        n_slices=n_slices,
        action=ACTIONS[action],
        x_max=X_MAX,
    )


@functools.cache
def _exact(name: str, action: str | None = None) -> np.ndarray:
    """Exact ``(V_c, T, E_mix)`` at the configuration's finite ``tau``, ``beta`` (optionally
    with the other action: a deliberately wrong reference)."""
    c = CONFIGS[name]
    return np.array(_tm(c.beta, c.n_slices, action or c.action, c.alpha).energy())


def _z(series: np.ndarray, expected: np.ndarray | float) -> np.ndarray:
    flat = series.reshape(len(series), -1)
    exp = np.broadcast_to(expected, flat.shape[1:])
    return np.array(
        [
            (flat[:, i].mean() - exp[i]) / binning_analysis(flat[:, i]).error
            for i in range(flat.shape[1])
        ]
    )


def _se(name: str) -> float:
    """Standard error of ``E_mix`` of a configuration."""
    return float(binning_analysis(_samples(name)[:, 2]).error)


def _other(action: str) -> str:
    return "extrapolated" if action == "primitive" else "primitive"


# --------------------------------------------------------------------- tests


# tau = 1/4 is deliberately coarse for x^4: some accepted blocks are coarse-dominated, so the
# extrapolated action warns. The comparison is with the exact transfer matrix of the same
# discretised weight, which includes those configurations, so the test stays exact.
@pytest.mark.filterwarnings("ignore:.*coarse-dominated block:RuntimeWarning")
@pytest.mark.parametrize("action,names", [("primitive", PRIM_TAU), ("extrapolated", EXTR_TAU)])
def test_energy_matches_exact_finite_tau(action: str, names: tuple[str, ...]):
    """All three energy components match the transfer matrix of the same action at each
    ``tau``; at the coarsest ``tau`` they are rejected (|z| > 3.9 in some component) by the
    transfer matrix of the other action, so the run is sensitive to the action formula."""
    for name in names:
        assert CONFIGS[name].action == action
        assert_mean_close(_samples(name), _exact(name), alpha=DEFAULT_ALPHA / len(names))
    coarsest = names[0]  # at finer tau the two actions differ by less than the noise
    wrong = np.max(np.abs(_z(_samples(coarsest), _exact(coarsest, _other(action)))))
    assert wrong > Z_WRONG, f"{coarsest}: other action only rejected at z = {wrong:.1f}"


def test_primitive_error_is_resolved_at_coarsest_tau():
    """Primitive action, ``tau = 1/2``: the exact finite-tau error of ``E_mix`` is more than
    3.9 standard errors (so the run is inconsistent with ``E_0``), and the finer ``tau = 1/4``
    run has a smaller exact error (ratio above 2.5: ~tau^2 is not yet reached at
    ``tau = 1/2``, and the order is asserted on the transfer matrix in the fast suite)."""
    name = PRIM_TAU[0]
    z = _z(_samples(name)[:, 2], E0)[0]
    assert abs(z) > Z_WRONG, f"z = {z:.1f}"
    err = [abs(_exact(n)[2] - E0) for n in PRIM_TAU]
    assert err[0] > Z_WRONG * _se(name)
    assert err[0] / err[1] > 2.5


def test_extrapolated_consistent_with_exact_ground_state():
    """Extrapolated action, ``tau = 1/8``, ``beta = 8``: the exact finite-tau error of
    ``E_mix`` is below 0.2 standard errors, so the run is consistent with ``E_0``. The
    primitive action at the same ``tau`` has an exact error ten times larger (asserted)."""
    name = EXTR_TAU[1]
    err = abs(_exact(name)[2] - E0)
    assert err < 0.2 * _se(name)
    assert_mean_close(_samples(name)[:, 2], E0)
    c = CONFIGS[name]
    prim_err = abs(_tm(c.beta, c.n_slices, "primitive", c.alpha).energy()[2] - E0)
    assert prim_err > 8 * err


def test_beta_decay_rate_is_second_excited_gap():
    """With an even trial and potential the odd level ``E_1`` does not contribute: on the
    exact transfer matrix (extrapolated, ``tau = 1/16``) ``E_mix(beta) - E_mix(inf)`` fits
    ``exp(-r beta)`` with ``r`` within 5% of ``E_2 - E_0 = 4.03`` over ``beta in [1, 2.5]``
    and far from ``E_1 - E_0 = 2.39``. ``E_mix(inf)`` is the same-tau value at ``beta = 6``
    (a finite-tau offset of -5e-5 in ``E_0``, which would otherwise bias the fit)."""
    tau = 1.0 / 16.0

    def e_mix(beta: float) -> float:
        return _tm(beta, round(beta / tau) + 1, "extrapolated", ALPHA_BETA).energy()[2]

    e_inf = e_mix(6.0)
    betas = np.arange(1.0, 2.5 + 1e-9, 0.5)
    excess = np.array([e_mix(b) - e_inf for b in betas])
    assert np.all(excess > 0)
    rate = -np.polyfit(betas, np.log(excess), 1)[0]
    assert rate == pytest.approx(E2 - E0, rel=0.05)
    assert abs(rate - (E1 - E0)) > 1.0


def test_energy_matches_exact_beta_series():
    """``beta = 1/2, 1, 2`` at ``tau = 1/16`` (extrapolated): all components match the
    transfer matrix. At ``beta = 1/2`` the run is also inconsistent with ``E_0`` (the beta
    error is 0.047, over 3.9 standard errors); at ``beta = 2`` it is consistent with it
    (exact beta + tau error 5e-5, under 0.2 standard errors). The ``beta = 1`` error
    (0.006) is about one standard error: used only for the match with the transfer matrix."""
    for name in BETA_SERIES:
        assert_mean_close(_samples(name), _exact(name), alpha=DEFAULT_ALPHA / len(BETA_SERIES))
    first, last = BETA_SERIES[0], BETA_SERIES[-1]
    z = _z(_samples(first)[:, 2], E0)[0]
    assert abs(z) > Z_WRONG, f"z = {z:.1f}"
    assert abs(_exact(last)[2] - E0) < 0.2 * _se(last)


def test_smallest_valid_slice_counts():
    """The smallest valid ``M`` for each action (primitive ``M = 3`` at ``tau = 1/2``,
    extrapolated ``M = 9`` at ``tau = 1/16``) reproduces the exact transfer-matrix energies
    (all components) and is far from ``E_0``: the exact values are a coarse-grid
    prediction, not the continuum one."""
    for name in ("prim_M3", "beta_1/2"):
        assert_mean_close(_samples(name), _exact(name), alpha=DEFAULT_ALPHA / 2)
        assert abs(_exact(name)[2] - E0) > Z_WRONG * _se(name)
