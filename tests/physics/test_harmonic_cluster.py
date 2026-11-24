"""Physics validation: interacting harmonic cluster, N = 6 particles in d = 3.

System: ``V = k_trap/2 sum_i |x_i|^2 + k_pair/2 sum_{i<j} |x_i - x_j|^2`` with ``lam = 1/2``
(``E_0 = 16.5``; centre of mass at ``omega = 1``, five relative modes at ``omega = 2``). It
exercises the many-partner paths of the code: the energy cache and the acceptance updates
of every partner, under each move type and cache strategy.

Reference: with the primitive action and a Gaussian trial (here a non-exact
``GaussianTrial(a) * pair_gaussian_trial(c)``, ``c != 0``) the path density is exactly
Gaussian, so :class:`helpers.reference.GaussianPath` gives, at the same ``beta`` and ``M``
(finite tau, no systematic error), ``(V_c, T, E_mix)`` and the full bead covariance. Each
configuration compares all three energy components and the particle- and
dimension-averaged self and cross covariances between slices ``(s, s')``.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pytest

import pigs
from helpers.harness import SharedSimulation
from helpers.physics import HarmonicCluster, collect
from helpers.stats import DEFAULT_ALPHA, assert_mean_close

pytestmark = pytest.mark.slow

CLUSTER = HarmonicCluster(n=6, ndim=3, lam=0.5, k_trap=1.0, k_pair=0.5)
N, D = CLUSTER.n, CLUSTER.ndim

BETA, M = 1.0, 17  # tau = 1/16
CENTER = (M - 1) // 2
# Non-exact trial with c != 0 (about 0.8 x the exact a and 1.3 x the exact c): its E_mix
# variance is much smaller than a poor trial's. V_c and the covariances do not depend on it.
TRIAL_A, TRIAL_C = 0.4, 0.11

N_TUNE, N_BURN = 1000, 500
N_BLOCKS, SWEEPS_PER_BLOCK = 256, 400
N_ZERO = 200

# Slice pairs (s, s'): s in {0, centre} against every s', plus the diagonal.
PAIRS = sorted(
    {(s, t) for s in (0, CENTER) for t in range(M)} | {(s, s) for s in range(M)},
)
PAIR_S = np.array([p[0] for p in PAIRS])
PAIR_T = np.array([p[1] for p in PAIRS])


class BeadCovariance(pigs.ObservableBase):
    """Particle- and dimension-averaged covariance of the beads at the slice pairs ``PAIRS``:
    ``[:, 0]`` the self covariance ``(1/(N d)) sum_i x_{i,s} . x_{i,s'}`` and ``[:, 1]`` the
    cross covariance ``(1/(N (N-1) d)) sum_{i != j} x_{i,s} . x_{j,s'}``."""

    name = "covariance"
    shape = (len(PAIRS), 2)

    def measure(self, view: pigs.PathView) -> np.ndarray:
        x = view.x
        self_ = np.einsum("pid,pid->p", x[PAIR_S], x[PAIR_T]) / (N * D)
        total = np.einsum("pd,pd->p", x[PAIR_S].sum(axis=1), x[PAIR_T].sum(axis=1))
        cross = (total - self_ * (N * D)) / (N * (N - 1) * D)
        return np.stack([self_, cross], axis=1)


def reference_covariance(path_cov: np.ndarray) -> np.ndarray:
    """The same averages of ``GaussianPath.covariance`` (shape ``(M, n, M, n)``)."""
    cov = path_cov.reshape(M, N, D, M, N, D)
    self_ = np.einsum("sidtie->st", cov) / (N * D)
    total = np.einsum("sidtje->st", cov)
    cross = (total - self_ * (N * D)) / (N * (N - 1) * D)
    return np.stack([self_[PAIR_S, PAIR_T], cross[PAIR_S, PAIR_T]], axis=1)


SEEDS = {"C1": 101, "C2": 102, "C3": 103}


@dataclass(frozen=True)
class Config:
    name: str
    schedule: pigs.MoveSchedule
    cache: Literal["none", "particle", "pair"]


CONFIGS = {
    # C1: bisection + rigid translations, per-particle cache.
    "C1": Config(
        "C1",
        pigs.MoveSchedule(
            [
                (pigs.Bisection("translation", levels=2), 1.0),
                (pigs.RigidMove("translation"), 3 / (9 * M)),
            ]
        ),
        "particle",
    ),
    # C2: single-bead + rigid translations, pair cache.
    "C2": Config(
        "C2",
        pigs.MoveSchedule(
            [
                (pigs.SingleBead("translation"), 1.0),
                (pigs.RigidMove("translation"), 1 / (9 * M)),
            ]
        ),
        "pair",
    ),
    # C3: bisection only, no cache.
    "C3": Config(
        "C3",
        pigs.MoveSchedule([(pigs.Bisection("translation", levels=2), 1.0)]),
        "none",
    ),
}


@functools.cache
def _build(name: str) -> SharedSimulation:
    """One build per configuration (every build compiles its own kernels)."""
    cfg = CONFIGS[name]
    sim = pigs.Simulation(
        CLUSTER.system(),
        CLUSTER.potential(),
        CLUSTER.trial(TRIAL_A, TRIAL_C),
        pigs.TimeGrid(BETA, M),
        action=pigs.PrimitiveAction(),
        moves=cfg.schedule,
        observables=[pigs.MixedEnergy(), BeadCovariance()],
        rng=SEEDS[name],
        cache=cfg.cache,
    )
    return SharedSimulation(sim)


@functools.cache
def _samples(name: str) -> dict[str, np.ndarray]:
    sim = _build(name).fresh()
    sim.equilibrate(N_TUNE, tune=True)
    sim.equilibrate(N_BURN)
    return collect(sim, N_BLOCKS, SWEEPS_PER_BLOCK)


def _reference_energy(cluster: HarmonicCluster = CLUSTER, c: float = TRIAL_C) -> np.ndarray:
    return np.array(cluster.gaussian_path(BETA, M, TRIAL_A, c).energy())


@pytest.mark.parametrize("name", list(CONFIGS))
def test_energy_components_match_exact(name):
    """``(V_c, T, E_mix)`` x N equal the exact ``GaussianPath`` values."""
    assert_mean_close(_samples(name)["energy"] * N, _reference_energy())


@pytest.mark.parametrize("name", list(CONFIGS))
def test_bead_covariance_matches_exact(name):
    """Self and cross bead covariances at the slice pairs ``PAIRS`` equal those of
    ``GaussianPath.covariance`` (Holm across all components)."""
    path = CLUSTER.gaussian_path(BETA, M, TRIAL_A, TRIAL_C)
    assert_mean_close(_samples(name)["covariance"], reference_covariance(path.covariance))


def test_wrong_references_are_rejected():
    """The C1 energies are inconsistent with a 5% stiffer pair spring and with ``c = 0`` in
    the reference (so the checks above can fail)."""
    samples = _samples("C1")["energy"] * N
    stiff = HarmonicCluster(N, D, CLUSTER.lam, CLUSTER.k_trap, 1.05 * CLUSTER.k_pair)
    for wrong in (_reference_energy(stiff), _reference_energy(c=0.0)):
        with pytest.raises(AssertionError):
            assert_mean_close(samples, wrong, alpha=DEFAULT_ALPHA / 2)


def test_exact_trial_has_zero_variance_with_extrapolated_action():
    """C4: exact trial, extrapolated action (M - 1 = 16 is a multiple of 8), default schedule:
    every per-sweep ``E_mix`` equals ``E_0`` to 1e-12 relative (while ``V_c`` fluctuates)."""
    sim = _build_exact().fresh(5)
    sim.equilibrate(N_TUNE, tune=True)
    sim.equilibrate(N_BURN)
    out = np.empty((N_ZERO, 3))
    for i in range(N_ZERO):
        sim.sweep()
        out[i] = sim.measure()["energy"] * N
    np.testing.assert_allclose(out[:, 2], CLUSTER.e0, rtol=1e-12, atol=0.0)
    assert out[:, 0].std() > 0.0


@functools.cache
def _build_exact() -> SharedSimulation:
    sim = pigs.Simulation(
        CLUSTER.system(),
        CLUSTER.potential(),
        CLUSTER.exact_trial(),
        pigs.TimeGrid(BETA, M),
        action=pigs.ExtrapolatedAction(),
        moves=None,  # the default schedule
        observables=[pigs.MixedEnergy()],
        rng=99,
    )
    return SharedSimulation(sim)
