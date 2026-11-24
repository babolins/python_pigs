"""Physics regression: four linear rotors, every pair coupled, in a field,

    H = sum_i B L_i^2 + sum_{i<j} alpha_ij z_i z_j + sum_i beta_i z_i^2 - u sum_i z_i,

with ``z_i = cos(theta_i)``, built from ``CouplingTensor(S) + ExternalField(u)`` with
``S[i, j] = S[j, i] = diag(0, 0, alpha_ij)`` (six distinct ``alpha_ij``, so each partner
matters) and the diagonal blocks ``S[i, i] = diag(0, 0, beta_i)`` (the tensor's one-body
term), with a ``FieldAlignedRotorTrial(a)`` on each rotor and no translation.

Reference: the potential and the trial are axially symmetric and depend on the polar angles
only, so the ground state lies in the ``m_i = 0`` sector, where
``TransferMatrix.rotors_m0(4, ...)`` gives the exact finite-``tau`` marginals of the
discrete path density for either action (product grid of 34 nodes per rotor, free link
integrated over the azimuths). No ``tau`` error enters a comparison against it.

Configurations (four ``Simulation`` builds, each serves several purposes):

* main: the default schedule (``moves=None``), ``cache="particle"`` (the default), the
  extrapolated action, ``M = 17``;
* ``cache="pair"``, the primitive action, ``M = 17``;
* the smallest valid ``M`` of each action (primitive ``M = 3``, extrapolated ``M = 9``), run
  with ``cache="pair"`` for the primitive and ``cache="particle"`` for the extrapolated
  action, so that each cache strategy is also exercised at a second action and grid.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest

import pigs
from helpers.physics import collect
from helpers.reference import EXTRAPOLATED, PRIMITIVE, ActionBlock, TransferMatrix
from helpers.stats import assert_mean_close

pytestmark = [pytest.mark.slow, pytest.mark.filterwarnings("error")]

N = 4
B = 1.0
FIELD = 2.0  # u
TRIAL_A = 1.0
# Upper-triangular pair couplings alpha_ij: distinct values, both signs, all |alpha_ij| >= 0.9
# so that a 10% error in any one of them is of comparable size.
ALPHA = np.array(
    [
        [0.0, 1.8, -1.2, 1.1],
        [0.0, 0.0, 1.5, -0.9],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 0.0],
    ]
)
BETAS = np.array([0.6, -0.4, 1.0, 0.2])  # one-body terms beta_i z_i^2
PAIRS = list(zip(*np.triu_indices(N, 1), strict=True))

BETA = 2.0
N_SLICES = 17  # tau = 1/8
SMALL_BETA = 1.0
N_TUNE = 300
N_BURN = 300
N_BLOCKS = 512
SWEEPS_PER_BLOCK = 500  # 256k sweeps per configuration
SEED = 20260102

# name -> (action, M, beta, cache strategy, bisection levels; None: the default schedule)
CONFIGS = {
    "main": (EXTRAPOLATED, N_SLICES, BETA, "particle", None),
    "pair": (PRIMITIVE, N_SLICES, BETA, "pair", 2),
    "small_primitive": (PRIMITIVE, 3, SMALL_BETA, "pair", 1),
    "small_extrapolated": (EXTRAPOLATED, 9, SMALL_BETA, "particle", None),
}


class CenterZ(pigs.ObservableBase):
    """``z_i`` for each rotor, then ``z_i z_j`` for each pair (row-major upper triangle),
    at the centre slice."""

    name = "centre_z"
    shape = (N + len(PAIRS),)

    def measure(self, view: pigs.PathView) -> np.ndarray:
        z = view.center()[1][:, 2]
        return np.concatenate([z, [z[i] * z[j] for i, j in PAIRS]])


def reference(
    beta: float, n_slices: int, action: ActionBlock, alpha: np.ndarray = ALPHA
) -> TransferMatrix:
    def potential(z):
        return np.einsum("ij,in,jn->n", alpha, z, z) + BETAS @ z**2 - FIELD * z.sum(0)

    def local_energy(z):
        kinetic = B * (2 * TRIAL_A * z - TRIAL_A**2 * (1 - z * z))
        return kinetic.sum(0) + potential(z)

    return TransferMatrix.rotors_m0(
        N,
        B=B,
        potential=potential,
        log_psi=lambda z: TRIAL_A * z.sum(0),
        local_energy=local_energy,
        beta=beta,
        n_slices=n_slices,
        action=action,
    )


def expected(tm: TransferMatrix) -> np.ndarray:
    """(V_c, T, E_mix), <z_i>, <z_i z_j> at the centre slice."""
    p = tm.marginal(tm.center)
    pairs = [p @ (tm.z[i] * tm.z[j]) for i, j in PAIRS]
    return np.array([*tm.energy(), *(p @ tm.z.T), *pairs])


@cache
def exact(name: str, wrong_pair: tuple[int, int] | None = None) -> np.ndarray:
    """Reference vector of a configuration; ``wrong_pair`` puts that alpha_ij off by 10%."""
    action, n_slices, beta, _, _ = CONFIGS[name]
    alpha = ALPHA.copy()
    if wrong_pair is not None:
        alpha[wrong_pair] *= 1.1
    return expected(reference(beta, n_slices, action, alpha))


@cache
def simulation(name: str) -> pigs.Simulation:
    action, n_slices, beta, cache_strategy, levels = CONFIGS[name]
    s = np.zeros((N, N, 3, 3))
    for i in range(N):
        s[i, i, 2, 2] = BETAS[i]
        for j in range(i + 1, N):
            s[i, j, 2, 2] = s[j, i, 2, 2] = ALPHA[i, j]
    moves = (
        None
        if levels is None
        else pigs.MoveSchedule(
            [(pigs.Bisection("rotation", levels=levels), 1.0), (pigs.RigidMove("rotation"), 0.1)]
        )
    )
    return pigs.Simulation(
        pigs.System(N, rotation=pigs.LinearRotor(B=B)),
        pigs.CouplingTensor(s) + pigs.ExternalField(FIELD),
        pigs.FieldAlignedRotorTrial(TRIAL_A),
        pigs.TimeGrid(beta, n_slices),
        action=pigs.PrimitiveAction() if action is PRIMITIVE else pigs.ExtrapolatedAction(),
        moves=moves,
        observables=[pigs.MixedEnergy(), CenterZ()],
        rng=SEED,
        cache=cache_strategy,
    )


@cache
def samples(name: str) -> np.ndarray:
    """Block means of ``(V_c, T, E_mix) x N, <z_i>, <z_i z_j>``, shape (n_blocks, 13)."""
    sim = simulation(name)
    sim.equilibrate(N_TUNE, tune=True)
    sim.equilibrate(N_BURN)
    data = collect(sim, N_BLOCKS, SWEEPS_PER_BLOCK)
    return np.column_stack([data["energy"] * N, data["centre_z"]])


@pytest.mark.parametrize("name", list(CONFIGS))
def test_matches_transfer_matrix(name):
    """All three energy components, the centre <z_i> per rotor and <z_i z_j> per pair
    against the exact finite-tau transfer matrix, in each configuration (default
    schedule, both cache strategies, both actions, smallest M of each action)."""
    data = samples(name)
    result = assert_mean_close(data, exact(name))
    print(name, "SE", np.round(result.error, 4), "z", np.round(result.z, 2))


def test_sensitivity_to_each_pair_coupling():
    """The main-run samples are inconsistent (|z| > 3.9 on some component) with any single
    alpha_ij off by 10%, so every partner is probed."""
    data = samples("main")
    result = assert_mean_close(data, exact("main"))
    for pair in PAIRS:
        wrong = exact("main", (int(pair[0]), int(pair[1])))
        z = (result.mean - wrong) / result.error
        print("alpha", pair, "x 1.1: max |z|", np.abs(z).max())
        assert np.abs(z).max() > 3.9, pair
