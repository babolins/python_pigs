"""Physics regression: one particle with a 1D translation and a linear rotor, coupled,

    V = k x^2 / 2 - g x cos(theta) - u cos(theta),    H = -lam d^2/dx^2 + B L^2 + V,

a user one-body ``pigs.Potential``, with trial ``GaussianTrial(alpha) * FieldAlignedRotorTrial(a)``.
The field ``u`` breaks the symmetry ``x -> -x, theta -> pi - theta`` of the coupling term, so
``<x>`` and ``<cos theta>`` do not vanish and ``<x cos theta>`` carries the coupling.

Reference: ``V`` and the trial are axially symmetric, so the sampled density lives in the
``m = 0`` sector, and ``TransferMatrix.translation_rotor_m0`` gives the exact finite-``tau``
marginals of the discrete path density (translation grid times Gauss-Legendre rotor nodes,
free links as Kronecker factors) for either action. No ``tau`` error enters a comparison.

Two configurations exercise both DOFs' moves and both actions:

- ``default``: ``moves=None`` (bisection and rigid move for each DOF), extrapolated action;
- ``single``: an explicit ``MoveSchedule`` of ``SingleBead`` moves for both DOFs, primitive
  action.

The coupling ``g x cos(theta)`` is only sampled correctly if both DOFs' moves see the other
DOF's coordinate, so a move that ignored it would bias ``<x cos theta>`` and the energies;
each configuration asserts that its samples reject ``g`` off by 5%.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest
from numba import njit

import pigs
from helpers.physics import collect
from helpers.reference import EXTRAPOLATED, PRIMITIVE, ActionBlock, TransferMatrix
from helpers.stats import assert_mean_close

pytestmark = [pytest.mark.slow, pytest.mark.filterwarnings("error")]

LAM = 0.5
B = 1.0
K = 1.0
G = 1.0
FIELD = 1.0  # u
TRIAL_ALPHA = 0.45  # Gaussian trial, near the exact oscillator value for these parameters
TRIAL_A = 0.5  # field-aligned rotor trial

BETA = 4.0
N_SLICES = 33  # tau = 1/8
SEEDS = {"default": 20260201, "single": 20260202}
N_TUNE = 300
N_BURN = 300
N_BLOCKS = 256
# Single-bead moves decorrelate slowly (errors ~5x those of the default schedule per sweep).
SWEEPS_PER_BLOCK = {"default": 2000, "single": 6000}

CONFIGS = ("default", "single")
ACTIONS = {"default": EXTRAPOLATED, "single": PRIMITIVE}


@njit(nogil=True)
def coupled(x, u, p, species_p, params):  # pragma: no cover - compiled
    """V = k x^2 / 2 - g x cos(theta) - u cos(theta); params = (k, g, u)."""
    return 0.5 * params[0] * x[0] * x[0] - params[1] * x[0] * u[2] - params[2] * u[2]


class CenterXZ(pigs.ObservableBase):
    """``(x, cos theta, x cos theta)`` at the centre slice."""

    name = "xz"
    shape = (3,)

    def measure(self, view: pigs.PathView) -> np.ndarray:
        x, u = view.center()
        return np.array([x[0, 0], u[0, 2], x[0, 0] * u[0, 2]])


@cache
def reference(config: str, g: float = G) -> np.ndarray:
    """Exact ``(V_c, T, E_mix, <x>, <cos theta>, <x cos theta>)`` of ``config`` at coupling
    ``g``, as an array."""
    action: ActionBlock = ACTIONS[config]

    def potential(x, z):
        return 0.5 * K * x * x - g * x * z - FIELD * z

    def local_energy(x, z):
        kinetic = LAM * (2 * TRIAL_ALPHA - 4 * TRIAL_ALPHA**2 * x * x)
        kinetic = kinetic + B * (2 * TRIAL_A * z - TRIAL_A**2 * (1 - z * z))
        return kinetic + potential(x, z)

    tm = TransferMatrix.translation_rotor_m0(
        lam=LAM,
        B=B,
        potential=potential,
        log_psi=lambda x, z: -TRIAL_ALPHA * x * x + TRIAL_A * z,
        local_energy=local_energy,
        beta=BETA,
        n_slices=N_SLICES,
        action=action,
    )
    c = tm.center
    values = np.array(
        [
            *tm.energy(),
            tm.expectation(tm.x, c),
            tm.expectation(tm.z, c),
            tm.expectation(tm.x * tm.z, c),
        ]
    )
    return values


@cache
def simulation(config: str) -> pigs.Simulation:
    system = pigs.System(1, translation=pigs.Translation(1, LAM), rotation=pigs.LinearRotor(B=B))
    potential = pigs.Potential(one_body=coupled, params=np.array([K, G, FIELD]))
    trial = pigs.GaussianTrial(TRIAL_ALPHA) * pigs.FieldAlignedRotorTrial(TRIAL_A)
    moves = None
    action = None  # the default, extrapolated
    if config == "single":
        moves = pigs.MoveSchedule(
            [(pigs.SingleBead("translation"), 1.0), (pigs.SingleBead("rotation"), 1.0)]
        )
        action = pigs.PrimitiveAction()
    return pigs.Simulation(
        system,
        potential,
        trial,
        pigs.TimeGrid(BETA, N_SLICES),
        action=action,
        moves=moves,
        observables=[pigs.MixedEnergy(), CenterXZ()],
        rng=SEEDS[config],
    )


@cache
def samples(config: str) -> np.ndarray:
    """Block means of ``(V_c, T, E_mix, <x>, <cos theta>, <x cos theta>)``, one particle."""
    sim = simulation(config)
    sim.equilibrate(N_TUNE, tune=True)
    sim.equilibrate(N_BURN)
    data = collect(sim, N_BLOCKS, SWEEPS_PER_BLOCK[config])
    return np.column_stack([data["energy"], data["xz"]])


@pytest.mark.parametrize("config", CONFIGS)
def test_matches_transfer_matrix(config):
    """Energy components and the centre <x>, <cos theta>, <x cos theta> against the exact
    finite-tau transfer matrix; the same samples reject g off by 5%."""
    result = assert_mean_close(samples(config), reference(config))
    wrong = reference(config, 1.05 * G)
    z_wrong = (result.mean - wrong) / result.error
    print(config, "SE", result.error, "z", result.z, "z(g x 1.05)", z_wrong)
    assert np.abs(z_wrong).max() > 3.9
