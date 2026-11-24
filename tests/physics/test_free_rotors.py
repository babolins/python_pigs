"""Physics validation: free rotors with ``Psi_T = 1`` and ``V = 0``.

Built as ``System(3, rotation=LinearRotor(B=[0.5, 1, 2]))`` (a different ``B`` per particle
exercises the per-particle propagator tables), ``pigs.Potential()`` and ``ConstantTrial``.

Reference: exact for any action, since ``V = 0`` makes the action the free propagator, which
composes exactly. The path density is then the product of free links on a chain with
uniform (``Psi_T = 1``) ends, so every orientation is uniform at every slice, ``E = 0``
exactly (``E_L = 0`` and ``V = 0``), and the Legendre expansion of the free propagator gives
``<P_l(u_s . u_s')> = exp(-B l(l + 1) tau |s - s'|)`` for each particle
(``free_rotor_correlation``). No systematic error enters.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest

import pigs
from helpers.physics import collect
from helpers.reference import free_rotor_correlation
from helpers.stats import DEFAULT_ALPHA, assert_mean_close

pytestmark = [pytest.mark.slow, pytest.mark.filterwarnings("error")]

B_VALUES = np.array([0.5, 1.0, 2.0])
BETA = 1.0  # B beta = 0.5 for the slowest rotor: end-to-end <P_1> = exp(-2 * 0.5 * 1) = 0.37
N_SLICES = 41  # tau = 1/40
CENTER = (N_SLICES - 1) // 2
SEED = 20260211
N_BURN = 400
N_BLOCKS = 256
SWEEPS_PER_BLOCK = 2000
N_BINS = 20
LS = (1, 2)
TAU = BETA / (N_SLICES - 1)
# (s, s') pairs: end to end, neighbours, around the centre, and a few others.
PAIRS = (
    (0, N_SLICES - 1),
    (0, 1),
    (CENTER, CENTER + 1),
    (CENTER - 1, CENTER + 1),
    (CENTER - 5, CENTER + 5),
    (CENTER - 10, CENTER + 10),
    (0, CENTER),
    (3, 17),
    (N_SLICES - 4, N_SLICES - 1),
)


class SliceCorrelations(pigs.ObservableBase):
    """``P_l(u_{s,i} . u_{s',i})`` for ``l = 1, 2``, every pair in ``PAIRS``, every
    particle: shape ``(len(PAIRS), 2, N)``."""

    name = "correlations"
    shape = (len(PAIRS), len(LS), len(B_VALUES))

    def measure(self, view: pigs.PathView) -> np.ndarray:
        u = view.u
        out = np.empty(self.shape)
        for k, (s, t) in enumerate(PAIRS):
            c = np.sum(u[s] * u[t], axis=1)
            out[k, 0] = c
            out[k, 1] = 0.5 * (3 * c * c - 1)
        return out


@cache
def simulation() -> pigs.Simulation:
    return pigs.Simulation(
        pigs.System(len(B_VALUES), rotation=pigs.LinearRotor(B=B_VALUES)),
        pigs.Potential(),
        pigs.ConstantTrial(),
        pigs.TimeGrid(BETA, N_SLICES),
        # Not the default schedule: its rigid move accepts everything for V = 0, which
        # the tuner reports as a warning (acceptance 1 at the upper scale bound).
        moves=pigs.MoveSchedule([(pigs.Bisection("rotation", levels=3), 1.0)]),
        observables=[
            pigs.MixedEnergy(),
            pigs.Polarization(),
            pigs.OrientationHistogram(N_BINS),
            SliceCorrelations(),
        ],
        rng=SEED,
    )


@cache
def samples():
    sim = simulation()
    # Not tuned: the only move is a bisection, whose scale tuning leaves alone.
    sim.equilibrate(N_BURN)
    return collect(sim, N_BLOCKS, SWEEPS_PER_BLOCK)


def test_energy_is_zero():
    """Every sample of V_c, T and E_mix is exactly 0 (E_L = 0 for Psi_T = 1 and V = 0)."""
    data = samples()  # first, so that the chain does not depend on the test order
    assert_mean_close(data["energy"], np.zeros(3), atol=1e-12)
    sim = simulation()
    for _ in range(200):
        sim.sweep()
        assert sim.measure()["energy"] == pytest.approx(np.zeros(3), abs=1e-12)


def test_orientations_are_uniform():
    """Centre-slice cos(theta) histogram (20 bins, every bin 1/2, Holm over the bins) and
    zero mean polarisation."""
    data = samples()
    result = assert_mean_close(data["cos_theta"], 0.5, alpha=DEFAULT_ALPHA / 2)
    print("histogram max |z|", np.abs(result.z).max())
    result = assert_mean_close(data["polarization"], 0.0, alpha=DEFAULT_ALPHA / 2)
    print("polarization SE", result.error, "z", result.z)


def expected_correlations(tau: float = TAU) -> np.ndarray:
    out = np.empty(SliceCorrelations.shape)
    for k, (s, t) in enumerate(PAIRS):
        for j, l in enumerate(LS):
            out[k, j] = [free_rotor_correlation(l, b, tau, t - s) for b in B_VALUES]
    return out


def test_slice_correlations_match_free_propagator():
    """<P_l(u_s . u_s')> = exp(-B_i l (l + 1) tau |s - s'|) for l = 1, 2, every particle and
    slice pair (one Holm-corrected test over all of them)."""
    data = samples()["correlations"]
    result = assert_mean_close(data, expected_correlations())
    print("correlations: max |z|", np.abs(result.z).max(), "max SE", result.error.max())
    # Sensitivity: tau off by 5% is inconsistent with the samples.
    z_wrong = (result.mean - expected_correlations(1.05 * TAU)) / result.error
    print("sensitivity tau x 1.05: max |z|", np.abs(z_wrong).max())
    assert np.abs(z_wrong).max() > 3.9
