"""Physics regression: two coupled linear rotors in a field,

    H = B (L1^2 + L2^2) + alpha cos(theta1) cos(theta2) - u (cos(theta1) + cos(theta2)),

built from ``CouplingTensor(S) + ExternalField(u)`` with ``S[0, 1] = S[1, 0] = diag(0, 0, alpha)``
and a ``FieldAlignedRotorTrial(a)`` on each rotor (no translation).

Reference: everything depends on the polar angles only, and the potential and trial are
axially symmetric, so the ground state lies in the ``m1 = m2 = 0`` sector. There
``TransferMatrix.rotor_pair_m0`` gives the exact finite-``tau`` marginals of the discrete
path density for either action (the free link integrated over both azimuths, quadrature on
Gauss-Legendre nodes), so no ``tau`` or quadrature error enters a comparison against it.
``coupled_rotors_m0_energies`` (exact diagonalisation, converged in ``lmax``) gives ``E_0``.

Systematic error of the ``beta`` limit, ``E_mix(beta, M = 65, extrapolated)`` against
``E_0`` (both ``beta`` and ``tau`` errors at once): the transfer matrix at the same ``beta``
and ``M`` is the exact expectation of the sampled estimator, so test 3 asserts that
``|E_TM - E_0|`` is below 0.2 of the statistical error of the run.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest

import pigs
from helpers.physics import collect
from helpers.reference import (
    EXTRAPOLATED,
    PRIMITIVE,
    ActionBlock,
    TransferMatrix,
    coupled_rotors_m0_energies,
)
from helpers.stats import DEFAULT_ALPHA, assert_mean_close

pytestmark = [pytest.mark.slow, pytest.mark.filterwarnings("error")]

B = 1.0
COUPLING = 1.0  # alpha
FIELD = 1.0  # u
TRIAL_A = 0.4  # near the variance minimum of E_mix for these parameters (measured)
LMAX = 20  # diagonalisation basis, converged (see test_reference.py)

BETA = 5.0
N_SLICES = 41  # tau = 1/8
SEED = 20260101
N_TUNE = 400
N_BURN = 400
N_BLOCKS = 512
SWEEPS_PER_BLOCK = 3000  # 1.5M sweeps in all, ~0.05 ms each

# Smallest valid grids (edge case): primitive M = 3, extrapolated M = 9.
SMALL_BETA = 1.0
SMALL_RUNS = {"primitive": (PRIMITIVE, 3), "extrapolated": (EXTRAPOLATED, 9)}
SMALL_BLOCKS = 256
SMALL_SWEEPS = 100


class CenterZZ(pigs.ObservableBase):
    """``cos(theta1) cos(theta2)`` at the centre slice."""

    name = "z1z2"
    shape = ()

    def measure(self, view: pigs.PathView) -> np.ndarray:
        u = view.center()[1]
        return np.array(u[0, 2] * u[1, 2])


def single_local(z: np.ndarray) -> np.ndarray:
    """Kinetic local energy of ``exp(a z)`` for one rotor: ``B (2 a z - a^2 (1 - z^2))``."""
    return B * (2 * TRIAL_A * z - TRIAL_A**2 * (1 - z * z))


def reference(
    beta: float,
    n_slices: int,
    action: ActionBlock,
    *,
    b: float = B,
    coupling: float = COUPLING,
    field: float = FIELD,
    a: float = TRIAL_A,
) -> TransferMatrix:
    def single(z):
        return b * (2 * a * z - a * a * (1 - z * z))

    return TransferMatrix.rotor_pair_m0(
        B=b,
        potential=lambda z1, z2: coupling * z1 * z2 - field * (z1 + z2),
        log_psi=lambda z1, z2: a * (z1 + z2),
        local_energy=lambda z1, z2: (
            single(z1) + single(z2) + coupling * z1 * z2 - field * (z1 + z2)
        ),
        beta=beta,
        n_slices=n_slices,
        action=action,
    )


@cache
def reference_tm(beta: float, n_slices: int, name: str) -> TransferMatrix:
    action = EXTRAPOLATED if name == "extrapolated" else PRIMITIVE
    return reference(beta, n_slices, action)


@cache
def ground_energy() -> float:
    return float(coupled_rotors_m0_energies(B=B, alpha=COUPLING, field=FIELD, lmax=LMAX)[0])


@cache
def simulation(beta: float, n_slices: int, name: str) -> pigs.Simulation:
    s = np.zeros((2, 2, 3, 3))
    s[0, 1, 2, 2] = s[1, 0, 2, 2] = COUPLING
    system = pigs.System(2, rotation=pigs.LinearRotor(B=B))
    action = pigs.ExtrapolatedAction() if name == "extrapolated" else pigs.PrimitiveAction()
    return pigs.Simulation(
        system,
        pigs.CouplingTensor(s) + pigs.ExternalField(FIELD),
        pigs.FieldAlignedRotorTrial(TRIAL_A),
        pigs.TimeGrid(beta, n_slices),
        action=action if name == "primitive" else None,  # None: the default (extrapolated)
        observables=[pigs.MixedEnergy(), pigs.Polarization(), CenterZZ()],
        rng=SEED,
    )


@cache
def samples(beta: float, n_slices: int, name: str, n_blocks: int, sweeps: int):
    sim = simulation(beta, n_slices, name)
    # The tiny grids are not tuned: their rigid move accepts > 50% at any scale, which
    # the tuner reports as a warning, and the default scales are adequate there.
    if n_slices > 9:
        sim.equilibrate(N_TUNE, tune=True)
    sim.equilibrate(N_BURN)
    return collect(sim, n_blocks, sweeps)


def main_samples():
    return samples(BETA, N_SLICES, "extrapolated", N_BLOCKS, SWEEPS_PER_BLOCK)


def test_energy_components_match_transfer_matrix():
    """V_c, T and E_mix (x N) against the exact finite-tau transfer matrix, extrapolated
    action."""
    tm = reference_tm(BETA, N_SLICES, "extrapolated")
    data = main_samples()
    result = assert_mean_close(data["energy"] * 2, np.array(tm.energy()))
    print("main energy: SE", result.error, "z", result.z)
    # Discriminating: B or u off by 5% is inconsistent with the samples (|z| > 3.9; the
    # observed z on E_mix are about -13 and 40). Sensitivity to the action is below the
    # error (tau^2 error of the primitive action at tau = 1/8: z ~ 2.6, not asserted).
    for wrong in (dict(b=1.05 * B), dict(field=1.05 * FIELD)):
        other = np.array(reference(BETA, N_SLICES, EXTRAPOLATED, **wrong).energy())
        assert np.abs((result.mean - other) / result.error).max() > 3.9, wrong


def test_centre_orientation_matches_transfer_matrix():
    """<cos theta> = <(z1 + z2) / 2> and <z1 z2> at the centre slice against the transfer
    matrix."""
    tm = reference_tm(BETA, N_SLICES, "extrapolated")
    data = main_samples()
    observed = np.column_stack([data["polarization"][:, 2], data["z1z2"]])
    expected = [
        tm.expectation((tm.z1 + tm.z2) / 2, tm.center),
        tm.expectation(tm.z1 * tm.z2, tm.center),
    ]
    result = assert_mean_close(observed, expected)
    # Discriminating: <z1 z2> is the sensitive probe of the coupling (alpha off by 5%).
    other = reference(BETA, N_SLICES, EXTRAPOLATED, coupling=1.05 * COUPLING)
    z = (result.mean[1] - other.expectation(other.z1 * other.z2, other.center)) / result.error[1]
    print("alpha x 1.05: z(<z1 z2>) =", z, "SE", result.error)
    assert abs(z) > 3.9


def test_energy_in_the_large_beta_limit():
    """E_mix reaches the diagonalised E_0: the transfer matrix at (beta, M) is within 0.2
    of the statistical error of E_0 (so beta and tau errors are negligible), and the
    sampled E_mix is consistent with E_0."""
    data = main_samples()
    e_mix = data["energy"][:, 2] * 2
    exact = ground_energy()
    tm_error = reference_tm(BETA, N_SLICES, "extrapolated").energy()[2] - exact
    result = assert_mean_close(e_mix, exact)
    print("E0", exact, "SE", result.error, "tm - E0", tm_error, "z", result.z)
    assert abs(tm_error) < 0.2 * result.error


@pytest.mark.parametrize("name", list(SMALL_RUNS))
def test_smallest_grids_match_transfer_matrix(name):
    """The smallest valid M of each action (3 primitive, 9 extrapolated): all three energy
    components and the centre polarisation against the transfer matrix, exactly at that
    tau."""
    action, n_slices = SMALL_RUNS[name]
    tm = reference(SMALL_BETA, n_slices, action)
    data = samples(SMALL_BETA, n_slices, name, SMALL_BLOCKS, SMALL_SWEEPS)
    observed = np.column_stack([data["energy"] * 2, data["polarization"][:, 2]])
    expected = [*tm.energy(), tm.expectation((tm.z1 + tm.z2) / 2, tm.center)]
    result = assert_mean_close(observed, expected, alpha=DEFAULT_ALPHA / 2)
    print(name, "SE", result.error, "z", result.z)
