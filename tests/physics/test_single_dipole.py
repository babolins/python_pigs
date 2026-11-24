"""Physics validation: one linear rotor in a field, ``H = B L^2 - u cos(theta)``, ``B = 1``.

Built as ``System(1, rotation=LinearRotor(B))`` with ``ExternalField(u)`` along z and a
``FieldAlignedRotorTrial(a)`` (or ``ConstantTrial``), several ``u / B`` (each its own build).

Reference: the potential and trial depend on the polar angle only and are axially
symmetric, so the sampled ``z = cos(theta)`` marginals follow from the ``m = 0`` sector.
``TransferMatrix.rotor_m0`` gives the exact finite-``tau`` marginals of the discrete path
density for either action (free link integrated over the relative azimuth, Gauss-Legendre
quadrature), so no ``tau`` error enters the comparisons of tests 1-3 and 5. Exact
diagonalisation (``rotor_m0_energies``, converged in ``lmax``) gives ``E_0``.

Systematic error of the ``beta`` limit (test 4): the transfer matrix at the same
``beta`` and ``M`` is the exact expectation of the sampled estimator, so the combined
``beta`` and ``tau`` error of ``E_mix`` is ``E_TM - E_0``; the test asserts that it is
below 0.2 of the statistical error (the rigorous ``beta`` part alone is bounded by
``exp(-beta Delta) (<H>_T - E_0) / |c_0|^2``, far smaller than that).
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
    TransferMatrix,
    legendre_table,
    rotor_m0_energies,
)
from helpers.stats import assert_mean_close
from pigs.moves.base import Move

pytestmark = [pytest.mark.slow, pytest.mark.filterwarnings("error")]

B = 1.0
LMAX = 60  # diagonalisation basis, converged
BETA = 5.0
N_SLICES = 41  # tau = 1/8
SEED = 20260210
N_TUNE = 400
N_BURN = 400
N_BLOCKS = 256
N_BINS = 20
MIN_BIN_PROB = 0.01  # merge histogram bins until each holds at least this probability
N_MOMENTS = 40  # Legendre moments of the centre-slice density used for the bin integrals

# name -> (u, trial parameter a (None: ConstantTrial), action, sweeps per block).
# ``a`` is near the variance minimum of E_L for each u (scanned).
CONFIGS = {
    "u0.5": (0.5, 0.25, "extrapolated", 1000),
    "u2": (2.0, 1.0, "extrapolated", 4000),
    "u8": (8.0, 2.0, "extrapolated", 1000),
    "u2-primitive": (2.0, 1.0, "primitive", 1000),
    "u0.5-constant": (0.5, None, "extrapolated", 1000),
}
# Explicit schedules ``(levels, with rigid move)`` for variety (2 levels) and where the
# default's rigid rotation accepts everything and the tuner warns (u = 0.5, Psi_T = 1).
# The others use ``moves=None``.
SCHEDULES = {"u8": (2, True), "u2-primitive": (2, True), "u0.5-constant": (3, False)}
MAIN = "u2"
FIELDS = ["u0.5", "u2", "u8"]

# Smallest valid grid of the extrapolated action (edge case).
SMALL_BETA = 1.0
SMALL_SLICES = 9
SMALL_BLOCKS = 256
SMALL_SWEEPS = 100


def reference(
    name: str,
    beta: float = BETA,
    n_slices: int = N_SLICES,
    *,
    b: float = B,
    action: str | None = None,
) -> TransferMatrix:
    u, a, own_action, _ = CONFIGS[name]
    block = EXTRAPOLATED if (action or own_action) == "extrapolated" else PRIMITIVE
    trial = 0.0 if a is None else a
    return TransferMatrix.rotor_m0(
        B=b,
        potential=lambda z: -u * z,
        log_psi=lambda z: trial * z,
        local_energy=lambda z: b * (2 * trial * z - trial**2 * (1 - z**2)) - u * z,
        beta=beta,
        n_slices=n_slices,
        action=block,
    )


def schedule(name: str) -> pigs.MoveSchedule | None:
    if name not in SCHEDULES:
        return None
    levels, rigid = SCHEDULES[name]
    moves: list[tuple[Move, float]] = [(pigs.Bisection("rotation", levels=levels), 1.0)]
    if rigid:
        moves.append((pigs.RigidMove("rotation"), (2**levels - 1) / (9 * N_SLICES)))
    return pigs.MoveSchedule(moves)


@cache
def simulation(name: str, beta: float, n_slices: int) -> pigs.Simulation:
    u, a, action, _ = CONFIGS[name]
    return pigs.Simulation(
        pigs.System(1, rotation=pigs.LinearRotor(B=B)),
        pigs.ExternalField(u),
        pigs.ConstantTrial() if a is None else pigs.FieldAlignedRotorTrial(a),
        pigs.TimeGrid(beta, n_slices),
        action=pigs.PrimitiveAction() if action == "primitive" else None,  # None: default
        moves=schedule(name),
        observables=[pigs.MixedEnergy(), pigs.Polarization(), pigs.OrientationHistogram(N_BINS)],
        rng=SEED,
    )


@cache
def samples(name: str):
    sim = simulation(name, BETA, N_SLICES)
    sim.equilibrate(N_TUNE, tune=True)
    sim.equilibrate(N_BURN)
    return collect(sim, N_BLOCKS, CONFIGS[name][3])


def merge_rare_bins(prob: np.ndarray) -> list[slice]:
    """Runs of adjacent bins, each with expected probability >= ``MIN_BIN_PROB`` (a bin that
    is almost never visited has no usable error estimate), grown from the left; a short
    remainder joins the last run."""
    runs: list[slice] = []
    start = 0
    for i in range(prob.size):
        if prob[start : i + 1].sum() >= MIN_BIN_PROB:
            runs.append(slice(start, i + 1))
            start = i + 1
    if start < prob.size:
        last = runs.pop()
        runs.append(slice(last.start, prob.size))
    return runs


@cache
def small_samples():
    sim = simulation(MAIN, SMALL_BETA, SMALL_SLICES)
    # Not tuned: at M = 9 the moves accept almost everything at any scale.
    sim.equilibrate(N_BURN)
    return collect(sim, SMALL_BLOCKS, SMALL_SWEEPS)


def bin_densities(tm: TransferMatrix) -> np.ndarray:
    """Exact centre-slice histogram values (density on [-1, 1]) for ``N_BINS`` equal bins.

    ``P_l`` is a polynomial, so its moments ``m_l = <P_l(z)>`` are exact quadratures and
    ``p(z) = sum_l (2l + 1)/2 m_l P_l(z)``; ``int_a^b P_l = [P_{l+1} - P_{l-1}]_a^b / (2l + 1)``
    for ``l >= 1``. The sum is truncated at ``N_MOMENTS``, where the moments are
    negligible (asserted).
    """
    z = tm.nodes
    moments = legendre_table(z, N_MOMENTS) @ tm.marginal(tm.center)
    assert np.abs(moments[-10:]).max() < 1e-12, "truncation too short"
    edges = np.linspace(-1.0, 1.0, N_BINS + 1)
    p = legendre_table(edges, N_MOMENTS + 1)
    integrals = np.empty((N_MOMENTS + 1, N_BINS))
    integrals[0] = np.diff(edges)
    for l in range(1, N_MOMENTS + 1):
        integrals[l] = np.diff(p[l + 1] - p[l - 1]) / (2 * l + 1)
    weights = (2 * np.arange(N_MOMENTS + 1) + 1) / 2 * moments
    prob = weights @ integrals
    assert prob.sum() == pytest.approx(1.0, abs=1e-12)
    return prob * N_BINS / 2


@pytest.mark.parametrize("name", list(CONFIGS))
def test_energy_components_match_transfer_matrix(name):
    """V_c, T and E_mix against the exact finite-tau transfer matrix (both actions, the
    field-aligned trial and Psi_T = 1)."""
    data = samples(name)
    result = assert_mean_close(data["energy"], np.array(reference(name).energy()))
    print(name, "SE", result.error, "z", result.z)
    # Sensitivity: B off by 5% is visible (reported for every configuration, asserted
    # for the main one).
    wrong = np.array(reference(name, b=1.05 * B).energy())
    z_wrong = (result.mean - wrong) / result.error
    print(name, "sensitivity B x 1.05: z", z_wrong)
    other = "primitive" if CONFIGS[name][2] == "extrapolated" else "extrapolated"
    z_other = (result.mean - np.array(reference(name, action=other).energy())) / result.error
    print(name, "sensitivity", other, "action: z", z_other)
    if name == MAIN:
        assert np.abs(z_wrong).max() > 3.9


@pytest.mark.parametrize("name", list(CONFIGS))
def test_center_polarization_matches_transfer_matrix(name):
    """Centre-slice <cos theta> = Polarization()[2] against the transfer matrix."""
    tm = reference(name)
    result = assert_mean_close(
        samples(name)["polarization"][:, 2], tm.expectation(tm.nodes, tm.center)
    )
    print(name, "SE", result.error, "z", result.z)


@pytest.mark.parametrize("name", FIELDS)
def test_orientation_histogram_matches_transfer_matrix(name):
    """Each bin of the centre-slice cos(theta) histogram (20 bins) against the exact bin
    probability from the Legendre moments of the transfer matrix (Holm over the bins; bins
    with too little probability to have an error estimate are merged with their neighbours)."""
    density = bin_densities(reference(name))
    scale = 2 / N_BINS  # density -> bin probability
    runs = merge_rare_bins(density * scale)
    observed = np.column_stack([samples(name)["cos_theta"][:, r].sum(axis=1) * scale for r in runs])
    expected = [density[r].sum() * scale for r in runs]
    result = assert_mean_close(observed, expected)
    print(name, len(runs), "merged bins, max |z|", np.abs(result.z).max())


def test_energy_in_the_large_beta_limit():
    """E_mix reaches the diagonalised E_0: the transfer matrix at (beta, M) is within 0.2
    of the statistical error of E_0 (so beta and tau errors are negligible), and the
    sampled E_mix is consistent with E_0."""
    u = CONFIGS[MAIN][0]
    exact = float(rotor_m0_energies(B=B, field=u, lmax=LMAX)[0])
    e_mix = samples(MAIN)["energy"][:, 2]
    result = assert_mean_close(e_mix, exact)
    tm_error = reference(MAIN).energy()[2] - exact
    print("E0", exact, "SE", result.error, "SE/|E0|", result.error / abs(exact), "z", result.z)
    print("tm - E0", tm_error)
    assert abs(tm_error) < 0.2 * result.error


def test_smallest_valid_grid():
    """M = 9, the smallest grid of the extrapolated action: energy components and the
    centre <cos theta> against the transfer matrix, exactly at that tau."""
    tm = reference(MAIN, SMALL_BETA, SMALL_SLICES)
    data = small_samples()
    observed = np.column_stack([data["energy"], data["polarization"][:, 2]])
    expected = [*tm.energy(), tm.expectation(tm.nodes, tm.center)]
    result = assert_mean_close(observed, expected)
    print("M = 9: SE", result.error, "z", result.z)
