"""Physics invariants and exact analytical limits through the public ``pigs`` API.

Checks fundamental symmetries (particle permutation, continuous SO(3) rotation, periodic
translation, imaginary-time reversal), the zero-variance exact-trial property, and the
classical B -> 0 Langevin limit of a rigid dipole in an external field.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from numba import njit
from scipy.spatial.transform import Rotation

import pigs
from helpers.stats import DEFAULT_ALPHA, assert_mean_close
from pigs.action.base import Action


def _random_unit(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    u = rng.standard_normal((*shape, 3))
    return u / np.linalg.norm(u, axis=-1, keepdims=True)


def _evaluate_simulation(
    system: pigs.System,
    potential: pigs.Potential,
    trial: pigs.TrialWavefunction,
    grid: pigs.TimeGrid,
    x: np.ndarray,
    u: np.ndarray,
    action: Action | None = None,
    observables: list[pigs.Observable] | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Initialise a Simulation at ``(x, u)`` without stepping and read ``v_slice`` and
    observables."""
    obs_list = list(observables) if observables is not None else [pigs.MixedEnergy()]
    sim = pigs.Simulation(
        system,
        potential,
        trial,
        grid,
        action=action,
        observables=obs_list,
        initial=(x, u),
        rng=1,
    )
    view = sim.path.view()
    results = {obs.name: np.asarray(obs.measure(view)) for obs in obs_list}
    return sim.path.v_slice.copy(), results


def test_particle_permutation_invariance():
    """Permuting identical particles leaves v_slice, MixedEnergy, and PairCorrelation unchanged."""
    rng = np.random.default_rng(101)
    n, m = 4, 9
    system = pigs.System(
        n,
        translation=pigs.Translation(3, 0.5),
        rotation=pigs.LinearRotor(1.2),
    )
    grid = pigs.TimeGrid(1.6, m)
    potential = pigs.HarmonicTrap(0.7) + pigs.DipoleDipole(2.5) + pigs.ExternalField(0.9)
    trial = pigs.GaussianTrial(0.4) * pigs.FieldAlignedRotorTrial(0.6)
    x = rng.normal(0.0, 1.5, size=(m, n, 3))
    u = _random_unit(rng, (m, n))

    v_ref, obs_ref = _evaluate_simulation(
        system,
        potential,
        trial,
        grid,
        x,
        u,
        observables=[pigs.MixedEnergy(), pigs.PairCorrelation(6.0, n_bins=12)],
    )
    perm = np.array([2, 0, 3, 1])
    v_perm, obs_perm = _evaluate_simulation(
        system,
        potential,
        trial,
        grid,
        x[:, perm],
        u[:, perm],
        observables=[pigs.MixedEnergy(), pigs.PairCorrelation(6.0, n_bins=12)],
    )
    np.testing.assert_allclose(v_perm, v_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(obs_perm["energy"], obs_ref["energy"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(obs_perm["g_r"], obs_ref["g_r"], rtol=1e-12, atol=1e-12)


def test_so3_rotation_invariance():
    """A global proper rotation of all positions and orientations leaves isotropic potentials,
    MixedEnergy, and PairCorrelation invariant."""
    rng = np.random.default_rng(202)
    n, m = 4, 9
    system = pigs.System(
        n,
        translation=pigs.Translation(3, 0.5),
        rotation=pigs.LinearRotor(1.0),
    )
    grid = pigs.TimeGrid(1.6, m)
    potential = pigs.HarmonicTrap(0.8) + pigs.DipoleDipole(3.0)
    trial = pigs.GaussianTrial(0.35)
    x = rng.normal(0.0, 1.5, size=(m, n, 3))
    u = _random_unit(rng, (m, n))

    v_ref, obs_ref = _evaluate_simulation(
        system,
        potential,
        trial,
        grid,
        x,
        u,
        observables=[pigs.MixedEnergy(), pigs.PairCorrelation(6.0, n_bins=12)],
    )
    rot = Rotation.random(random_state=rng).as_matrix()
    v_rot, obs_rot = _evaluate_simulation(
        system,
        potential,
        trial,
        grid,
        x @ rot.T,
        u @ rot.T,
        observables=[pigs.MixedEnergy(), pigs.PairCorrelation(6.0, n_bins=12)],
    )
    np.testing.assert_allclose(v_rot, v_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(obs_rot["energy"], obs_ref["energy"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(obs_rot["g_r"], obs_ref["g_r"], rtol=1e-12, atol=1e-12)


@njit(nogil=True)
def _soft_core_pair(dr, ui, uj, i, j, si, sj, params):
    r2 = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2]
    rc = params[1]
    if r2 >= rc * rc:
        return 0.0
    w = 1.0 - math.sqrt(r2) / rc
    return params[0] * w * w


def test_periodic_global_translation_invariance():
    """Shifting all positions by an arbitrary vector and wrapping leaves a translationally
    invariant periodic pair potential, MixedEnergy, and PairCorrelation unchanged."""
    rng = np.random.default_rng(303)
    n, m, box_l = 5, 5, 10.0
    box = pigs.PeriodicBox(box_l)
    system = pigs.System(n, translation=pigs.Translation(3, 0.5, boundary=box))
    grid = pigs.TimeGrid(0.8, m)
    potential = pigs.Potential(
        pair=_soft_core_pair, params=np.array([3.5, 4.5]), cutoff=4.5, name="soft_core"
    )
    x = rng.uniform(0.0, box_l, size=(m, n, 3))
    u = np.zeros((m, n, 0))

    v_ref, obs_ref = _evaluate_simulation(
        system,
        potential,
        pigs.TrialWavefunction(),
        grid,
        x,
        u,
        action=pigs.PrimitiveAction(),
        observables=[pigs.MixedEnergy(), pigs.PairCorrelation(5.0, n_bins=10)],
    )
    shift = np.array([1.73, -2.41, 5.19])
    x_shifted = box.wrapped(x + shift)
    v_sh, obs_sh = _evaluate_simulation(
        system,
        potential,
        pigs.TrialWavefunction(),
        grid,
        x_shifted,
        u,
        action=pigs.PrimitiveAction(),
        observables=[pigs.MixedEnergy(), pigs.PairCorrelation(5.0, n_bins=10)],
    )
    np.testing.assert_allclose(v_sh, v_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(obs_sh["energy"], obs_ref["energy"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(obs_sh["g_r"], obs_ref["g_r"], rtol=1e-12, atol=1e-12)


def test_imaginary_time_reversal_symmetry():
    """Reversing the slice index s <-> M - 1 - s reverses v_slice and leaves MixedEnergy
    (which symmetrises ends 0 and M - 1 and reads the centre slice) invariant."""
    rng = np.random.default_rng(404)
    n, m = 3, 9
    system = pigs.System(
        n,
        translation=pigs.Translation(3, 0.5),
        rotation=pigs.LinearRotor(1.0),
    )
    grid = pigs.TimeGrid(1.6, m)
    potential = pigs.HarmonicTrap(1.1) + pigs.ExternalField(0.8)
    trial = pigs.GaussianTrial(0.45) * pigs.FieldAlignedRotorTrial(0.5)
    x = rng.normal(0.0, 1.0, size=(m, n, 3))
    u = _random_unit(rng, (m, n))

    v_ref, obs_ref = _evaluate_simulation(system, potential, trial, grid, x, u)
    v_rev, obs_rev = _evaluate_simulation(
        system, potential, trial, grid, x[::-1].copy(), u[::-1].copy()
    )
    np.testing.assert_allclose(v_rev, v_ref[::-1], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(obs_rev["energy"], obs_ref["energy"], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("action", [pigs.PrimitiveAction(), pigs.ExtrapolatedAction()])
def test_exact_trial_gives_zero_variance_ground_state_energy(action: Action):
    """For the 3D harmonic oscillator (lam = 1/2, k = 1), GaussianTrial(alpha = 1/2) is the exact
    ground state (E_0 = 3/2), so the mixed estimator E_mix equals 3/2 on every configuration with
    zero variance, independent of tau, beta, and action order."""
    system = pigs.System(1, translation=pigs.Translation(3, 0.5))
    sim = pigs.Simulation(
        system,
        pigs.HarmonicTrap(1.0),
        pigs.GaussianTrial(0.5),
        pigs.TimeGrid(2.0, 9),
        action=action,
        observables=[pigs.MixedEnergy()],
        rng=505,
    )
    sim.equilibrate(50)
    e_mix = np.array([b.means["energy"][2] for b in sim.run(n_blocks=20, sweeps_per_block=5)])
    np.testing.assert_allclose(e_mix, 1.5, rtol=1e-13, atol=1e-13)


def test_classical_langevin_limit_frozen_rotor():
    """With B = 0 (an infinitely heavy classical dipole), a constant worldline in an external
    field -u_f cos(theta) has Boltzmann weight exp(beta u_f cos(theta)) on S^2. RigidMove alone
    must sample the exact classical Langevin polarization <u_z> = coth(beta u_f) - 1/(beta u_f)
    and <u_x> = <u_y> = 0."""
    beta, field = 1.5, 2.0
    x = beta * field
    langevin = 1.0 / math.tanh(x) - 1.0 / x

    system = pigs.System(1, rotation=pigs.LinearRotor(0.0))
    sim = pigs.Simulation(
        system,
        pigs.ExternalField(field),
        pigs.TrialWavefunction(),
        pigs.TimeGrid(beta, 5),
        action=pigs.PrimitiveAction(),
        moves=pigs.MoveSchedule([(pigs.RigidMove("rotation", scale=1.2), 1.0)], steps_per_sweep=1),
        observables=[pigs.Polarization()],
        rng=606,
    )
    sim.equilibrate(2_000)
    pol = np.array([b.means["polarization"] for b in sim.run(n_blocks=256, sweeps_per_block=80)])
    assert_mean_close(pol, np.array([0.0, 0.0, langevin]), DEFAULT_ALPHA, atol=0.0)
