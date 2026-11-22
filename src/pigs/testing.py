"""Contract checkers for user-supplied components. Run these once when you write a new
potential or trial wavefunction; the simulation itself does not re-check them."""

from __future__ import annotations

import math

import numpy as np

from pigs.potentials.base import CustomPotential, Potential
from pigs.system import System
from pigs.trial.base import TrialWavefunction


def check_potential(
    potential: Potential | CustomPotential,
    system: System,
    rng: np.random.Generator,
    *,
    n_trials: int = 100,
    length_scale: float = 1.0,
) -> None:
    """Raise ``AssertionError`` unless ``potential`` honours its contract on ``system``.

    First ``potential.validate(system)`` is called (its errors propagate). Then, on
    ``n_trials`` random configurations (positions uniform in periodic dimensions and
    ``length_scale`` times a standard normal in open ones; orientations uniform on the
    sphere), a :class:`~pigs.potentials.base.Potential` must have a finite one-body term
    for every particle and, for ``N >= 2``, a finite pair term that is symmetric under
    ``i <-> j`` for random pairs. A
    :class:`~pigs.potentials.base.CustomPotential` must have a finite ``slice_energy``
    whose per-particle energies equal ``particle_energy`` evaluated at the particle's
    current coordinates.

    Only configurations are sampled, so a fault confined to a small region can be missed:
    raise ``n_trials`` for suspicious potentials. The message names the offending
    configuration and values.
    """
    potential.validate(system)
    for trial in range(n_trials):
        x, u = _random_configuration(system, rng, length_scale)
        if isinstance(potential, CustomPotential):
            _check_custom(potential, system, x, u, trial)
        else:
            _check_terms(potential, system, x, u, rng, trial)


def _random_configuration(
    system: System, rng: np.random.Generator, length_scale: float
) -> tuple[np.ndarray, np.ndarray]:
    n = system.n_particles
    x = length_scale * rng.standard_normal((n, system.ndim))
    if system.translation is not None:
        lengths = system.translation.boundary.box_lengths(system.ndim)
        periodic = np.isfinite(lengths)
        x[:, periodic] = rng.uniform(0.0, 1.0, (n, int(periodic.sum()))) * lengths[periodic]
    u = rng.standard_normal((n, system.orientation_width))
    if system.orientation_width:
        u /= np.linalg.norm(u, axis=1, keepdims=True)
    return x, u


def _describe(trial: int, x: np.ndarray, u: np.ndarray) -> str:
    return f"trial {trial}, configuration x={x.tolist()}, u={u.tolist()}"


def _check_terms(
    potential: Potential,
    system: System,
    x: np.ndarray,
    u: np.ndarray,
    rng: np.random.Generator,
    trial: int,
) -> None:
    n = system.n_particles
    species = system.species_array()
    params = potential.params
    for p in range(n):
        v = potential.one_body(x[p], u[p], p, species[p], params)
        assert math.isfinite(v), f"one_body is {v} for particle {p}; {_describe(trial, x, u)}"
    if n < 2:
        return
    displacement = None
    if system.translation is not None:
        displacement = system.translation.boundary.build_kernels(system.ndim).displacement
    for _ in range(min(n * (n - 1) // 2, 10)):
        i, j = rng.choice(n, size=2, replace=False)
        dr_ij = np.zeros(system.ndim)
        dr_ji = np.zeros(system.ndim)
        if displacement is not None:
            displacement(x[i], x[j], dr_ij)
            displacement(x[j], x[i], dr_ji)
        v_ij = potential.pair(dr_ij, u[i], u[j], i, j, species[i], species[j], params)
        v_ji = potential.pair(dr_ji, u[j], u[i], j, i, species[j], species[i], params)
        where = f"pair ({i}, {j}); {_describe(trial, x, u)}"
        assert math.isfinite(v_ij) and math.isfinite(v_ji), (
            f"pair is not finite: pair(i, j) = {v_ij}, pair(j, i) = {v_ji} for {where}"
        )
        assert math.isclose(v_ij, v_ji, rel_tol=1e-10, abs_tol=1e-12), (
            f"pair is not symmetric: pair(i, j) = {v_ij!r}, pair(j, i) = {v_ji!r} for {where}"
        )


def _check_custom(
    potential: CustomPotential, system: System, x: np.ndarray, u: np.ndarray, trial: int
) -> None:
    n = system.n_particles
    species = system.species_array()
    e_out = np.zeros(n)
    v = potential.slice_energy(x, u, species, potential.params, e_out)
    assert math.isfinite(v) and np.all(np.isfinite(e_out)), (
        f"slice_energy is not finite: {v}, e_out={e_out.tolist()}; {_describe(trial, x, u)}"
    )
    pair_out = np.zeros(n)
    for p in range(n):
        e_p = potential.particle_energy(x, u, p, x[p], u[p], species, potential.params, pair_out)
        assert math.isclose(e_out[p], e_p, rel_tol=1e-10, abs_tol=1e-12), (
            f"slice_energy e_out[{p}] = {e_out[p]!r} but particle_energy = {e_p!r}; "
            f"{_describe(trial, x, u)}"
        )


def check_trial(
    trial: TrialWavefunction,
    system: System,
    rng: np.random.Generator,
    *,
    n_trials: int = 100,
    h: float = 1e-4,
    rtol: float = 1e-4,
) -> None:
    """Raise ``AssertionError`` unless ``kinetic_local`` agrees with a finite-difference
    Laplacian of ``ln Psi`` built from ``log_ratio``, on random configurations."""
    raise NotImplementedError
