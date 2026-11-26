"""Contract checkers for user-supplied components. Run these once when you write a new
potential or trial wavefunction; the simulation itself does not re-check them. They work for
every kind of term (``@njit``, built-in, C++) because they call the same plugins the C++ engine
does."""

from __future__ import annotations

import importlib
import math
from collections.abc import Callable
from typing import Any

import numpy as np

from pigs._plugins import energy_plugin, trial_plugin
from pigs.boundary import OpenBoundary
from pigs.potentials.base import CustomPotential, Potential
from pigs.system import System
from pigs.trial.base import CustomTrial, TrialWavefunction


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
    sphere), through the energy plugins the engine uses:

    * ``slice_energy`` and the per-particle energies it writes must be finite;
    * each per-particle energy must equal ``particle_energy`` evaluated at the particle's
      current coordinates;
    * for a pairwise potential with ``N >= 2``, the pair contributions that
      ``particle_energy`` writes must be symmetric under ``i <-> j`` for random pairs.

    Only configurations are sampled, so a fault confined to a small region can be missed:
    raise ``n_trials`` for suspicious potentials. The message names the offending
    configuration and values.
    """
    potential.validate(system)
    n = system.n_particles
    plugins = energy_plugin(potential, _boundary_kernels(system), system.ndim)
    core = importlib.import_module("pigs._core")
    energy = core.Energy(plugins, "none", np.zeros(1), np.zeros((1, n)), np.zeros((0, 0, 0)))
    for trial in range(n_trials):
        x, u = _random_configuration(system, rng, length_scale)
        _check_energy(energy, system, x, u, rng, trial, potential.pairwise)


def _boundary_kernels(system: System) -> Any:
    boundary = system.translation.boundary if system.translation else OpenBoundary()
    return boundary.build_kernels(max(system.ndim, 1))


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


def _check_energy(
    energy: Any,
    system: System,
    x: np.ndarray,
    u: np.ndarray,
    rng: np.random.Generator,
    trial: int,
    pairwise: bool,
) -> None:
    n = system.n_particles
    species = system.species_array()
    e_out = np.zeros(n)
    v = energy.slice_energy(x, u, species, e_out)
    assert math.isfinite(v) and np.all(np.isfinite(e_out)), (
        f"the energy is not finite (a one_body or pair term gives nan or inf): "
        f"slice_energy = {v}, e_out = {e_out.tolist()}; {_describe(trial, x, u)}"
    )
    pairs = np.zeros((n, n))
    e_particle = [
        energy.particle_energy(x, u, p, x[p].copy(), u[p].copy(), species, pairs[p])
        for p in range(n)
    ]
    if pairwise:
        for _ in range(min(n * (n - 1) // 2, 10)):
            i, j = (int(k) for k in rng.choice(n, size=2, replace=False))
            assert math.isclose(pairs[i, j], pairs[j, i], rel_tol=1e-10, abs_tol=1e-12), (
                f"pair is not symmetric: pair(i, j) = {pairs[i, j]!r}, pair(j, i) = "
                f"{pairs[j, i]!r} for pair ({i}, {j}); {_describe(trial, x, u)}"
            )
    for p in range(n):
        assert math.isclose(e_out[p], e_particle[p], rel_tol=1e-10, abs_tol=1e-12), (
            f"slice_energy e_out[{p}] = {e_out[p]!r} but particle_energy = {e_particle[p]!r}; "
            f"{_describe(trial, x, u)}"
        )


def check_trial(
    trial: TrialWavefunction | CustomTrial,
    system: System,
    rng: np.random.Generator,
    *,
    n_trials: int = 100,
    length_scale: float = 1.0,
    h: float = 1e-4,
    rtol: float = 1e-4,
) -> None:
    """Raise ``AssertionError`` unless ``trial`` honours its contract on ``system``.

    First the arguments are checked (``ValueError``) and ``trial.validate(system)`` is
    called (its errors propagate). Then, on ``n_trials`` random configurations (as in
    :func:`check_potential`), in this order:

    1. ``kinetic_local`` must be finite.
    2. For ``N >= 2``, moving two particles one after the other must give the same total
       ``log_ratio`` in either order (``ln Psi`` is a function of the configuration; this
       fails for a pair term that is not symmetric under ``i <-> j``).
    3. ``log_ratio`` must vanish for a null move of a random particle and, for a random
       new position (wrapped into the box) and orientation, be finite and equal to minus
       the ``log_ratio`` of the reverse move.
    4. ``kinetic_local`` must agree with a finite-difference kinetic term built only from
       ``log_ratio``.

    The finite-difference term is ``K_fd = sum_i [-lam_i sum_a D(i, e_a) - B_i sum_k D(i, k)]``
    with ``D = (g+ + g-) / h^2 + ((g+ - g-) / (2 h))^2``, where ``g+-`` is ``log_ratio``
    for moving particle ``i`` by ``+-h``: summed over directions, the second and first
    differences of ``ln Psi`` give ``nabla^2 Psi / Psi = nabla^2 ln Psi + |grad ln Psi|^2``.
    Translation steps are
    ``x_i +- h e_a`` along each coordinate axis; rotor steps are along geodesics,
    ``u cos h +- e_k sin h`` with ``e_1, e_2`` an orthonormal basis of the tangent plane.
    The sum over the two tangent directions of the second difference along geodesics is
    the Laplace-Beltrami operator, and ``L^2 = -nabla_S^2``. Every position passed to
    ``log_ratio`` is wrapped into the box by the boundary, as in a simulation, and every
    orientation is a unit vector. Particles with ``lam_i = 0`` or ``B_i = 0`` contribute
    nothing for that degree of freedom, and absent degrees of freedom are skipped.

    The tolerance is ``|K - K_fd| <= rtol * max(|K|, |K_fd|, scale)`` with
    ``scale = sum_i (lam_i + B_i)``, a natural kinetic energy scale, so a term that is
    legitimately near zero is not compared in relative terms. The step ``h`` trades
    truncation error (``~h^2``) against rounding error (``~eps / h^2``); the defaults suit
    smooth trials of order-one length scale.

    Only sampled configurations are checked, so a fault confined to a small region can be
    missed: raise ``n_trials`` for suspicious trials. A kink or cusp in ``Psi`` puts a
    singular part in ``nabla^2 Psi`` that finite differences at generic points do not
    see, so it is invisible to this check.
    """
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}")
    for name, value in (("h", h), ("rtol", rtol), ("length_scale", length_scale)):
        if not value > 0:
            raise ValueError(f"{name} must be > 0, got {value}")
    trial.validate(system)
    boundary = system.translation.boundary if system.translation else OpenBoundary()
    core = importlib.import_module("pigs._core")
    engine_trial = core.Trial(trial_plugin(trial, _boundary_kernels(system), system.ndim))
    lam = system.lam_array()
    B = system.B_array()
    species = system.species_array()
    scale = float(np.sum(lam) + np.sum(B))

    def wrap(xp: np.ndarray) -> np.ndarray:
        return boundary.wrapped(xp) if system.ndim else xp

    def log_ratio(x: np.ndarray, u: np.ndarray, p: int, xp: np.ndarray, up: np.ndarray) -> float:
        return engine_trial.log_ratio(x, u, p, xp, up, species)

    for t in range(n_trials):
        x, u = _random_configuration(system, rng, length_scale)
        where = _describe(t, x, u)
        k = engine_trial.kinetic_local(x, u, lam, B, species)
        assert math.isfinite(k), f"kinetic_local is not finite: K = {k}; {where}"
        if system.n_particles >= 2:
            _check_order(system, log_ratio, wrap, x, u, rng, length_scale, where)
        _check_log_ratio(system, log_ratio, wrap, x, u, rng, length_scale, where)
        k_fd = _finite_difference_kinetic(system, log_ratio, wrap, x, u, lam, B, h)
        assert abs(k - k_fd) <= rtol * max(abs(k), abs(k_fd), scale), (
            f"kinetic_local disagrees with the finite-difference Laplacian: K = {k!r}, "
            f"K_fd = {k_fd!r} (h = {h}, rtol = {rtol}, scale = {scale}); {where}. If the "
            "trial has a pair term, check that it is symmetric under i <-> j and that its "
            "derivatives follow the dr = x_i - x_j convention"
        )


def _check_order(
    system: System,
    log_ratio: Callable[..., float],
    wrap: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    u: np.ndarray,
    rng: np.random.Generator,
    length_scale: float,
    where: str,
) -> None:
    i, j = (int(k) for k in rng.choice(system.n_particles, size=2, replace=False))
    x_new, u_new = _random_configuration(system, rng, length_scale)

    def moved(first: int, second: int) -> float:
        xs, us = x.copy(), u.copy()
        total = 0.0
        for p in (first, second):
            xp = wrap(x_new[p])
            total += log_ratio(xs, us, p, xp, u_new[p])
            xs[p], us[p] = xp, u_new[p]
        return total

    ij, ji = moved(i, j), moved(j, i)
    assert math.isclose(ij, ji, rel_tol=1e-9, abs_tol=1e-11), (
        f"log_ratio depends on the order of moves (the pair term is not symmetric?): moving "
        f"{i} then {j} gives {ij!r}, {j} then {i} gives {ji!r}; {where}"
    )


def _check_log_ratio(
    system: System,
    log_ratio: Callable[..., float],
    wrap: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    u: np.ndarray,
    rng: np.random.Generator,
    length_scale: float,
    where: str,
) -> None:
    p = int(rng.integers(system.n_particles))
    null = log_ratio(x, u, p, x[p].copy(), u[p].copy())
    assert abs(null) <= 1e-12, (
        f"log_ratio is {null!r}, not 0, for a null move of particle {p}; {where}"
    )
    x_new, u_new = _random_configuration(system, rng, length_scale)
    xp = wrap(x_new[p])
    up = u_new[p]
    forward = log_ratio(x, u, p, xp, up)
    x_moved, u_moved = x.copy(), u.copy()
    x_moved[p], u_moved[p] = xp, up
    backward = log_ratio(x_moved, u_moved, p, x[p].copy(), u[p].copy())
    assert math.isfinite(forward) and math.isfinite(backward), (
        f"log_ratio is not finite: old -> new = {forward}, new -> old = {backward} "
        f"for particle {p}; {where}"
    )
    assert math.isclose(forward, -backward, rel_tol=1e-10, abs_tol=1e-12), (
        f"log_ratio is not antisymmetric: old -> new = {forward!r}, new -> old = {backward!r} "
        f"for particle {p}; {where}"
    )


def _finite_difference_kinetic(
    system: System,
    log_ratio: Callable[..., float],
    wrap: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    u: np.ndarray,
    lam: np.ndarray,
    B: np.ndarray,
    h: float,
) -> float:
    def second_difference(
        i: int, xp_plus: np.ndarray, up_plus: np.ndarray, xp_minus: np.ndarray, up_minus: np.ndarray
    ) -> float:
        g_plus = log_ratio(x, u, i, xp_plus, up_plus)
        g_minus = log_ratio(x, u, i, xp_minus, up_minus)
        # nabla^2 Psi / Psi = nabla^2 F + |grad F|^2 from differences of F = ln Psi; their
        # error is O(h^2 F'''') + O(h^2 F' F'''), whereas differencing Psi itself adds
        # O(h^2 F'^4), which is large for steep Jastrow factors near contact
        return (g_plus + g_minus) / h**2 + ((g_plus - g_minus) / (2 * h)) ** 2

    total = 0.0
    for i in range(system.n_particles):
        if lam[i] != 0.0:
            for a in range(system.ndim):
                plus, minus = x[i].copy(), x[i].copy()
                plus[a] += h
                minus[a] -= h
                total -= lam[i] * second_difference(i, wrap(plus), u[i], wrap(minus), u[i])
        if B[i] != 0.0 and system.orientation_width:
            c, s = math.cos(h), math.sin(h)
            e1 = np.cross(u[i], np.eye(3)[np.argmin(np.abs(u[i]))])
            e1 /= np.linalg.norm(e1)
            for e in (e1, np.cross(u[i], e1)):  # any orthonormal frame of the tangent plane
                total -= B[i] * second_difference(i, x[i], c * u[i] + s * e, x[i], c * u[i] - s * e)
    return total
