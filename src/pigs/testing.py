"""Contract checkers for user-supplied components. Run these once when you write a new
potential or trial wavefunction; the simulation itself does not re-check them."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from pigs._kernels.geometry import perpendicular_basis
from pigs.boundary import BoundaryKernels, OpenBoundary
from pigs.potentials.base import CustomPotential, Potential
from pigs.system import System
from pigs.trial.base import CustomTrial, TrialWavefunction
from pigs.trial.kernels import make_trial_kernels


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
    2. For a :class:`~pigs.trial.base.TrialWavefunction` with a pair term and ``N >= 2``,
       ``pair`` must be finite and symmetric under ``i <-> j`` for a random pair.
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
    boundary_kernels = boundary.build_kernels(max(system.ndim, 1))
    kernels = make_trial_kernels(trial, boundary_kernels)
    lam = system.lam_array()
    B = system.B_array()
    species = system.species_array()
    work = np.empty(system.ndim)
    scale = float(np.sum(lam) + np.sum(B))

    def wrap(xp: np.ndarray) -> np.ndarray:
        return boundary.wrapped(xp) if system.ndim else xp

    def log_ratio(x: np.ndarray, u: np.ndarray, p: int, xp: np.ndarray, up: np.ndarray) -> float:
        return kernels.log_ratio(x, u, p, xp, up, species, trial.params, work)

    for t in range(n_trials):
        x, u = _random_configuration(system, rng, length_scale)
        where = _describe(t, x, u)
        k = kernels.kinetic_local(x, u, lam, B, species, trial.params)
        assert math.isfinite(k), f"kinetic_local is not finite: K = {k}; {where}"
        if isinstance(trial, TrialWavefunction) and trial.has_pair and system.n_particles >= 2:
            _check_pair_symmetry(trial, system, boundary_kernels, x, u, species, rng, where)
        _check_log_ratio(system, log_ratio, wrap, x, u, rng, length_scale, where)
        k_fd = _finite_difference_kinetic(system, log_ratio, wrap, x, u, lam, B, h)
        assert abs(k - k_fd) <= rtol * max(abs(k), abs(k_fd), scale), (
            f"kinetic_local disagrees with the finite-difference Laplacian: K = {k!r}, "
            f"K_fd = {k_fd!r} (h = {h}, rtol = {rtol}, scale = {scale}); {where}"
        )


def _check_pair_symmetry(
    trial: TrialWavefunction,
    system: System,
    boundary_kernels: BoundaryKernels,
    x: np.ndarray,
    u: np.ndarray,
    species: np.ndarray,
    rng: np.random.Generator,
    where: str,
) -> None:
    i, j = (int(k) for k in rng.choice(system.n_particles, size=2, replace=False))
    dr_ij = np.zeros(system.ndim)
    dr_ji = np.zeros(system.ndim)
    boundary_kernels.displacement(x[i], x[j], dr_ij)
    boundary_kernels.displacement(x[j], x[i], dr_ji)
    w_ij = trial.pair(dr_ij, u[i], u[j], i, j, species[i], species[j], trial.params)
    w_ji = trial.pair(dr_ji, u[j], u[i], j, i, species[j], species[i], trial.params)
    assert (
        math.isfinite(w_ij)
        and math.isfinite(w_ji)
        and math.isclose(w_ij, w_ji, rel_tol=1e-10, abs_tol=1e-12)
    ), (
        f"pair is not finite and symmetric: pair(i, j) = {w_ij!r}, pair(j, i) = {w_ji!r} "
        f"for pair ({i}, {j}); {where}"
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
            for e in perpendicular_basis(u[i]):
                e = np.asarray(e)
                total -= B[i] * second_difference(i, x[i], c * u[i] + s * e, x[i], c * u[i] - s * e)
    return total
