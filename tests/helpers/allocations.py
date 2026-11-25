"""Count heap allocations made per call by the hot DOF and energy kernels.

Numba records allocation statistics only if ``NUMBA_NRT_STATS=1`` is set before it is
imported, so this runs as a separate process (see tests/unit/test_allocations.py):

    NUMBA_NRT_STATS=1 python -m helpers.allocations

It prints a JSON object ``{"<case>.<kernel>": allocations per call}``, with the DOF cases
one energy case per cache strategy (``particle_energy``, ``delta``, ``commit``), and the
``log_ratio`` kernel of the built-in and a one- plus two-body trial, and the
``log_ratio_coarse``, ``log_ratio_full`` and ``coarse_dominated`` kernels of both actions,
and the move kernels (SingleBead, Bisection and RigidMove; see :func:`move_cases`). Each kernel is
called in a compiled loop of two different lengths; the difference in allocation counts,
divided by the difference in length, cancels any one-off allocations in the loop itself.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable

import numpy as np
from numba import njit
from numba.core.runtime.nrt import rtsys

from helpers.harness import EnergySetup, energy_setup, move_setup
from helpers.sphere import random_unit
from pigs.action import ExtrapolatedAction, PrimitiveAction
from pigs.boundary import OpenBoundary, PeriodicBox
from pigs.dof import DOFKernels, LinearRotor, Translation
from pigs.moves import Bisection, RigidMove, SingleBead
from pigs.path import TimeGrid
from pigs.potentials.base import Potential
from pigs.potentials.library import (
    CouplingTensor,
    DipoleDipole,
    ExternalField,
    HarmonicTrap,
    QuarticTrap,
)
from pigs.system import System
from pigs.trial import (
    ConstantTrial,
    ExponentialTrial,
    FieldAlignedRotorTrial,
    GaussianTrial,
    TrialWavefunction,
)
from pigs.trial.kernels import make_trial_kernels

SHORT, LONG = 10, 1010


def loops(k: DOFKernels) -> dict:
    """One compiled loop per kernel: ``loop(x, y, t, rng, n)``."""
    sample_near, sample_bridge, log_bridge_density = (
        k.sample_near,
        k.sample_bridge,
        k.log_bridge_density,
    )
    log_near_density, link_sigma = k.log_near_density, k.link_sigma
    log_link, bridge_sigma, sample_rigid = k.log_link, k.bridge_sigma, k.sample_rigid
    apply_rigid, project = k.apply_rigid, k.project

    @njit
    def near(x, y, t, rng, n):
        for _ in range(n):
            sample_near(x, 0.3, rng, y)

    @njit
    def near_density(x, y, t, rng, n):
        s = 0.0
        for _ in range(n):
            s += log_near_density(y, x, 0.3)
        return s

    @njit
    def lsigma(x, y, t, rng, n):
        s = 0.0
        for _ in range(n):
            s += link_sigma(0, 1)
        return s

    @njit
    def bridge(x, y, t, rng, n):
        for _ in range(n):
            sample_bridge(x, x, 0.3, rng, y)

    @njit
    def bridge_density(x, y, t, rng, n):
        s = 0.0
        for _ in range(n):
            s += log_bridge_density(y, x, x, 0.3)
        return s

    @njit
    def link(x, y, t, rng, n):
        s = 0.0
        for _ in range(n):
            s += log_link(x, y, 0, 1)
        return s

    @njit
    def sigma(x, y, t, rng, n):
        s = 0.0
        for _ in range(n):
            s += bridge_sigma(0, 1)
        return s

    @njit
    def rigid(x, y, t, rng, n):
        for _ in range(n):
            sample_rigid(0.3, rng, t)

    @njit
    def apply(x, y, t, rng, n):
        for _ in range(n):
            apply_rigid(t, x, y)

    @njit
    def proj(x, y, t, rng, n):
        for _ in range(n):
            project(y)

    return {
        "sample_near": near,
        "log_near_density": near_density,
        "link_sigma": lsigma,
        "sample_bridge": bridge,
        "log_bridge_density": bridge_density,
        "log_link": link,
        "bridge_sigma": sigma,
        "sample_rigid": rigid,
        "apply_rigid": apply,
        "project": proj,
    }


def cases():
    grid = TimeGrid(1.0, 9)
    wide_box = PeriodicBox([1.0, math.inf, 1.0])  # sigma = 0.3 needs periodic images
    for name, boundary in [("open", OpenBoundary()), ("periodic", wide_box)]:
        translation = Translation(3, 0.5, boundary)
        system = System(2, translation=translation)
        yield f"translation-{name}", translation.build_kernels(grid, system), 3
    rotation = LinearRotor([1.0, 2.0])
    yield "rotor", rotation.build_kernels(grid, System(2, rotation=rotation)), 9


@njit(nogil=True)
def _one_body(x, u, p, species_p, params):  # compiled kernel
    e = -params[1] * u[2]
    for a in range(x.shape[0]):
        e += 0.5 * params[0] * x[a] * x[a]
    return e


@njit(nogil=True)
def _pair(dr, ui, uj, i, j, species_i, species_j, params):  # compiled kernel
    r_sq = 0.0
    for a in range(dr.shape[0]):
        r_sq += dr[a] * dr[a]
    return params[2] * math.exp(-r_sq) + params[3] * (ui[0] * uj[0] + ui[1] * uj[1] + ui[2] * uj[2])


def energy_loops(st: EnergySetup) -> dict:
    """One compiled loop per energy kernel: ``loop(st arrays..., xp, up, n)``. ``commit``
    moves particle 0 of slice 1 to a new place every time, so the cache really changes."""
    particle_energy, delta, commit = st.kernels.particle_energy, st.kernels.delta, st.kernels.commit

    @njit(nogil=True)
    def energy(x, u, species, params, cache, pair_out, work, xp, up, count):
        total = 0.0
        for _ in range(count):
            total += particle_energy(x[1], u[1], 0, xp, up, species, params, pair_out, work)
        return total

    @njit(nogil=True)
    def dv(x, u, species, params, cache, pair_out, work, xp, up, count):
        total = 0.0
        for _ in range(count):
            total += delta(x[1], u[1], 1, 0, xp, up, species, params, cache, pair_out, work)
        return total

    @njit(nogil=True)
    def accept(x, u, species, params, cache, pair_out, work, xp, up, count):
        for _ in range(count):
            d = delta(x[1], u[1], 1, 0, xp, up, species, params, cache, pair_out, work)
            commit(x[1], u[1], 1, 0, xp, up, species, params, cache, d, pair_out, work)

    # ``accept`` includes its ``delta`` call, which ``dv`` covers on its own.
    return {"particle_energy": energy, "delta": dv, "commit": accept}


def count_per_call(loop: Callable, *args: object) -> float:
    """Allocations per iteration of ``loop(*args, count)``, from two loop lengths."""
    loop(*args, 1)  # compile
    counts = []
    for n in (SHORT, LONG):
        before = rtsys.get_allocation_stats().alloc
        loop(*args, n)
        counts.append(rtsys.get_allocation_stats().alloc - before)
    return (counts[1] - counts[0]) / (LONG - SHORT)


def energy_cases() -> dict:
    """Allocations per call of the energy kernels, for every cache strategy, on a
    translation + rotation system with a one-body and a pair term."""
    system = System(5, translation=Translation(3, 0.5, OpenBoundary()), rotation=LinearRotor(1.0))
    potential = Potential(_one_body, _pair, np.array([1.0, 0.5, 0.7, 0.3]))
    result = {}
    xp, up = np.array([0.1, 0.2, -0.3]), np.array([0.0, 0.6, 0.8])
    for strategy in ("none", "particle", "pair"):
        st = energy_setup(system, TimeGrid(1.0, 5), potential, strategy)
        args = (st.path.x, st.path.u, st.species, potential.params, st.cache)
        for name, loop in energy_loops(st).items():
            result[f"energy-{strategy}.{name}"] = count_per_call(
                loop, *args, st.pair_out, st.work, xp, up
            )
    # Every built-in formula, composed with ``+`` (so the sum kernels are covered too).
    rng = np.random.default_rng(1)
    tensor = rng.standard_normal((5, 5, 3, 3))
    builtins = {
        "free": HarmonicTrap(1.0, center=[0.1, 0.0, 0.0])
        + QuarticTrap(0.1)
        + ExternalField(1.0)
        + DipoleDipole(1.0)
        + CouplingTensor(tensor + tensor.transpose(1, 0, 3, 2)),
        "fixed": HarmonicTrap(1.0) + DipoleDipole(1.0, fixed_axis=[0.0, 0.0, 1.0]),
    }
    for label, pot in builtins.items():
        st = energy_setup(system, TimeGrid(1.0, 5), pot, "particle")
        args = (st.path.x, st.path.u, st.species, pot.params, st.cache)
        result[f"energy-builtins-{label}.delta"] = count_per_call(
            energy_loops(st)["delta"], *args, st.pair_out, st.work, xp, up
        )
    return result


@njit(nogil=True)
def _one_body_derivs(x, u, p, species_p, params, grad_x, grad_u):  # compiled kernel
    for a in range(x.shape[0]):
        grad_x[a] += params[0] * x[a]
    for a in range(u.shape[0]):
        grad_u[a] += -params[1] * ((1.0 if a == 2 else 0.0) - u[2] * u[a])
    return params[0] * x.shape[0], 2.0 * params[1] * u[2]


@njit(nogil=True)
def _pair_derivs(dr, ui, uj, i, j, species_i, species_j, params, grad_dr, grad_ui, grad_uj):
    r_sq = 0.0
    for a in range(dr.shape[0]):
        r_sq += dr[a] * dr[a]
    e = math.exp(-r_sq)
    dot = ui[0] * uj[0] + ui[1] * uj[1] + ui[2] * uj[2]
    for a in range(dr.shape[0]):
        grad_dr[a] += -2.0 * params[2] * e * dr[a]
    for a in range(3):
        grad_ui[a] += params[3] * (uj[a] - dot * ui[a])
        grad_uj[a] += params[3] * (ui[a] - dot * uj[a])
    lap_u = -2.0 * params[3] * dot
    return params[2] * e * (4.0 * r_sq - 2.0 * dr.shape[0]), lap_u, lap_u


def trial_loop(trial: TrialWavefunction) -> Callable:
    """Compiled loop over the ``log_ratio`` kernel of ``trial`` (open boundary, d = 3):
    ``loop(x, u, species, params, xp, up, work, n)``."""
    log_ratio = make_trial_kernels(trial, OpenBoundary().build_kernels(3)).log_ratio

    @njit(nogil=True)
    def ratio(x, u, species, params, xp, up, work, count):
        total = 0.0
        for _ in range(count):
            total += log_ratio(x, u, 1, xp, up, species, params, work)
        return total

    return ratio


def trial_cases() -> dict:
    """Allocations per call of the ``log_ratio`` kernels, on a 4-particle translation +
    rotation end slice (``kinetic_local`` runs once per measurement and may allocate)."""
    rng = np.random.default_rng(2)
    n = 4
    x, u = rng.standard_normal((n, 3)), random_unit(rng, n)
    species, work = np.zeros(n, dtype=np.int64), np.empty(3)
    xp, up = np.array([0.1, 0.2, -0.3]), np.array([0.0, 0.6, 0.8])
    trials = {
        "ConstantTrial": ConstantTrial(),
        "JastrowTrial": TrialWavefunction(
            _one_body, _one_body_derivs, _pair, _pair_derivs, np.array([1.0, 0.5, 0.7, 0.3])
        ),
        "GaussianTrial": GaussianTrial(0.3),
        "ExponentialTrial": ExponentialTrial(0.4),
        "FieldAlignedRotorTrial": FieldAlignedRotorTrial(0.7, axis=[1.0, 2.0, 2.0]),
    }
    return {
        f"trial.{label}.log_ratio": count_per_call(
            trial_loop(trial), x, u, species, trial.params, xp, up, work
        )
        for label, trial in trials.items()
    }


def action_cases() -> dict:
    """Allocations per call of ``log_ratio_coarse`` and ``log_ratio_full`` of both actions, on an
    action grid with M = 17 (valid for both)."""
    grid = TimeGrid(1.0, 17)
    rng = np.random.default_rng(3)
    v_old, v_new = rng.standard_normal(17), rng.standard_normal(17)
    result = {}
    for label, action in [("primitive", PrimitiveAction()), ("extrapolated", ExtrapolatedAction())]:
        kernels = action.build_kernels(grid)
        log_ratio_coarse, log_ratio_full = kernels.log_ratio_coarse, kernels.log_ratio_full
        coarse_dominated = kernels.coarse_dominated

        @njit(nogil=True)
        def coarse(v_old, v_new, count, log_ratio_coarse=log_ratio_coarse):
            total = 0.0
            for _ in range(count):
                total += log_ratio_coarse(v_old, v_new, 2, 10, 1)
            return total

        @njit(nogil=True)
        def full(v_old, v_new, count, log_ratio_full=log_ratio_full):
            total = 0.0
            for _ in range(count):
                ratio, ok = log_ratio_full(v_old, v_new, 3, 11)
                if ok:
                    total += ratio
            return total

        @njit(nogil=True)
        def dominated(v_old, v_new, count, coarse_dominated=coarse_dominated):
            total = 0
            for _ in range(count):
                if coarse_dominated(v_old, v_new, 3, 11):
                    total += 1
            return total

        result[f"action-{label}.coarse_dominated"] = count_per_call(dominated, v_old, v_new)
        result[f"action-{label}.log_ratio_coarse"] = count_per_call(coarse, v_old, v_new)
        result[f"action-{label}.log_ratio_full"] = count_per_call(full, v_old, v_new)
    return result


def move_cases() -> dict:
    """Allocations per call of the move kernels on 3 interacting particles with
    translation and rotation, M = 9: SingleBead, Bisection (levels 2) and RigidMove for 2 DOFs,
    all with the extrapolated action. The primitive action's kernels are measured in
    :func:`action_cases`; the move kernels do not depend on which action they call."""
    system = System(3, translation=Translation(3, 0.5), rotation=LinearRotor(1.0))
    potential = HarmonicTrap(1.0) + DipoleDipole(1.0)
    trial = GaussianTrial(0.3) * FieldAlignedRotorTrial(0.5)
    rng = np.random.Generator(np.random.PCG64DXSM(4))
    cases = []
    for dof in ("translation", "rotation"):
        cases.append((f"singlebead-{dof}-extrapolated", ExtrapolatedAction(), SingleBead(dof)))
        cases.append((f"bisection-{dof}-extrapolated", ExtrapolatedAction(), Bisection(dof, 2)))
        cases.append((f"rigid-{dof}-extrapolated", ExtrapolatedAction(), RigidMove(dof, 0.1)))
    result = {}
    for label, action, move in cases:
        st = move_setup(system, TimeGrid(1.0, 9), potential, trial, action, move)
        kernel = st.kernel

        @njit(nogil=True)
        def run(state, scratch, rng, scale, counts, count, kernel=kernel):
            for _ in range(count):
                kernel(state, scratch, rng, scale, counts)

        result[f"move-{label}.kernel"] = count_per_call(
            run, st.state, st.scratch, rng, move.scale, st.counts
        )
    return result


def main() -> None:
    rng = np.random.default_rng(0)
    result = {}
    for case, kernels, transform_size in cases():
        x = np.array([0.36, -0.48, 0.8])
        y = np.array([0.0, 0.6, 0.8])
        transform = np.eye(3).ravel()[:transform_size].copy()
        for name, loop in loops(kernels).items():
            loop(x, y, transform, rng, 1)  # compile
            counts = []
            for n in (SHORT, LONG):
                before = rtsys.get_allocation_stats().alloc
                loop(x, y, transform, rng, n)
                counts.append(rtsys.get_allocation_stats().alloc - before)
            result[f"{case}.{name}"] = (counts[1] - counts[0]) / (LONG - SHORT)
    result.update(energy_cases())
    result.update(trial_cases())
    result.update(action_cases())
    result.update(move_cases())
    print(json.dumps(result))


if __name__ == "__main__":
    main()
