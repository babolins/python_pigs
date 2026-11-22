"""Count heap allocations made per call by the hot DOF kernels.

Numba records allocation statistics only if ``NUMBA_NRT_STATS=1`` is set before it is
imported, so this runs as a separate process (see tests/unit/test_allocations.py):

    NUMBA_NRT_STATS=1 python -m helpers.allocations

It prints a JSON object ``{"<dof case>.<kernel>": allocations per call}``. Each kernel is
called in a compiled loop of two different lengths; the difference in allocation counts,
divided by the difference in length, cancels any one-off allocations in the loop itself.
"""

from __future__ import annotations

import json
import math

import numpy as np
from numba import njit
from numba.core.runtime.nrt import rtsys

from pigs.boundary import OpenBoundary, PeriodicBox
from pigs.dof import DOFKernels, LinearRotor, Translation
from pigs.path import TimeGrid
from pigs.system import System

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
    print(json.dumps(result))


if __name__ == "__main__":
    main()
