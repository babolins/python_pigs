"""Per-call cost of DOF kernels inside a compiled loop, and the first-call compile time
of each DOF kernel bundle. Used to find (and then confirm the fix of) per-call scratch
allocations, and as the compile-time baseline for IMPLEMENTATION_PLAN step 6.4."""

import time

import numpy as np
from numba import njit

from pigs.boundary import OpenBoundary, PeriodicBox
from pigs.dof import LinearRotor, Translation
from pigs.path import TimeGrid
from pigs.system import System


def compile_times() -> None:
    def first_calls(k, width):
        rng = np.random.default_rng(0)
        a = np.ones(width) / np.sqrt(width)
        out, transform = np.empty(width), np.eye(3).ravel().copy()
        k.sample_near(a, 0.1, rng, out)
        k.log_near_density(a, a, 0.1)
        k.sample_bridge(a, a, 0.1, rng, out)
        k.log_bridge_density(a, a, a, 0.1)
        k.bridge_sigma(0, 0)
        k.link_sigma(0, 0)
        k.log_link(a, a, 0, 0)
        k.sample_rigid(0.1, rng, transform[: 9 if width == 3 else width])
        k.apply_rigid(transform, a, out)
        k.project(out)

    cases = [
        ("translation 3D periodic, M = 257", Translation(3, 0.5, PeriodicBox(5.0)), 257),
        ("rotor, one B, M = 257", LinearRotor(1.0), 257),
        ("rotor, four B, M = 1025", LinearRotor([1.0, 2.0, 3.0, 4.0] * 2), 1025),
    ]
    for label, dof, m in cases:
        system = System(8, **{"translation" if isinstance(dof, Translation) else "rotation": dof})
        t0 = time.perf_counter()
        kernels = dof.build_kernels(TimeGrid(4.0, m), system)
        t1 = time.perf_counter()
        first_calls(kernels, 3)
        print(f"{label:34s} build {t1 - t0:5.2f} s, compile {time.perf_counter() - t1:5.2f} s")


def per_call() -> None:
    grid = TimeGrid(4.0, 257)
    translation = Translation(3, 0.5, OpenBoundary())
    kt = translation.build_kernels(grid, System(4, translation=translation))
    rotor = LinearRotor(1.0)
    kr = rotor.build_kernels(grid, System(4, rotation=rotor))
    link_t, near_r, link_r = kt.log_link, kr.sample_near, kr.log_link

    @njit
    def translation_link(a, b, n):
        s = 0.0
        for _ in range(n):
            a[0] += 1e-9
            s += link_t(a, b, 1, 2)
        return s

    @njit
    def bare_arithmetic(a, b, n):  # the same work with no kernel call or scratch array
        s = 0.0
        for _ in range(n):
            a[0] += 1e-9
            d0, d1, d2 = a[0] - b[0], a[1] - b[1], a[2] - b[2]
            s += -(d0 * d0 + d1 * d1 + d2 * d2) * 0.5
        return s

    @njit
    def rotor_link(a, b, n):
        s = 0.0
        for _ in range(n):
            s += link_r(a, b, 0, 1)
        return s

    @njit
    def rotor_near(u, rng, n, out):
        for _ in range(n):
            near_r(u, 0.3, rng, out)
        return out[0]

    a, b, u, out = np.ones(3), np.zeros(3), np.array([0.0, 0.0, 1.0]), np.empty(3)
    rng, n = np.random.default_rng(0), 5_000_000
    runs = [
        ("translation log_link", lambda m: translation_link(a, b, m)),
        ("bare arithmetic", lambda m: bare_arithmetic(a, b, m)),
        ("rotor log_link", lambda m: rotor_link(u, u, m)),
        ("rotor sample_near", lambda m: rotor_near(u, rng, m, out)),
    ]
    for label, run in runs:
        run(10)  # compile
        t = time.perf_counter()
        run(n)
        print(f"{label:22s} {(time.perf_counter() - t) / n * 1e9:6.1f} ns/call")


if __name__ == "__main__":
    compile_times()
    per_call()
