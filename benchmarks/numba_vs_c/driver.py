"""Time the compiled pigs translation Bisection (L = 3) against bisect.c (see README.md).

uv run python benchmarks/numba_vs_c/driver.py [--moves 200000] [--reps 5] [--variants]
    [--pair {gauss,rational}] [--no-cutoff]

``--pair rational`` swaps the Gaussian for 5 / (1 + 2 r^2)^3 (a division, so it exercises the
error model); ``--no-cutoff`` drops the pair cutoff (open boundary only, every partner in
range). The C reference is Gaussian, so its column is printed for ``gauss`` only.
"""

# ruff: noqa: E402  # the --inline patch of numba.njit must run before pigs is imported

import argparse
import ctypes
import math
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numba
import numpy as np

njit: Any = numba.njit
if "--inline" in sys.argv:
    # Diagnostic: make every @njit created from here on (pigs's included) inline at Numba-IR
    # level into its callers, with no change to the library.
    _njit: Any = numba.njit

    def _inlining_njit(*args: Any, **kwargs: Any) -> Any:
        if args and callable(args[0]) and not kwargs:
            return _njit(inline="always")(args[0])
        kwargs.setdefault("inline", "always")
        return _njit(*args, **kwargs)

    numba.njit = njit = _inlining_njit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "tests"))

import pigs
from helpers.harness import move_setup  # pyright: ignore[reportMissingImports]  # tests/ is put on sys.path above
from pigs.moves.base import STAGES

LAM, BETA, M, LEVELS_USED = 0.5, 4.0, 33, 3
EPS, S2, CUTOFF, KTRAP = 20.0, 0.5, 1.5, 1.0
BOX = {8: 3.0, 64: 6.0}  # same number density 8/27 for both N


@njit(nogil=True)
def pair_gauss(dr, ui, uj, i, j, si, sj, params):
    r2 = 0.0
    for a in range(dr.shape[0]):
        r2 += dr[a] * dr[a]
    return params[0] * np.exp(-r2 * params[1])


@njit(nogil=True)
def pair_rational(dr, ui, uj, i, j, si, sj, params):
    r2 = 0.0
    for a in range(dr.shape[0]):
        r2 += dr[a] * dr[a]
    return params[0] / (1.0 + params[1] * r2) ** 3


PAIR_PARAMS = {"gauss": [EPS, 1.0 / S2], "rational": [5.0, 2.0]}
PAIRS = {"gauss": pair_gauss, "rational": pair_rational}
OPTIONS = {"pair": "gauss", "cutoff": CUTOFF}  # set from the command line in main()


def custom_potential(periodic: bool, box: float, unroll: bool) -> pigs.CustomPotential:
    """The same physics as the library Potential, written as the two CustomPotential kernels:
    no Potential composition, no displacement() call or scratch vector, no per-pair
    wrapper. ``unroll``: the dimension is the literal 3 instead of ``xp.shape[0]``."""
    rational = OPTIONS["pair"] == "rational"
    p0, p1 = PAIR_PARAMS[OPTIONS["pair"]]
    cutoff = OPTIONS["cutoff"]
    params = np.array([p0, p1, np.inf if cutoff is None else cutoff**2, box, KTRAP])

    @njit(nogil=True)
    def particle_energy(x_s, u_s, p, xp, up, species, params, pair_out):
        eps, inv, c2, length, k = params[0], params[1], params[2], params[3], params[4]
        dim = 3 if unroll else xp.shape[0]
        e = 0.0
        if not periodic:
            for a in range(dim):
                e += 0.5 * k * xp[a] * xp[a]
        for j in range(x_s.shape[0]):
            if j != p:
                r2 = 0.0
                for a in range(dim):
                    d = xp[a] - x_s[j, a]
                    if periodic:
                        d -= length * np.rint(d / length)
                    r2 += d * d
                if r2 > c2:
                    v = 0.0
                elif rational:
                    v = eps / (1.0 + inv * r2) ** 3
                else:
                    v = eps * np.exp(-r2 * inv)
                pair_out[j] = v
                e += v
        return e

    @njit(nogil=True)
    def slice_energy(x_s, u_s, species, params, e_out):
        n = x_s.shape[0]
        total = 0.0
        scratch = np.empty(n)
        for p in range(n):
            e_out[p] = 0.0
        for p in range(n):
            ep = particle_energy(x_s, u_s, p, x_s[p], u_s[p], species, params, scratch)
            one = ep - scratch[:p].sum() - scratch[p + 1 :].sum()
            e_out[p] += one
            total += one
            for j in range(p):
                e_out[p] += scratch[j]
                e_out[j] += scratch[j]
                total += scratch[j]
        return total

    return pigs.CustomPotential(particle_energy, slice_energy, params)


def build_c(periodic: bool, *flags: str) -> Any:
    """Compile bisect.c (-O3 -march=native) for one boundary; extra flags select variants:
    -DRUNTIME_D (dimension not a compile-time constant), -DSKIP_LOG1=1 (no log(1.0))."""
    tag = f"p{int(periodic)}" + "".join(f.replace("-D", "_").replace("=", "") for f in flags)
    out = HERE / "build" / f"bisect_{tag}.so"
    out.parent.mkdir(exist_ok=True)
    cmd = [
        "gcc",
        "-O3",
        "-march=native",
        "-shared",
        "-fPIC",
        f"-DPERIODIC={int(periodic)}",
        *flags,
        str(HERE / "bisect.c"),
        "-o",
        str(out),
        "-lm",
    ]
    subprocess.run(cmd, check=True)
    lib: Any = ctypes.CDLL(str(out))  # attributes are the C functions, typed below
    dp, lp = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_long)
    lib.run.argtypes = (
        [ctypes.c_int, ctypes.c_int]
        + [ctypes.c_double] * 7
        + [dp, dp, dp, ctypes.c_uint64, ctypes.c_long, lp, lp]
    )
    lib.drift.argtypes = [ctypes.c_int, ctypes.c_int] + [ctypes.c_double] * 5 + [dp, dp, dp]
    lib.drift.restype = ctypes.c_double
    lib.bench_normals.argtypes = lib.bench_uniforms.argtypes = [ctypes.c_long, ctypes.c_uint64]
    lib.bench_normals.restype = lib.bench_uniforms.restype = ctypes.c_double
    return lib


def dp(a: np.ndarray):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def build_pigs(n: int, periodic: bool, custom: str | None = None):
    """The pigs move; ``custom`` in (None, "runtime_d", "unrolled") picks the potential."""
    boundary = pigs.PeriodicBox([BOX[n]] * 3) if periodic else pigs.OpenBoundary()
    system = pigs.System(n, translation=pigs.Translation(3, LAM, boundary))
    pair = pigs.Potential(
        pair=PAIRS[OPTIONS["pair"]],
        params=np.array(PAIR_PARAMS[OPTIONS["pair"]]),
        cutoff=OPTIONS["cutoff"] or math.inf,
    )
    potential = pair if periodic else pigs.HarmonicTrap(KTRAP) + pair
    if custom:
        potential = custom_potential(periodic, BOX[n], custom == "unrolled")
    setup = move_setup(
        system,
        pigs.TimeGrid(BETA, M),
        potential,
        pigs.ConstantTrial(),
        pigs.PrimitiveAction(),
        pigs.Bisection("translation", levels=LEVELS_USED),
        seed=1,
    )
    kernel = setup.kernel

    @njit
    def loop(state, scratch, rng, counts, n_moves):
        for _ in range(n_moves):
            kernel(state, scratch, rng, 1.0, counts)

    return setup, loop


def best_time(f, reps: int) -> float:
    best = float("inf")
    for _ in range(reps):
        t = time.perf_counter()
        f()
        best = min(best, time.perf_counter() - t)
    return best


def stage_acc(att, acc):
    return [a / t if t else float("nan") for t, a in zip(att, acc, strict=True)]


class Runner:
    """One timed code path: ``run(moves)`` makes that many attempts; ``acceptance()`` is
    the per-stage acceptance over everything run since ``reset()``."""

    def __init__(self, name, run, reset, acceptance):
        self.name, self.run, self.reset, self.acceptance = name, run, reset, acceptance
        self.best = float("inf")
        self.drift: Callable[[], float] | None = None  # set for the C runners


def pigs_runner(name: str, n: int, periodic: bool, custom: str | None = None):
    setup, loop = build_pigs(n, periodic, custom)
    rng = np.random.Generator(np.random.PCG64DXSM(7))
    args = (setup.state, setup.scratch, rng, setup.counts)
    loop(*args, 1000)  # compile
    loop(*args, 400 * n * M)  # equilibrate: ~50 sweeps (a move updates 7 of the N*M beads)
    nl = LEVELS_USED + 1

    def acceptance():
        c = setup.counts
        return stage_acc(
            [c[STAGES + stage] for stage in range(nl)],
            [c[STAGES + nl + stage] for stage in range(nl)],
        )

    return Runner(
        name,
        lambda moves: loop(*args, moves),
        lambda: setup.counts.__setitem__(slice(None), 0),
        acceptance,
    ), setup


def c_runner(name: str, n: int, periodic: bool, setup, *flags: str):
    """bisect.c on a copy of ``setup``'s (equilibrated) path, with its own random stream."""
    lib = build_c(periodic, *flags)
    nl = LEVELS_USED + 1
    x = np.ascontiguousarray(setup.path.x.copy())
    e = np.ascontiguousarray(setup.path.e_particle.copy())
    v = np.ascontiguousarray(setup.path.v_slice.copy())
    att, acc = (ctypes.c_long * nl)(), (ctypes.c_long * nl)()
    box = BOX[n] if periodic else 1.0
    a = (n, M, LAM, BETA, box, EPS, S2, CUTOFF, KTRAP, dp(x), dp(e), dp(v))
    lib.run(*a, 1, 5000, att, acc)  # warm up

    def reset():
        for i in range(nl):
            att[i] = acc[i] = 0

    runner = Runner(
        name,
        lambda moves: lib.run(*a, 3, moves, att, acc),
        reset,
        lambda: stage_acc(list(att), list(acc)),
    )
    runner.drift = lambda: lib.drift(n, M, box, EPS, S2, CUTOFF, KTRAP, dp(x), dp(e), dp(v))
    return runner


def measure(runners: list[Runner], moves: int, reps: int) -> None:
    """Best-of-``reps`` ns per move, with the runners interleaved so that they all see the
    same machine state (the host is shared and its speed drifts by up to 2x)."""
    for r in runners:
        r.reset()
    for _ in range(reps):
        for r in runners:
            t = time.perf_counter()
            r.run(moves)
            r.best = min(r.best, (time.perf_counter() - t) / moves * 1e9)


def rng_costs(n: int = 10_000_000) -> None:
    @njit
    def normals(rng, k):
        s = 0.0
        for _ in range(k):
            s += rng.standard_normal()
        return s

    @njit
    def uniforms(rng, k):
        s = 0.0
        for _ in range(k):
            s += rng.random()
        return s

    rng = np.random.Generator(np.random.PCG64DXSM(1))
    normals(rng, 10)
    uniforms(rng, 10)
    lib = build_c(False)
    print("RNG cost, ns per draw (best of 5):")
    for name, f, g in [
        ("normal", lambda: normals(rng, n), lambda: lib.bench_normals(n, 1)),
        ("uniform", lambda: uniforms(rng, n), lambda: lib.bench_uniforms(n, 1)),
    ]:
        print(
            f"  {name:8s} numba/PCG64DXSM {best_time(f, 5) / n * 1e9:5.2f}   "
            f"C/xoshiro256** {best_time(g, 5) / n * 1e9:5.2f}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--moves", type=int, default=200_000, help="moves per timed repetition (N=8)")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--inline", action="store_true", help="diagnostic: inline every pigs @njit")
    ap.add_argument("--variants", action="store_true", help="also time the diagnostic variants")
    ap.add_argument("--pair", choices=sorted(PAIRS), default="gauss", help="pair term")
    ap.add_argument("--no-cutoff", action="store_true", help="no pair cutoff (open boundary only)")
    ap.add_argument("--sizes", type=int, nargs="*", default=[8, 64])
    o = ap.parse_args()
    OPTIONS["pair"] = o.pair
    OPTIONS["cutoff"] = None if o.no_cutoff else CUTOFF
    with_c = o.pair == "gauss"
    boundaries = (False,) if o.no_cutoff else (False, True)  # a periodic box needs a cutoff

    def fmt(xs):
        return "/".join(f"{x:.2f}" for x in xs)

    rng_costs()
    label = "pigs (all inline)" if "--inline" in sys.argv else "pigs"
    print(f"\n{'N':>3} {'bc':>4} {'variant':<28} {'ns/move':>8} {'vs C':>6}  acceptance/stage 0-3")
    for n in o.sizes:
        moves = o.moves if n == 8 else o.moves // 4
        for periodic in boundaries:
            bc = "per" if periodic else "open"
            lib_runner, setup = pigs_runner(f"{label}, library potential", n, periodic)
            runners = [lib_runner]
            if with_c:
                runners.append(c_runner("C", n, periodic, setup))
            if o.variants:
                for custom in ("runtime_d", "unrolled"):
                    runners.append(
                        pigs_runner(f"{label}, custom pot {custom}", n, periodic, custom)[0]
                    )
                if with_c:
                    for flags in (("-DRUNTIME_D",), ("-DSKIP_LOG1=1",) if periodic else ()):
                        runners.append(c_runner(f"C {' '.join(flags)}", n, periodic, setup, *flags))
            measure(runners, moves, o.reps)
            for r in runners:
                ratio = f"{r.best / runners[1].best:6.2f}" if with_c else f"{'-':>6}"
                print(f"{n:3d} {bc:>4} {r.name:<28} {r.best:8.0f} {ratio}  {fmt(r.acceptance())}")
            if with_c:
                drift = runners[1].drift
                assert drift is not None
                print(f"{'':9}(C cache drift after the run: {drift():.1e})")


if __name__ == "__main__":
    main()
