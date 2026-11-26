"""Time the C++ engine's translation Bisection (L = 3) against bisect.c (see README.md).

uv run python benchmarks/engine_vs_c/driver.py [--quick] [--variants abcd] [--no-c] [--no-lj]

Each pigs variant is one ``pigs.Simulation`` with a one-move schedule, timed with the engine's
``attempt`` (a C++ loop, no Python per attempt), interleaved with the hand-written C move, best
of 7. Variants of the pair potential (``2 exp(-r^2/0.5)``, cutoff 1.5; plus a trap when open):

  a  @njit pair (+ built-in HarmonicTrap when open)   (the prototyping path)
  b  user C++ pair, batched form (+ built-in trap)
  c  user C++ pair, scalar form (+ built-in trap)
  d  user C++ pair + user C++ trap, one fused module (open boundary only)

Then Lennard-Jones (fcc, periodic, cutoff 2.5, density 0.8): batched, scalar and @njit, and the
energy plugin call alone (``particle_energy``) of every variant.
"""

import argparse
import ctypes
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from numba import njit

import pigs
from pigs._cxx import INCLUDE_DIR
from pigs._plugins import energy_plugin
from pigs.moves.base import STAGES

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
LAM, BETA, M, LEVELS = 0.5, 4.0, 33, 3
EPS, S2, CUTOFF, KTRAP = 20.0, 0.5, 1.5, 1.0
BOXES = {(8, True): 3.0, (64, True): 6.0, (256, True): 9.5}  # (N, periodic) -> box length
CASES = [(8, False), (8, True), (64, False), (64, True), (256, True)]
MOVES = {8: 1_000_000, 64: 250_000, 256: 75_000}  # attempts per timed repetition
LJ_LAM, LJ_CUTOFF, LJ_DENSITY = 0.05, 2.5, 0.8
LJ_SIZES = (108, 256)  # fcc counts; a box of at least 2 x cutoff needs more than 64 at 0.8

warnings.simplefilter("ignore", UserWarning)  # bridge-width warning of the small periodic boxes

# ----------------------------------------------------------------------------- potentials

GAUSS_PAIR = """
struct GaussPair {
    double eps, inv;
    template <class V>
    V pair(const pigs::Pair<V>& q) const { return eps * pigs::exp(-q.r2 * inv); }
};
PIGS_POTENTIAL(GaussPair, eps, inv)
"""
GAUSS_SCALAR = """
struct GaussScalar {
    double eps, inv;
    double pair(const pigs::Pair<double>& q) const { return eps * std::exp(-q.r2 * inv); }
};
PIGS_POTENTIAL(GaussScalar, eps, inv)
"""
TRAP = """
struct Trap {
    double k;
    double one_body(const pigs::Bead& b) const {
        double s = 0.0;
        for (int a = 0; a < 3; ++a) s += b.x[a] * b.x[a];
        return 0.5 * k * s;
    }
};
PIGS_POTENTIAL(Trap, k)
"""
LJ_BATCHED = """
struct LJBatched {
    double eps, sigma;
    template <class V>
    V pair(const pigs::Pair<V>& q) const {
        const V s2 = sigma * sigma / q.r2, s6 = s2 * s2 * s2;
        return 4.0 * eps * (s6 * s6 - s6);
    }
};
PIGS_POTENTIAL(LJBatched, eps, sigma)
"""
LJ_SCALAR = """
struct LJScalar {
    double eps, sigma;
    double pair(const pigs::Pair<double>& q) const {
        const double s2 = sigma * sigma / q.r2, s6 = s2 * s2 * s2;
        return 4.0 * eps * (s6 * s6 - s6);
    }
};
PIGS_POTENTIAL(LJScalar, eps, sigma)
"""


@njit(nogil=True)
def gauss_njit(dr, ui, uj, i, j, si, sj, params):
    r2 = 0.0
    for a in range(dr.shape[0]):
        r2 += dr[a] * dr[a]
    return params[0] * np.exp(-r2 * params[1])


@njit(nogil=True)
def lj_njit(dr, ui, uj, i, j, si, sj, params):
    r2 = 0.0
    for a in range(dr.shape[0]):
        r2 += dr[a] * dr[a]
    s2 = params[1] * params[1] / r2
    s6 = s2 * s2 * s2
    return 4.0 * params[0] * (s6 * s6 - s6)


def gauss_potential(variant: str, periodic: bool) -> pigs.Potential:
    inv = 1.0 / S2
    if variant == "a":
        pair = pigs.Potential(pair=gauss_njit, params=np.array([EPS, inv]), cutoff=CUTOFF)
    else:
        source = GAUSS_SCALAR if variant == "c" else GAUSS_PAIR
        pair = pigs.Potential.from_cpp(source, {"eps": EPS, "inv": inv}, cutoff=CUTOFF)
    if periodic:
        return pair
    if variant == "d":
        return pair + pigs.Potential.from_cpp(TRAP, {"k": KTRAP})
    return pair + pigs.HarmonicTrap(KTRAP)


def lj_potential(variant: str) -> pigs.Potential:
    if variant == "a":
        return pigs.Potential(pair=lj_njit, params=np.array([1.0, 1.0]), cutoff=LJ_CUTOFF)
    source = LJ_SCALAR if variant == "c" else LJ_BATCHED
    return pigs.Potential.from_cpp(source, {"eps": 1.0, "sigma": 1.0}, cutoff=LJ_CUTOFF)


# ----------------------------------------------------------------------------- the pigs side


def make_sim(
    x0: np.ndarray, box: float | None, lam: float, potential: pigs.Potential
) -> pigs.Simulation:
    boundary = pigs.PeriodicBox([box] * 3) if box else pigs.OpenBoundary()
    system = pigs.System(len(x0), translation=pigs.Translation(3, lam, boundary))
    move = pigs.Bisection("translation", levels=LEVELS)
    return pigs.Simulation(
        system,
        potential,
        pigs.ConstantTrial(),
        pigs.TimeGrid(BETA, M),
        action=pigs.PrimitiveAction(),
        moves=pigs.MoveSchedule([(move, 1.0)]),
        rng=1,
        initial=(x0, np.zeros((len(x0), 0))),
    )


def copy_path(sim: pigs.Simulation, x: np.ndarray) -> None:
    """Start ``sim`` from the path ``x``, with the energy cache recomputed."""
    sim.path.x[...] = x
    sim._engine.recompute()


def stage_acc(att, acc) -> list[float]:
    return [a / t if t else float("nan") for t, a in zip(att, acc, strict=True)]


class Runner:
    """One timed code path: ``run(moves)`` makes that many attempts; ``acceptance()`` is the
    per-stage acceptance since ``reset()``; ``drift()`` the cache drift (after a recompute)."""

    def __init__(self, name, run, reset, acceptance, drift):
        self.name, self.run, self.reset, self.acceptance, self.drift = (
            name,
            run,
            reset,
            acceptance,
            drift,
        )
        self.best = float("inf")


def pigs_runner(name: str, sim: pigs.Simulation) -> Runner:
    engine, rng, counts = sim._engine, sim.rng, sim._counts
    nl = LEVELS + 1

    def acceptance() -> list[float]:
        row = counts[0]
        return stage_acc(row[STAGES : STAGES + nl], row[STAGES + nl : STAGES + 2 * nl])

    return Runner(
        name,
        lambda moves: engine.attempt(rng, 0, moves),
        lambda: counts.__setitem__(slice(None), 0),
        acceptance,
        lambda: engine.recompute(),
    )


# ----------------------------------------------------------------------------- the C side


def build_c(periodic: bool) -> Any:
    """Compile bisect.c (-O3 -march=native) for one boundary."""
    BUILD.mkdir(exist_ok=True)
    out = BUILD / f"bisect_p{int(periodic)}.so"
    cmd = ["gcc", "-O3", "-march=native", "-shared", "-fPIC", f"-DPERIODIC={int(periodic)}"]
    subprocess.run([*cmd, str(HERE / "bisect.c"), "-o", str(out), "-lm"], check=True)
    lib: Any = ctypes.CDLL(str(out))  # attributes are the C functions, typed below
    dp, lp = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_long)
    lib.run.argtypes = (
        [ctypes.c_int, ctypes.c_int]
        + [ctypes.c_double] * 7
        + [dp, dp, dp, ctypes.c_uint64, ctypes.c_long, lp, lp]
    )
    lib.drift.argtypes = [ctypes.c_int, ctypes.c_int] + [ctypes.c_double] * 5 + [dp, dp, dp]
    lib.drift.restype = ctypes.c_double
    return lib


def dp(a: np.ndarray):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def c_runner(n: int, box: float | None, sim: pigs.Simulation) -> Runner:
    """bisect.c on a copy of ``sim``'s path and cache, with its own random stream."""
    lib = build_c(box is not None)
    nl = LEVELS + 1
    x = np.ascontiguousarray(sim.path.x.copy())
    e = np.ascontiguousarray(sim.path.e_particle.copy())
    v = np.ascontiguousarray(sim.path.v_slice.copy())
    att, acc = (ctypes.c_long * nl)(), (ctypes.c_long * nl)()
    b = box or 1.0
    a = (n, M, LAM, BETA, b, EPS, S2, CUTOFF, KTRAP, dp(x), dp(e), dp(v))
    lib.run(*a, 1, 5000, att, acc)  # warm up
    seed = [2]

    def run(moves: int) -> None:
        seed[0] += 1
        lib.run(*a, seed[0], moves, att, acc)

    def reset() -> None:
        for i in range(nl):
            att[i] = acc[i] = 0

    return Runner(
        "C",
        run,
        reset,
        lambda: stage_acc(list(att), list(acc)),
        lambda: lib.drift(n, M, b, EPS, S2, CUTOFF, KTRAP, dp(x), dp(e), dp(v)),
    )


def measure(runners: list[Runner], moves: int, reps: int) -> None:
    """Best-of-``reps`` ns per attempt, the runners interleaved so that they all see the same
    machine state (the host is shared and its speed drifts)."""
    for r in runners:
        r.reset()
    for _ in range(reps):
        for r in runners:
            t = time.perf_counter()
            r.run(moves)
            r.best = min(r.best, (time.perf_counter() - t) / moves * 1e9)


def fmt(xs) -> str:
    return "/".join(f"{x:.2f}" for x in xs)


# ----------------------------------------------------------------------------- the cases

NAMES = {
    "a": "pigs @njit pair",
    "b": "pigs C++ pair, batched",
    "c": "pigs C++ pair, scalar",
    "d": "pigs C++ pair+trap fused",
}


def gauss_case(n: int, periodic: bool, o: argparse.Namespace) -> None:
    box = BOXES[(n, True)] if periodic else None
    bc = "periodic" if periodic else "open"
    variants = [v for v in o.variants if not (v == "d" and periodic)]
    rng = np.random.default_rng(5)
    x0 = rng.uniform(0, box, (n, 3)) if box else rng.normal(size=(n, 3))
    sims = {v: make_sim(x0, box, LAM, gauss_potential(v, periodic)) for v in variants}
    first = sims[variants[0]]
    first.step(o.equil * n * M)  # equilibrate: a move updates 7 of the N M beads
    for v in variants[1:]:
        copy_path(sims[v], first.path.x)
    runners = [pigs_runner(NAMES[v], sims[v]) for v in variants]
    if not o.no_c:
        runners.append(c_runner(n, box, first))
    for v in variants:  # warm up (first call of each plugin, caches)
        sims[v].step(2000)
    measure(runners, MOVES[n] // o.shrink, o.reps)
    c_best = runners[-1].best if not o.no_c else None
    for r in runners:
        ratio = f"{r.best / c_best:6.2f}" if c_best else f"{'-':>6}"
        print(f"{n:4d} {bc:8s} {r.name:28s} {r.best:8.0f} {ratio}  {fmt(r.acceptance())}")
    if not o.no_c:
        drifts = ", ".join(
            f"{t} {r.drift():.0e}" for t, r in zip([*variants, "C"], runners, strict=True)
        )
        print(f"{'':14}cache drift after the run: {drifts}")
    sys.stdout.flush()


def fcc(count: int, box: float) -> np.ndarray:
    k = round((count / 4) ** (1 / 3))
    assert 4 * k**3 == count
    base = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    cells = np.array([[i, j, l] for i in range(k) for j in range(k) for l in range(k)])
    pos = (cells[:, None, :] + base[None]).reshape(-1, 3) * (box / k)
    return pos + 0.02 * np.random.default_rng(3).normal(size=pos.shape)


def plugin_time(sim: pigs.Simulation, n_calls: int, reps: int) -> float:
    """ns per ``particle_energy`` call of all the energy plugins of ``sim.potential``."""
    BUILD.mkdir(exist_ok=True)
    lib_path = BUILD / "pe_bench.so"
    subprocess.run(
        ["gcc", "-O2", "-march=native", "-shared", "-fPIC", f"-I{INCLUDE_DIR}",
         str(HERE / "pe_bench.c"), "-o", str(lib_path)],
        check=True,
    )  # fmt: skip
    lib: Any = ctypes.CDLL(str(lib_path))
    lib.bench_pe.restype = ctypes.c_double
    lib.bench_pe.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p] + [
        ctypes.c_int64
    ] * 4
    system = sim.system
    from pigs._assembly import boundary_of

    boundary = boundary_of(system).build_kernels(3)
    plugins = energy_plugin(sim.potential, boundary, 3)
    addresses = np.array([p.address for p in plugins], dtype=np.uint64)
    x = np.ascontiguousarray(sim.path.x)
    species = np.ascontiguousarray(system.species_array())
    args = (len(plugins), addresses.ctypes.data, x.ctypes.data, species.ctypes.data,
            M, system.n_particles, 3, n_calls)  # fmt: skip
    lib.bench_pe(*args)
    best = float("inf")
    for _ in range(reps):
        t = time.perf_counter()
        lib.bench_pe(*args)
        best = min(best, time.perf_counter() - t)
    return best / n_calls * 1e9


def lj_case(count: int, o: argparse.Namespace) -> None:
    box = (count / LJ_DENSITY) ** (1 / 3)
    variants = "abc"
    x0 = fcc(count, box)
    sims = {v: make_sim(x0, box, LJ_LAM, lj_potential(v)) for v in variants}
    first = sims["b"]
    first.step(o.lj_equil * count * M)
    for v in variants:
        if v != "b":
            copy_path(sims[v], first.path.x)
    names = {"a": "LJ @njit", "b": "LJ C++ batched", "c": "LJ C++ scalar"}
    runners = [pigs_runner(names[v], sims[v]) for v in variants]
    for v in variants:
        sims[v].step(500)
    measure(runners, max(MOVES[256] // o.shrink // 3, 500), o.reps)
    ref = next(r for r in runners if "batched" in r.name)
    n_calls = 200_000 // o.shrink
    for v, r in zip(variants, runners, strict=True):
        pe = plugin_time(sims[v], n_calls, o.reps)
        print(f"{count:4d} periodic {r.name:28s} {r.best:8.0f} {r.best / ref.best:6.2f}  "
              f"{fmt(r.acceptance())}   particle_energy {pe:7.0f} ns")  # fmt: skip
    sys.stdout.flush()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="about a minute: 3 reps, short runs")
    ap.add_argument("--variants", default="abcd", help="pigs variants of the Gaussian cases")
    ap.add_argument("--no-c", action="store_true", help="skip the C reference")
    ap.add_argument("--no-lj", action="store_true", help="skip the Lennard-Jones cases")
    ap.add_argument("--no-gauss", action="store_true", help="skip the Gaussian cases")
    o = ap.parse_args()
    o.reps, o.shrink, o.equil, o.lj_equil = (3, 5, 100, 30) if o.quick else (7, 1, 400, 100)
    print(f"{'N':>4} {'bc':8} {'variant':28} {'ns/att':>8} {'vs C':>6}  acceptance per stage 0-3")
    if not o.no_gauss:
        for n, periodic in CASES:
            gauss_case(n, periodic, o)
    if not o.no_lj:
        print(f"\nLennard-Jones, lam {LJ_LAM}, cutoff {LJ_CUTOFF}, density {LJ_DENSITY} "
              "(ratio: to the batched C++ term)")  # fmt: skip
        for count in LJ_SIZES:
            lj_case(count, o)


if __name__ == "__main__":
    main()
