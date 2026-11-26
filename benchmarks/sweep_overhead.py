"""Where does ``Simulation.run`` spend its time for small systems?

uv run python benchmarks/sweep_overhead.py [--profile]

For N = 1, 4, 16 trapped particles with a Gaussian pair interaction and M = 17, 65 (default
schedule, MixedEnergy + CenterPotential observables), prints microseconds per sweep: the total
of ``run``, the C++ engine's ``run_steps``, and the Python parts around it (parameter
check, measurement, accumulation, the periodic check). ``--profile`` adds a cProfile listing of
one case.
"""

import argparse
import cProfile
import pstats
import time
import warnings

import numpy as np

import pigs

warnings.simplefilter("ignore")


class Timed:
    """Accumulates the wall time of the calls of one function."""

    def __init__(self, f):
        self.f, self.total = f, 0.0

    def __call__(self, *a, **k):
        t = time.perf_counter()
        try:
            return self.f(*a, **k)
        finally:
            self.total += time.perf_counter() - t


class TimedEngine:
    """The engine with ``run_steps`` timed (the nanobind object takes no attributes)."""

    def __init__(self, engine):
        self._engine = engine
        self.run_steps = Timed(engine.run_steps)

    def __getattr__(self, name):
        return getattr(self._engine, name)


def make(n: int, m: int) -> pigs.Simulation:
    rng = np.random.default_rng(1)
    system = pigs.System(n, translation=pigs.Translation(3, 0.5, pigs.OpenBoundary()))
    pair = pigs.Potential.from_cpp(
        "struct G { double eps, inv; template <class V> V pair(const pigs::Pair<V>& q) const "
        "{ return eps * pigs::exp(-q.r2 * inv); } }; PIGS_POTENTIAL(G, eps, inv)",
        {"eps": 2.0, "inv": 2.0},
        cutoff=1.5,
    )
    potential = pigs.HarmonicTrap(1.0) + pair if n > 1 else pigs.HarmonicTrap(1.0)
    return pigs.Simulation(
        system,
        potential,
        pigs.GaussianTrial(0.5),
        pigs.TimeGrid(2.0, m),
        action=pigs.PrimitiveAction(),
        observables=[pigs.MixedEnergy(), pigs.CenterPotential()],
        initial=(rng.normal(size=(n, 3)), np.zeros((n, 0))),
        rng=3,
    )


def one_case(n: int, m: int, sweeps: int, profile: bool) -> None:
    sim = make(n, m)
    sim.equilibrate(20)
    engine = TimedEngine(sim._engine)
    sim._engine = engine
    sync, measure, check = (
        Timed(sim._sync_potential_params),
        Timed(sim._measure),
        Timed(sim._check),
    )
    sim._sync_potential_params, sim._measure, sim._check = sync, measure, check
    blocks = 5
    prof = cProfile.Profile() if profile else None
    t0 = time.perf_counter()
    if prof:
        prof.enable()
    for _ in sim.run(blocks, sweeps // blocks):
        pass
    if prof:
        prof.disable()
    total = time.perf_counter() - t0
    k = blocks * (sweeps // blocks)
    us = 1e6 / k
    rest = total - engine.run_steps.total - sync.total - measure.total - check.total
    print(
        f"N={n:3d} M={m:3d} steps/sweep {sim.steps_per_sweep:5d}: "
        f"total {total * us:7.1f} us/sweep; "
        f"run_steps {engine.run_steps.total * us:7.1f} ({engine.run_steps.total / total:4.0%}); "
        f"sync params {sync.total * us:5.1f}; measure {measure.total * us:5.1f}; "
        f"periodic check {check.total * us:5.1f}; "
        f"rest (accumulate, loop) {rest * us:5.1f}"
    )
    if prof:
        pstats.Stats(prof).sort_stats("tottime").print_stats(12)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--sweeps", type=int, default=2000)
    o = ap.parse_args()
    for n in (1, 4, 16):
        for m in (17, 65):
            one_case(n, m, o.sweeps, o.profile and (n, m) == (1, 17))


if __name__ == "__main__":
    main()
