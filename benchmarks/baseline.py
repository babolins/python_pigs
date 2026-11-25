"""Performance baseline: sweeps per second of pigs on three representative systems.

    uv run python benchmarks/baseline.py [--quick] [--reps 5] [--cases sd cluster cluster64]

Informational only (no thresholds). Each case is built with the default move schedule, the
default (extrapolated) action and the "particle" cache. Compile time is measured as
construction plus the first sweep minus a steady sweep, and is excluded from the rates.
The timed unit is one compiled ``sim.step`` call of a fixed number of sweeps (``SWEEPS``) with
no observables, after 500 tuned equilibration sweeps, repeated ``--reps`` times in round-robin
order over the cases; the best repetition is reported together with the spread (worst / best).
Compare ratios from one run on a quiet machine, not absolute numbers (see benchmarks/README.md).

Cases
-----
sd
    A single dipole: one rotor in a field (``ExternalField`` + ``FieldAlignedRotorTrial``),
    ``M = 65``, ``beta = 8``.
cluster
    Four particles in a 3D harmonic trap with a Gaussian pair interaction (the exactly
    solvable cluster of the physics tests, with the exact trial), ``M = 33``, ``beta = 2``.
cluster64
    64 rotors pinned on a periodic 4x4x4 cubic lattice, coupled by the Ewald dipolar
    ``CouplingTensor`` and a field. Chosen over 64 trapped translating dipoles because it
    exercises the O(N) pair loop with a dense tensor on rotors only, in a configuration
    where every pair term is nonzero and nothing is cut off; the translating variant is
    dominated by the same pair loop plus the cutoff handling already covered by ``cluster``.
    ``M = 33``, ``beta = 4``.
"""

import argparse
import math
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numba import njit

import pigs
from pigs.potentials import dipolar_coupling_tensor


@njit(nogil=True)
def _pair_spring(
    dr, ui, uj, i, j, species_i, species_j, params
):  # numba kernel with the pair-potential signature
    s = 0.0
    for a in range(dr.shape[0]):
        s += dr[a] * dr[a]
    return 0.5 * params[0] * s


def single_dipole() -> pigs.Simulation:
    """One rotor, ``V = -2 cos(theta)``, trial ``exp(cos(theta))``; M = 65, beta = 8."""
    return pigs.Simulation(
        pigs.System(n_particles=1, rotation=pigs.LinearRotor(B=1.0)),
        potential=pigs.ExternalField(strength=2.0),
        trial=pigs.FieldAlignedRotorTrial(a=1.0),
        grid=pigs.TimeGrid(beta=8.0, n_slices=65),
        rng=pigs.default_rng(1),
    )


def harmonic_cluster() -> pigs.Simulation:
    """Four particles, ``V = sum |x|^2 / 2 + 0.5 sum_{i<j} |x_i - x_j|^2 / 2``, lam = 1/2,
    exact trial ``Gaussian(a) * PairGaussian(c)``; M = 33, beta = 2."""
    n, lam, k_trap, k_pair = 4, 0.5, 1.0, 0.5
    omega_c = math.sqrt(2 * lam * k_trap)
    omega_r = math.sqrt(2 * lam * (k_trap + n * k_pair))
    a = omega_c / (4 * lam)
    c = (omega_r - omega_c) / (4 * lam * n)
    return pigs.Simulation(
        pigs.System(n, translation=pigs.Translation(3, lam)),
        potential=pigs.HarmonicTrap(k_trap)
        + pigs.Potential(pair=_pair_spring, params=np.array([k_pair]), name="PairSpring"),
        trial=pigs.GaussianTrial(a) * pigs.PairGaussianTrial(c),
        grid=pigs.TimeGrid(beta=2.0, n_slices=33),
        rng=pigs.default_rng(2),
    )


def lattice_rotors(side: int = 4) -> pigs.Simulation:
    """``side**3`` rotors pinned on a periodic cubic lattice (spacing 1, one cell holding
    all of them), Ewald dipolar couplings, field 2, M = 33, beta = 4."""
    sites = np.array([(i, j, k) for i in range(side) for j in range(side) for k in range(side)])
    tensor = dipolar_coupling_tensor(sites, side * np.eye(3), strength=4.0, surface="tinfoil")
    return pigs.Simulation(
        pigs.System(n_particles=len(sites), rotation=pigs.LinearRotor(B=1.0)),
        potential=pigs.CouplingTensor(tensor) + pigs.ExternalField(strength=2.0),
        trial=pigs.FieldAlignedRotorTrial(a=1.0),
        grid=pigs.TimeGrid(beta=4.0, n_slices=33),
        rng=pigs.default_rng(3),
    )


CASES: dict[str, Callable[[], pigs.Simulation]] = {
    "sd": single_dipole,
    "cluster": harmonic_cluster,
    "cluster64": lattice_rotors,
}


@dataclass
class Result:
    name: str
    sim: pigs.Simulation
    compile_s: float
    sweeps: int
    times: list[float] = field(default_factory=list)

    @property
    def moves(self) -> int:
        return self.sweeps * self.sim.steps_per_sweep

    def row(self) -> str:
        best, worst = min(self.times), max(self.times)
        return (
            f"{self.name:<10} {self.sim.steps_per_sweep:>9} {self.sweeps / best:>12,.0f} "
            f"{best / self.moves * 1e9:>10.0f} {worst / best:>7.3f} {self.compile_s:>10.1f}"
        )


#: Sweeps per timed repetition (about 1-2 s each at the time of writing). Fixed, not derived
#: from a timing, so every run moves through the same stretch of the Markov chain.
SWEEPS = {"sd": 100_000, "cluster": 100_000, "cluster64": 3_000}


def build(name: str, sweeps: int) -> Result:
    """Build a case, equilibrate it, and measure its compile time (construction plus the
    first sweep, minus a steady sweep)."""
    t0 = time.perf_counter()
    sim = CASES[name]()
    t1 = time.perf_counter()
    sim.sweep()  # first call compiles the rest
    t2 = time.perf_counter()
    sim.sweep()
    t3 = time.perf_counter()
    sim.equilibrate(500, tune=True)
    return Result(name, sim, (t1 - t0) + (t2 - t1) - (t3 - t2), sweeps)


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="10x fewer sweeps, 3 repetitions")
    parser.add_argument("--reps", type=int, default=None, help="repetitions (default 5; quick 3)")
    parser.add_argument("--cases", nargs="*", choices=sorted(CASES), default=sorted(CASES))
    args = parser.parse_args()
    reps = args.reps or (3 if args.quick else 5)
    scale = 10 if args.quick else 1

    results = [build(name, max(10, SWEEPS[name] // scale)) for name in args.cases]
    for _ in range(reps):  # round robin, so slow drifts of the machine hit every case alike
        for r in results:
            t0 = time.perf_counter()
            r.sim.step(r.moves)
            r.times.append(time.perf_counter() - t0)

    print(f"load average at the end: {os.getloadavg()[0]:.2f}; best of {reps} repetitions")
    print(
        f"{'case':<10} {'steps/sw':>9} {'sweeps/s':>12} {'ns/move':>10} "
        f"{'spread':>7} {'compile s':>10}"
    )
    for r in results:
        print(r.row())


if __name__ == "__main__":
    main()
