"""Bosons in a 3D harmonic trap using built-in components, with replicas run in parallel
by the user (the library itself is single-threaded). This will not run until the library
is implemented.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

import pigs

OMEGA = 1.0
N = 8


def run_replica(replica: int, seed: int = 2026) -> np.ndarray:
    system = pigs.System(n_particles=N, translation=pigs.Translation(ndim=3, lam=0.5))
    rng = pigs.default_rng(seed, replica=replica)
    sim = pigs.Simulation(
        system,
        potential=pigs.HarmonicTrap(k=OMEGA**2),
        trial=pigs.GaussianTrial(alpha=0.4),
        grid=pigs.TimeGrid(beta=6.0, n_slices=193),
        observables=[pigs.MixedEnergy(), pigs.RadialDensity(r_max=4.0, n_bins=80)],
        rng=rng,
        initial=lambda system, rng: (rng.standard_normal((N, 3)), np.zeros((N, 0))),
    )
    sim.equilibrate(500, tune=True)
    return np.array([b.means["energy"] for b in sim.run(n_blocks=100, sweeps_per_block=20)])


if __name__ == "__main__":
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(run_replica, range(4)))
    energy = np.stack(results)  # (replica, block, 3)
    print("E/N =", energy[..., 2].mean(), "(exact 1.5 for non-interacting particles)")
