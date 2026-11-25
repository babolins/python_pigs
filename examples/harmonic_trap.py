"""Non-interacting bosons in a three-dimensional isotropic harmonic trap.

Hamiltonian ``H = sum_i [-lam nabla_i^2 + k r_i^2 / 2]`` with ``lam = hbar^2 / 2m = 1/2``,
``m = 1`` and ``k = m omega^2``, so ``omega = sqrt(k)``. Each particle has the exact
ground-state energy ``3 omega / 2``, so ``E_0 = 3 N omega / 2``. The trial wavefunction is
``Psi_T = exp(-a r)``, which is not the exact ground state (a Gaussian), so the local
energy fluctuates and the path length ``beta`` matters.

Shows the built-in ``HarmonicTrap`` and ``ExponentialTrial``, and the ``PairCorrelation``
and ``RadialDensity`` observables. ``QuarticTrap`` and ``GaussianTrial`` swap in the same
way (for example ``pigs.QuarticTrap(k)`` and ``pigs.GaussianTrial(alpha)``).

Run with ``uv run python examples/harmonic_trap.py [--quick]``.
"""

import argparse

import numpy as np

import pigs
from pigs.analysis import binning_analysis

N = 4
LAM = 0.5
OMEGA = 1.0
A_WF = 0.8
BETA = 6.0
N_SLICES = 97  # tau = beta / (M - 1) = 1/16
R_MAX = 5.0
N_BINS = 25
SEED = 2026


def error(series: np.ndarray) -> float:
    """Statistical error of the mean of a correlated series (plateau of the binning)."""
    return float(binning_analysis(series)[1].max())


def main(quick: bool) -> None:
    n_blocks, sweeps, n_burn = (100, 50, 300) if quick else (1000, 100, 1000)

    pair_g = pigs.PairCorrelation(r_max=R_MAX, n_bins=N_BINS)
    density = pigs.RadialDensity(r_max=R_MAX, n_bins=N_BINS)
    sim = pigs.Simulation(
        pigs.System(n_particles=N, translation=pigs.Translation(ndim=3, lam=LAM)),
        potential=pigs.HarmonicTrap(k=OMEGA**2),  # V = k r^2 / 2
        trial=pigs.ExponentialTrial(alpha=A_WF),
        grid=pigs.TimeGrid(beta=BETA, n_slices=N_SLICES),
        observables=[pigs.MixedEnergy(), pair_g, density],
        rng=pigs.default_rng(SEED),
        initial=lambda system, rng: (rng.standard_normal((N, 3)), np.zeros((N, 0))),
    )
    sim.equilibrate(n_burn, tune=True)
    blocks = list(sim.run(n_blocks, sweeps))

    energy = np.array([b.means["energy"][2] for b in blocks]) * N  # per particle -> total
    exact = 1.5 * N * OMEGA
    err = error(energy)
    print(f"E (mixed estimator) = {energy.mean():.4f} +- {err:.4f}")
    print(f"E_0 (exact)         = {exact:.4f}   z = {(energy.mean() - exact) / err:+.2f}")

    g = np.mean([b.means["g_r"] for b in blocks], axis=0)
    rho = np.mean([b.means["radial_density"] for b in blocks], axis=0)
    print(f"{'r':>5} {'g(r)':>8} {'rho(r)':>8}")
    for r, gi, ri in list(zip(pair_g.bin_edges[:-1], g, rho, strict=True))[::3]:
        print(f"{r:5.2f} {gi:8.4f} {ri:8.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="short run (about 30 s)")
    main(parser.parse_args().quick)
