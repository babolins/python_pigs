"""Two harmonic oscillators coupled by a spring, with an exact trial wavefunction.

Two particles in one dimension, in a harmonic trap and coupled by a spring,

``H = sum_i [-lam d^2/dx_i^2 + x_i^2 / 2] + gamma^2 (x_1 - x_2)^2 / 2``,

with ``lam = hbar^2 / 2m = 1/2`` (so ``m = 1``) and ``gamma = 1``. In the centre-of-mass
and relative coordinates ``R = (x_1 + x_2) / sqrt(2)`` and ``r = (x_1 - x_2) / sqrt(2)``
the problem separates into two oscillators with frequencies ``1`` and
``eta = sqrt(1 + 2 gamma^2)``. Hence ``E_0 = (1 + eta) / 2`` and
``<(x_1 - x_2)^2> = 2 <r^2> = 1 / eta``.

The exact ground state is ``exp(-(R^2 + eta r^2) / 2)``, which is
``GaussianTrial(1/2) * PairGaussianTrial((eta - 1) / 4)``. For this trial the local
energy is the same at every configuration (zero variance), so the mixed estimator is
``E_0`` to rounding error. The example then repeats the run with a deliberately poor
trial (no pair factor, so the spring is ignored). The mixed estimator is exact for any
trial wavefunction once ``beta`` is large enough that the imaginary-time projection has
removed the excited states, so it still converges to ``E_0``, now with statistical noise.

Shows a user-written pair potential (a Numba function ``pair(dr, ui, uj, i, j, si, sj,
params)``) added to the built-in ``HarmonicTrap`` with ``+``, ``PairGaussianTrial``,
and a small user observable ``<(x_1 - x_2)^2>`` measured on the centre slice.

Run with ``uv run python examples/coupled_oscillators.py [--quick]``.
"""

import argparse
import math

import numpy as np
from numba import njit

import pigs
from pigs.analysis import binning_analysis

GAMMA = 1.0  # spring constant of the coupling is gamma^2
LAM = 0.5
BETA = 4.0
N_SLICES = 65  # tau = beta / (M - 1) = 1/16
SEED = 2026


@njit
def spring(dr, ui, uj, i, j, si, sj, params):
    """``gamma^2 (x_i - x_j)^2 / 2``; ``params = [gamma^2]``."""
    return 0.5 * params[0] * dr[0] * dr[0]


class SquaredDistance(pigs.ObservableBase):
    """``(x_1 - x_2)^2`` at the centre slice."""

    name = "dx2"
    shape = ()

    def measure(self, view: pigs.PathView) -> np.ndarray:
        x, _ = view.center()
        return np.array((x[0, 0] - x[1, 0]) ** 2)


def error(series: np.ndarray) -> float:
    """Statistical error of the mean of a correlated series (plateau of the binning)."""
    return float(binning_analysis(series)[1].max())


def run(pair_coefficient: float, quick: bool) -> list[pigs.BlockResult]:
    """Run with the trial ``GaussianTrial(1/2) * PairGaussianTrial(pair_coefficient)``."""
    n_blocks, sweeps, n_burn = (100, 50, 300) if quick else (1000, 100, 1000)
    potential = pigs.HarmonicTrap(1.0) + pigs.Potential(pair=spring, params=np.array([GAMMA**2]))
    sim = pigs.Simulation(
        pigs.System(n_particles=2, translation=pigs.Translation(ndim=1, lam=LAM)),
        potential=potential,
        trial=pigs.GaussianTrial(0.5) * pigs.PairGaussianTrial(pair_coefficient),
        grid=pigs.TimeGrid(beta=BETA, n_slices=N_SLICES),
        observables=[pigs.MixedEnergy(), SquaredDistance()],
        rng=pigs.default_rng(SEED),
    )
    sim.equilibrate(n_burn, tune=True)
    return list(sim.run(n_blocks, sweeps))


def main(quick: bool) -> None:
    eta = math.sqrt(1.0 + 2.0 * GAMMA**2)
    e0 = (1.0 + eta) / 2.0
    dx2_exact = 1.0 / eta
    print(f"gamma = {GAMMA}, eta = {eta:.5f}")
    print(f"E_0 = (1 + eta) / 2 = {e0:.6f},  <(x1 - x2)^2> = 1 / eta = {dx2_exact:.5f}")

    for label, c in (("exact trial", (eta - 1.0) / 4.0), ("poor trial (no pair factor)", 0.0)):
        blocks = run(c, quick)
        energy = np.array([b.means["energy"][2] for b in blocks]) * 2  # per particle -> total
        dx2 = np.array([b.means["dx2"] for b in blocks])
        err = error(energy)
        print(f"\n{label}: pair coefficient c = {c:.5f}")
        print(f"  E = {energy.mean():.6f} +- {err:.6f}   E - E_0 = {energy.mean() - e0:+.2e}")
        print(f"  <(x1 - x2)^2> = {dx2.mean():.4f} +- {error(dx2):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="short run (about 30 s)")
    main(parser.parse_args().quick)
