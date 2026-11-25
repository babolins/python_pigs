"""Non-interacting bosons in a one-dimensional periodic potential.

Hamiltonian ``H = sum_i [-lam d^2/dx_i^2 + v0 cos^2(k x_i)]`` on a periodic line of length
``L``, with ``lam = hbar^2 / 2m = 1/2``, ``k = n_sites pi / L`` (so the potential has
``n_sites`` wells, period ``L / n_sites``), ``v0 = 2`` and ``N = 4`` particles. The trial
wavefunction is the product of ``1 + a sin^2(k x_i)``, which peaks in the wells.

Shows how to write your own components:

* a one-body potential, a Numba function of the signature
  ``one_body(x, u, p, species_p, params)``;
* a trial wavefunction ``TrialWavefunction(one_body, one_body_derivs, params)``, with the
  gradient and Laplacian of ``ln Psi_T``;
* an observable, a subclass of ``ObservableBase`` (here the density profile along ``x``).

Periodicity is the user's responsibility: the potential and the trial wavefunction must
both be periodic in ``L``, which they are because ``n_sites`` is an integer. The exact
reference is the single-particle ground state, found by diagonalising ``H`` in a plane-wave
basis, so ``E_0 = N e_0``.

Run with ``uv run python examples/periodic_potential.py [--quick]``.
"""

import argparse
import math

import numpy as np
from numba import njit

import pigs
from pigs.analysis import binning_analysis

N = 4
LAM = 0.5
L = 8.0
N_SITES = 4
V0 = 2.0
A_WF = 0.5
K = N_SITES * np.pi / L
BETA = 4.0
N_SLICES = 65  # tau = beta / (M - 1) = 1/16
N_BINS = 16
N_PLANE_WAVES = 40  # plane waves exp(2 pi i n x / L), |n| <= this, in the reference
SEED = 2026


@njit
def lattice(x, u, p, species_p, params):
    """``V(x) = v0 cos^2(k x)``; ``params = [v0, k]`` (always keep parameters in params)."""
    c = math.cos(params[1] * x[0])
    return params[0] * c * c


@njit
def log_trial(x, u, p, species_p, params):
    """``ln(1 + a sin^2(k x))``."""
    s = math.sin(params[1] * x[0])
    return math.log(1.0 + params[0] * s * s)


@njit
def log_trial_derivs(x, u, p, species_p, params, grad_x, grad_u):
    """Add the gradient of ``ln Psi_T`` to ``grad_x``; return its Laplacians in ``x`` and
    on the sphere (there is no rotor here, so the second is 0)."""
    a, k = params[0], params[1]
    f = 1.0 + a * math.sin(k * x[0]) ** 2
    fp = a * k * math.sin(2.0 * k * x[0])
    fpp = 2.0 * a * k * k * math.cos(2.0 * k * x[0])
    grad_x[0] += fp / f
    return fpp / f - (fp / f) ** 2, 0.0


class DensityProfile(pigs.ObservableBase):
    """Probability density of the particle positions along ``x``, on ``[0, L)``."""

    name = "density_x"

    def __init__(self, length: float, n_bins: int) -> None:
        self.length = length
        self.n_bins = n_bins
        self.shape = (n_bins,)

    def measure(self, view: pigs.PathView) -> np.ndarray:
        x, _ = view.center()  # positions are stored wrapped into [0, L)
        counts, _ = np.histogram(x[:, 0], bins=self.n_bins, range=(0.0, self.length))
        return counts * (self.n_bins / (self.length * x.shape[0]))


def exact_ground_state(n_max: int) -> tuple[float, np.ndarray]:
    """Single-particle ground state in the plane-wave basis ``exp(2 pi i n x / L)``.

    ``v0 cos^2(k x) = v0/2 + (v0/2) cos(2 k x)`` couples ``n`` to ``n +- n_sites``.
    Returns ``(e_0, coefficients)`` indexed by ``n = -n_max..n_max``.
    """
    n = np.arange(-n_max, n_max + 1)
    h = np.diag(LAM * (2.0 * np.pi * n / L) ** 2 + V0 / 2.0)
    h += (V0 / 4.0) * (np.eye(n.size, k=N_SITES) + np.eye(n.size, k=-N_SITES))
    values, vectors = np.linalg.eigh(h)
    return float(values[0]), vectors[:, 0]


def exact_density(coeffs: np.ndarray, n_bins: int) -> np.ndarray:
    """``|psi_0|^2`` averaged over each of ``n_bins`` equal bins on ``[0, L)``."""
    n_max = (coeffs.size - 1) // 2
    n = np.arange(-n_max, n_max + 1)
    x = (np.arange(n_bins * 20) + 0.5) * (L / (n_bins * 20))
    psi = np.exp(2j * np.pi * np.outer(x, n) / L) @ coeffs
    rho = np.abs(psi) ** 2
    return rho.reshape(n_bins, 20).mean(axis=1) / (rho.mean() * L)


def error(series: np.ndarray) -> float:
    """Statistical error of the mean of a correlated series (plateau of the binning)."""
    return float(binning_analysis(series)[1].max())


def main(quick: bool) -> None:
    n_blocks, sweeps, n_burn = (100, 50, 300) if quick else (1000, 100, 1000)

    system = pigs.System(
        n_particles=N,
        translation=pigs.Translation(ndim=1, lam=LAM, boundary=pigs.PeriodicBox(L)),
    )
    sim = pigs.Simulation(
        system,
        potential=pigs.Potential(one_body=lattice, params=np.array([V0, K])),
        trial=pigs.TrialWavefunction(
            one_body=log_trial, one_body_derivs=log_trial_derivs, params=np.array([A_WF, K])
        ),
        grid=pigs.TimeGrid(beta=BETA, n_slices=N_SLICES),
        observables=[pigs.MixedEnergy(), DensityProfile(L, N_BINS)],
        rng=pigs.default_rng(SEED),
        initial=lambda system, rng: (rng.uniform(0.0, L, (N, 1)), np.zeros((N, 0))),
    )
    sim.equilibrate(n_burn, tune=True)
    blocks = list(sim.run(n_blocks, sweeps))

    energy = np.array([b.means["energy"][2] for b in blocks]) * N  # per particle -> total
    e0, coeffs = exact_ground_state(N_PLANE_WAVES)
    err = error(energy)
    print(f"E (mixed estimator) = {energy.mean():.4f} +- {err:.4f}")
    print(f"E_0 = N e_0 (exact) = {N * e0:.4f}   z = {(energy.mean() - N * e0) / err:+.2f}")

    rho = np.array([b.means["density_x"] for b in blocks])
    rho_exact = exact_density(coeffs, N_BINS)
    rho_err = np.array([error(rho[:, i]) for i in range(N_BINS)])
    print(f"{'x':>6} {'rho(x) MC':>18} {'exact':>8}")
    for i in range(0, N_BINS, 2):
        x = (i + 0.5) * L / N_BINS
        print(f"{x:6.2f} {rho[:, i].mean():9.4f} +- {rho_err[i]:.4f} {rho_exact[i]:8.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="short run (about 30 s)")
    main(parser.parse_args().quick)
