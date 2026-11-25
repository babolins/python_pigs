"""Dipolar rotors in a harmonic trap, moving in a plane, polarised by a field.

``N`` linear rotors move in the ``xy`` plane (2D positions, 3D orientations) with

``H = sum_i [-lam nabla_i^2 + B L_i^2 + k r_i^2 / 2 - u cos(theta_i)] + sum_{i<j} V(r_ij)``,

where ``theta`` is the angle between the dipole and the ``z`` axis, which is
perpendicular to the plane. The pair interaction is the dipole-dipole energy
``C_dd / (4 pi) (u_i.u_j - 3 (u_i.rhat)(u_j.rhat)) / r^3`` plus a short-range repulsive
core ``(sigma / r)^12``. The core is part of the model: without it the head-to-tail
``-1/r^3`` attraction of tilted dipoles is unbounded and the cluster collapses unless the
field is very strong. Units: ``lam = hbar^2/2m`` and ``B`` in energy units.

The example uses ``PrimitiveAction`` (``tau = 1/8``), not the default
``ExtrapolatedAction``: the extrapolated action is not valid for a steep repulsive core,
because it accepts paths whose beads overlap inside a block (its ``coarse_dominated``
move statistic counts them, and the simulation warns). Halving ``tau`` changes the energy
by less than about twice its error in a short run.

The trial wavefunction is ``exp(-alpha sum r_i^2) * exp(a sum cos(theta_i))``, and the
rotors start on a triangular-lattice patch inside a disk, pointing along ``+z``.

Shows the built-in ``HarmonicTrap``, ``ExternalField`` and ``DipoleDipole`` potentials,
a user-written pair term added with ``+``, ``GaussianTrial * FieldAlignedRotorTrial``,
a custom initial configuration, and the ``PairCorrelation`` and ``Polarization``
observables. There is no exact reference, so the example prints the energy, the position
of the first peak of ``g(r)``, the polarisation, and the smallest pair distance reached.

Run with ``uv run python examples/trapped_dipoles.py [--quick]``.
"""

import argparse
import math

import numpy as np
from numba import njit

import pigs
from pigs.analysis import binning_analysis

N = 7  # a hexagonal patch of the lattice: 7 or 19
LAM = 0.5
B = 0.2
K_TRAP = 1.0
FIELD = 4.0  # u
C_DD = 4.0
SIGMA = 1.0  # core (sigma / r)^12
A_ROTOR = 3.0  # rotor trial exponent a
ALPHA = 0.5  # Gaussian trial exponent
A_LAT = 1.5  # lattice spacing of the starting configuration
BETA = 4.0
N_SLICES = 33  # tau = 1/8
R_MAX = 6.0
N_BINS = 30
SEED = 2026


@njit
def dot(a, b):
    s = 0.0
    for k in range(a.shape[0]):
        s += a[k] * b[k]
    return s


@njit
def core(dr, ui, uj, i, j, si, sj, params):
    """Repulsive core ``(sigma / r)^12``; ``params = [sigma]``."""
    s2 = params[0] * params[0] / dot(dr, dr)
    return s2**6


def disk_sites(n_shells: int, spacing: float) -> np.ndarray:
    """Sites of a triangular lattice within ``n_shells * spacing`` of the origin."""
    a1 = spacing * np.array([1.0, 0.0])
    a2 = spacing * np.array([0.5, math.sqrt(3.0) / 2.0])
    n = np.arange(-n_shells, n_shells + 1)
    pts = np.array([i * a1 + j * a2 for i in n for j in n])
    inside = np.hypot(pts[:, 0], pts[:, 1]) <= n_shells * spacing * (1.0 + 1e-9)
    return pts[inside]


def error(series: np.ndarray) -> float:
    """Statistical error of the mean of a correlated series (plateau of the binning)."""
    return float(binning_analysis(series)[1].max())


class MinDistance(pigs.ObservableBase):
    """Smallest pair distance at the centre slice (a collapse detector)."""

    name = "r_min"
    shape = ()

    def measure(self, view: pigs.PathView) -> np.ndarray:
        x, _ = view.center()
        d = np.hypot(*(x[:, None, :] - x[None, :, :]).transpose(2, 0, 1))
        return np.array(d[np.triu_indices(x.shape[0], 1)].min())


def main(quick: bool) -> None:
    n_blocks, sweeps, n_burn = (100, 50, 300) if quick else (1000, 100, 1000)

    sites = disk_sites({7: 1, 19: 2}[N], A_LAT)
    assert sites.shape[0] == N
    potential = (
        pigs.HarmonicTrap(K_TRAP)
        + pigs.ExternalField(strength=FIELD)
        + pigs.DipoleDipole(C_DD)
        + pigs.Potential(pair=core, params=np.array([SIGMA]))
    )
    system = pigs.System(
        n_particles=N,
        translation=pigs.Translation(ndim=2, lam=LAM),
        rotation=pigs.LinearRotor(B=B),
    )
    g_r = pigs.PairCorrelation(R_MAX, N_BINS)
    sim = pigs.Simulation(
        system,
        potential=potential,
        trial=pigs.GaussianTrial(ALPHA) * pigs.FieldAlignedRotorTrial(a=A_ROTOR),
        grid=pigs.TimeGrid(beta=BETA, n_slices=N_SLICES),
        observables=[
            pigs.MixedEnergy(),
            g_r,
            pigs.Polarization(),
            MinDistance(),
        ],
        action=pigs.PrimitiveAction(),  # see the docstring
        rng=pigs.default_rng(SEED),
        initial=(sites, np.tile([0.0, 0.0, 1.0], (N, 1))),
    )
    sim.equilibrate(n_burn, tune=True)
    blocks = list(sim.run(n_blocks, sweeps))

    energy = np.array([b.means["energy"][2] for b in blocks]) * N  # per particle -> total
    g = np.array([b.means["g_r"] for b in blocks])
    pz = np.array([b.means["polarization"][2] for b in blocks])
    r_min = np.array([b.means["r_min"] for b in blocks])
    print(f"E (mixed estimator) = {energy.mean():.3f} +- {error(energy):.3f}")
    print(f"<P_z> per rotor     = {pz.mean():.4f} +- {error(pz):.4f}")
    edges = g_r.bin_edges
    centres = 0.5 * (edges[1:] + edges[:-1])
    print(f"g(r) peak at r = {centres[g.mean(axis=0).argmax()]:.2f}  (start lattice: {A_LAT})")
    print(f"smallest pair distance (mean over sweeps) = {r_min.mean():.2f} (core sigma = {SIGMA})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="short run (about 30 s)")
    main(parser.parse_args().quick)
