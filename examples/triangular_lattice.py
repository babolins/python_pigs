"""Dipolar rotors pinned on a two-dimensional triangular lattice, in a periodic supercell.

``N = 12`` rotors sit on the sites of a triangular lattice (spacing 1) and interact through
the dipole-dipole energy ``C_dd / (4 pi) (u_i.u_j - 3 (u_i.rhat)(u_j.rhat)) / r^3``, summed
over all periodic images of the supercell. A field along ``z`` (perpendicular to the
lattice plane) polarises them:

``H = sum_i [B L_i^2 - u cos(theta_i)] + sum_{i<j} u_i^T S_ij u_j``  (energies in units of ``B``).

Shows:

* a rotor-only ``System`` (no translation: the positions are fixed by the lattice, so they
  are not degrees of freedom);
* ``pigs.potentials.dipolar_coupling_tensor``, which Ewald-sums the interaction over all
  images and returns the tensor ``S`` of a ``CouplingTensor``;
* ``FieldAlignedRotorTrial`` with a tilted axis, so the trial wavefunction may favour
  in-plane order as well as polarisation along the field;
* a small user-written observable, the in-plane polarisation magnitude ``|P_xy|`` of each
  configuration. It cannot be obtained from the block mean of ``Polarization``, because
  the mean of a magnitude is not the magnitude of the mean.

The supercell vectors and the site generator must be consistent: the supercell is
``n1`` by ``n2`` primitive cells, so its vectors are ``n1 a1`` and ``n2 a2``, and the
sites are ``i a1 + j a2`` with ``0 <= i < n1``, ``0 <= j < n2``. If the generator and the
supercell disagree, the lattice sum describes a different crystal (``dipolar_coupling_tensor``
catches the extreme case of two sites that coincide modulo a lattice vector).

Run with ``uv run python examples/triangular_lattice.py [--quick]``.
"""

import argparse
import math

import numpy as np

import pigs
from pigs.analysis import binning_analysis
from pigs.potentials import dipolar_coupling_tensor

N1, N2 = 4, 3  # supercell: N1 x N2 primitive cells, N = 12 rotors
B = 1.0
C_DD = 6.0  # nearest-neighbour coupling C_dd / (4 pi) = 0.48
FIELD = 6.0  # u
A_WF = 2.0  # trial exponent along z
B_WF = 0.5  # trial exponent along x (tilted axis)
BETA = 4.0
N_SLICES = 33  # tau = 1/8
SEED = 2026

# Primitive vectors of the triangular lattice (spacing 1).
A1 = np.array([1.0, 0.0])
A2 = np.array([0.5, math.sqrt(3.0) / 2.0])


def triangular_sites(n1: int, n2: int) -> tuple[np.ndarray, np.ndarray]:
    """Sites ``i a1 + j a2`` of an ``n1 x n2`` supercell and its two lattice vectors."""
    sites = np.array([i * A1 + j * A2 for j in range(n2) for i in range(n1)])
    cell = np.array([n1 * A1, n2 * A2])
    return sites, cell


class InPlanePolarization(pigs.ObservableBase):
    """``|P_xy| = |(1/N) sum_i (u_ix, u_iy)|`` of the centre-slice configuration."""

    name = "p_xy"
    shape = ()

    def measure(self, view: pigs.PathView) -> np.ndarray:
        _, u = view.center()
        return np.array(np.hypot(*u[:, :2].mean(axis=0)))


def error(series: np.ndarray) -> float:
    """Statistical error of the mean of a correlated series (plateau of the binning)."""
    return float(binning_analysis(series)[1].max())


def main(quick: bool) -> None:
    n_blocks, sweeps, n_burn = (100, 50, 300) if quick else (1000, 100, 1000)

    sites, cell = triangular_sites(N1, N2)
    n = sites.shape[0]
    s = dipolar_coupling_tensor(sites, cell, strength=C_DD)
    axis = [B_WF, 0.0, A_WF]
    sim = pigs.Simulation(
        pigs.System(n_particles=n, rotation=pigs.LinearRotor(B=B)),
        potential=pigs.CouplingTensor(s) + pigs.ExternalField(strength=FIELD),
        trial=pigs.FieldAlignedRotorTrial(a=float(np.hypot(A_WF, B_WF)), axis=axis),
        grid=pigs.TimeGrid(beta=BETA, n_slices=N_SLICES),
        observables=[pigs.MixedEnergy(), pigs.Polarization(), InPlanePolarization()],
        rng=pigs.default_rng(SEED),
        initial=(np.zeros((n, 0)), np.tile([0.0, 0.0, 1.0], (n, 1))),
    )
    sim.equilibrate(n_burn, tune=True)
    blocks = list(sim.run(n_blocks, sweeps))

    energy = np.array([b.means["energy"][2] for b in blocks])  # per rotor
    pol = np.array([b.means["polarization"] for b in blocks])
    p_xy = np.array([b.means["p_xy"] for b in blocks])
    print(f"E per rotor (mixed estimator) = {energy.mean():.4f} +- {error(energy):.4f}")
    for k, name in enumerate("xyz"):
        print(f"<P_{name}> = {pol[:, k].mean():+.4f} +- {error(pol[:, k]):.4f}")
    print(f"<|P_xy|> = {p_xy.mean():.4f} +- {error(p_xy):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="short run (about 30 s)")
    main(parser.parse_args().quick)
