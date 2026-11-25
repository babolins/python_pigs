"""Dipolar rotors pinned on a deformed square lattice, with a trial wavefunction by stripe.

``N = n_side^2`` rotors sit on rows ``y = j sin(phi)``; row ``j`` is shifted along ``x`` by
``(j mod 2) cos(phi)``, so ``phi = pi/2`` is the square lattice and ``phi = pi/3`` the
triangular one. The periodic supercell is rectangular, ``(n_side, 0)`` by
``(0, n_side sin(phi))``. The rotors interact through the dipole-dipole energy (Ewald-summed
over all periodic images, as in ``triangular_lattice.py``) and a field along ``z``:

``H = sum_i [B L_i^2 - u cos(theta_i)] + sum_{i<j} u_i^T S_ij u_j``  (energies in units of ``B``).

The trial wavefunction ``exp(a n_z + s_i b n_x)`` has the sign ``s_i = +1`` in even rows
and ``-1`` in odd rows ("stripes"), and the rotors start along ``+x`` and ``-x`` in the same
stripes, so the example probes a staggered in-plane order.

Shows:

* species labels on the ``System``: the stripe of each rotor is its species, and a potential
  or trial term receives it as ``species_p`` (here in a one-body trial term);
* a custom rotor trial wavefunction with derivatives. Rotor derivatives are taken on the
  sphere: for ``f = c.u`` the tangential gradient is ``c - (c.u) u`` and the Laplace-Beltrami
  Laplacian is ``-2 c.u``. ``pigs.testing.check_trial`` verifies them;
* a user observable, the staggered in-plane polarisation ``(1/N) sum_i s_i u_ix``.

Run with ``uv run python examples/striped_lattice.py [--quick]``.
"""

import argparse
import math

import numpy as np
from numba import njit

import pigs
import pigs.testing
from pigs.analysis import binning_analysis
from pigs.potentials import dipolar_coupling_tensor

N_SIDE = 4  # must be even for the supercell to match the row shifts; N = 16
PHI = 1.1  # row angle, between pi/3 (triangular, 1.047) and pi/2 (square)
B = 1.0
C_DD = 12.0
FIELD = 3.0  # u
A_WF = 1.5  # trial exponent a (along z)
B_WF = 0.7  # trial exponent b (along +-x, by stripe)
BETA = 4.0
N_SLICES = 33  # tau = 1/8
SEED = 2026


@njit
def stripe_trial(x, u, p, species_p, params):
    """``a u_z + s b u_x`` with ``s = 1 - 2 species_p``; ``params = [a, b]``."""
    return params[0] * u[2] + params[1] * (1.0 - 2.0 * species_p) * u[0]


@njit
def stripe_trial_derivs(x, u, p, species_p, params, grad_x, grad_u):
    """Tangential gradient ``c - (c.u) u`` and Laplacian ``-2 c.u`` for ``f = c.u``."""
    c0 = params[1] * (1.0 - 2.0 * species_p)
    c2 = params[0]
    cu = c0 * u[0] + c2 * u[2]
    grad_u[0] += c0 - cu * u[0]
    grad_u[1] += -cu * u[1]
    grad_u[2] += c2 - cu * u[2]
    return 0.0, -2.0 * cu


def deformed_square_sites(n_side: int, phi: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sites, supercell vectors and stripe label (the row parity) of the lattice."""
    j, i = np.divmod(np.arange(n_side * n_side), n_side)
    sites = np.column_stack([i + (j % 2) * math.cos(phi), j * math.sin(phi)])
    cell = np.array([[n_side, 0.0], [0.0, n_side * math.sin(phi)]])
    return sites, cell, j % 2


class StaggeredPolarization(pigs.ObservableBase):
    """``(1/N) sum_i s_i u_ix`` with the stripe sign ``s_i = 1 - 2 species_i``."""

    name = "p_stagg"
    shape = ()

    def bind(self, simulation: pigs.Simulation, system: pigs.System, grid: pigs.TimeGrid) -> None:
        self.sign = 1.0 - 2.0 * system.species_array()

    def measure(self, view: pigs.PathView) -> np.ndarray:
        _, u = view.center()
        return np.array(np.mean(self.sign * u[:, 0]))


def error(series: np.ndarray) -> float:
    """Statistical error of the mean of a correlated series (plateau of the binning)."""
    return float(binning_analysis(series)[1].max())


def main(quick: bool) -> None:
    n_blocks, sweeps, n_burn = (100, 50, 300) if quick else (1000, 100, 1000)

    sites, cell, stripe = deformed_square_sites(N_SIDE, PHI)
    n = sites.shape[0]
    system = pigs.System(n_particles=n, rotation=pigs.LinearRotor(B=B), species=stripe)
    trial = pigs.TrialWavefunction(
        one_body=stripe_trial,
        one_body_derivs=stripe_trial_derivs,
        params=np.array([A_WF, B_WF]),
    )
    pigs.testing.check_trial(trial, system, pigs.default_rng(SEED))

    u0 = np.zeros((n, 3))
    u0[:, 0] = 1.0 - 2.0 * stripe  # +x in even rows, -x in odd rows
    sim = pigs.Simulation(
        system,
        potential=pigs.CouplingTensor(dipolar_coupling_tensor(sites, cell, strength=C_DD))
        + pigs.ExternalField(strength=FIELD),
        trial=trial,
        grid=pigs.TimeGrid(beta=BETA, n_slices=N_SLICES),
        observables=[pigs.MixedEnergy(), pigs.Polarization(), StaggeredPolarization()],
        rng=pigs.default_rng(SEED),
        initial=(np.zeros((n, 0)), u0),
    )
    sim.equilibrate(n_burn, tune=True)
    blocks = list(sim.run(n_blocks, sweeps))

    energy = np.array([b.means["energy"][2] for b in blocks])  # per rotor
    pol = np.array([b.means["polarization"] for b in blocks])
    stagg = np.array([b.means["p_stagg"] for b in blocks])
    print(f"E per rotor (mixed estimator) = {energy.mean():.4f} +- {error(energy):.4f}")
    print(f"<P_z> = {pol[:, 2].mean():.4f} +- {error(pol[:, 2]):.4f}")
    print(f"staggered P_x = {stagg.mean():+.4f} +- {error(stagg):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="short run (about 30 s)")
    main(parser.parse_args().quick)
