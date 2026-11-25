"""Two interacting linear rotors in a field.

Hamiltonian ``H = B (L1^2 + L2^2) + alpha cos(theta1) cos(theta2) - u (cos(theta1) +
cos(theta2))`` with ``B = 1``, ``alpha = 2`` and ``u = 2`` (energies in units of ``B``).
The coupling is the ``zz`` element of a 3x3 coupling tensor between the two rotors, and
the trial wavefunction is ``Psi_T = exp(a (cos(theta1) + cos(theta2)))``.

Shows ``CouplingTensor`` (orientational couplings from a tensor ``S[i, j]``, with
``V = sum_{i<j} u_i^T S_ij u_j``) added to an ``ExternalField`` with ``+``, and
``FieldAlignedRotorTrial``. The exact energy comes from diagonalising ``H`` in a product
basis ``Y_{l1,0} Y_{l2,0}``: every ``cos(theta_i)`` conserves its own ``m_i``, so the
ground state has ``m_1 = m_2 = 0``.

Run with ``uv run python examples/coupled_rotors.py [--quick]``.
"""

import argparse

import numpy as np

import pigs
from pigs.analysis import binning_analysis

B = 1.0
ALPHA = 2.0  # coupling alpha cos(theta1) cos(theta2)
FIELD = 2.0  # u
A_WF = 0.8  # trial exponent a
BETA = 8.0
N_SLICES = 129  # tau = 1/16
L_MAX = 30  # single-rotor basis size of the exact reference
SEED = 2026


def exact_energy(b: float, alpha: float, u: float, l_max: int) -> float:
    """Ground-state energy in the product basis ``Y_{l1,0} Y_{l2,0}``, ``l <= l_max``."""
    l = np.arange(l_max + 1)
    off = (l[:-1] + 1) / np.sqrt((2 * l[:-1] + 1) * (2 * l[:-1] + 3))
    cos = np.diag(off, 1) + np.diag(off, -1)  # <l'| cos(theta) |l>
    eye = np.eye(l_max + 1)
    h = np.kron(np.diag(b * l * (l + 1.0)), eye) + np.kron(eye, np.diag(b * l * (l + 1.0)))
    h += alpha * np.kron(cos, cos) - u * (np.kron(cos, eye) + np.kron(eye, cos))
    return float(np.linalg.eigvalsh(h)[0])


def error(series: np.ndarray) -> float:
    """Statistical error of the mean of a correlated series (plateau of the binning)."""
    return float(binning_analysis(series)[1].max())


def main(quick: bool) -> None:
    n_blocks, sweeps, n_burn = (100, 50, 300) if quick else (1000, 100, 1000)

    s = np.zeros((2, 2, 3, 3))  # S[i, j] couples u_i to u_j; S[j, i] = S[i, j].T
    s[0, 1, 2, 2] = s[1, 0, 2, 2] = ALPHA
    sim = pigs.Simulation(
        pigs.System(n_particles=2, rotation=pigs.LinearRotor(B=B)),
        potential=pigs.CouplingTensor(s) + pigs.ExternalField(strength=FIELD),
        trial=pigs.FieldAlignedRotorTrial(a=A_WF),
        grid=pigs.TimeGrid(beta=BETA, n_slices=N_SLICES),
        observables=[pigs.MixedEnergy(), pigs.Polarization()],
        rng=pigs.default_rng(SEED),
    )
    sim.equilibrate(n_burn, tune=True)
    blocks = list(sim.run(n_blocks, sweeps))

    energy = np.array([b.means["energy"][2] for b in blocks]) * 2  # per rotor -> total
    pol = np.array([b.means["polarization"] for b in blocks])
    exact = exact_energy(B, ALPHA, FIELD, L_MAX)
    err = error(energy)
    print(f"E (mixed estimator) = {energy.mean():.4f} +- {err:.4f}")
    print(f"E (exact)           = {exact:.4f}   z = {(energy.mean() - exact) / err:+.2f}")
    print(f"mean polarization per rotor = {pol.mean(axis=0).round(3)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="short run (about 30 s)")
    main(parser.parse_args().quick)
