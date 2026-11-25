"""Dipolar rotors pinned on a periodic one-dimensional chain, with a closed-form image sum.

``N`` rotors sit on a ring of length ``L = N`` (spacing 1) along ``x`` and interact through
the dipole-dipole energy ``C_dd / (4 pi) (u_i.u_j - 3 u_ix u_jx) / r^3``, summed over all
periodic images of the chain, with a field along ``z`` (perpendicular to the chain):

``H = sum_i [B L_i^2 - u cos(theta_i)] + sum_{i<j} u_i^T S_ij u_j``  (energies in units of ``B``).

All separations lie along ``x``, so the interaction tensor is ``diag(-2, 1, 1) / r^3`` and
the sum over images of a pair at distance ``d`` (``0 < d < L``) is

``sum_n |d + n L|^-3 = [zeta(3, d/L) + zeta(3, 1 - d/L)] / L^3``

with the Hurwitz zeta function ``zeta(s, q) = sum_{k >= 0} (k + q)^-s``. A rotor interacts
with its own images through ``2 zeta(3) / L^3`` (counted once, hence the factor 1/2 in
``S_ii``). The example builds the tensor ``S`` of a ``CouplingTensor`` by hand from this
formula (rotor-only ``System``) and checks it against a direct truncated sum for one pair.

``pigs.potentials.dipolar_coupling_tensor`` does the same for 2D and 3D lattices by Ewald
summation. A chain's image sum converges absolutely (the terms fall as ``n^-3``), so no
Ewald splitting is needed and the closed form is exact.

Run with ``uv run python examples/dipolar_chain.py [--quick]``.
"""

import argparse

import numpy as np
from scipy.special import zeta

import pigs
from pigs.analysis import binning_analysis

N = 8  # rotors; the chain length is L = N (spacing 1)
B = 1.0
C_DD = 12.0
FIELD = 3.0  # u
A_WF = 1.5  # trial exponent a
BETA = 4.0
N_SLICES = 33  # tau = 1/8
N_IMAGES = 1000  # images on each side in the direct-sum check
SEED = 2026


def image_sum(d: float, length: float) -> float:
    """``sum_n |d + n L|^-3`` over all integers ``n``, for ``0 < d < L``."""
    q = d / length
    return float((zeta(3, q) + zeta(3, 1.0 - q)) / length**3)


def chain_tensor(n: int, length: float, strength: float) -> np.ndarray:
    """The ``(N, N, 3, 3)`` tensor ``S`` of a ``CouplingTensor`` for ``n`` rotors."""
    t = np.diag([-2.0, 1.0, 1.0])
    s = np.zeros((n, n, 3, 3))
    for i in range(n):
        for j in range(n):
            if i == j:  # half the sum over the rotor's own images
                s[i, j] = 0.5 * strength / (4.0 * np.pi) * 2.0 * zeta(3) / length**3 * t
            else:
                d = ((i - j) % n) * length / n
                s[i, j] = strength / (4.0 * np.pi) * image_sum(d, length) * t
    return s


def error(series: np.ndarray) -> float:
    """Statistical error of the mean of a correlated series (plateau of the binning)."""
    return float(binning_analysis(series)[1].max())


def main(quick: bool) -> None:
    n_blocks, sweeps, n_burn = (100, 50, 300) if quick else (1000, 100, 1000)

    length = float(N)
    n = np.arange(-N_IMAGES, N_IMAGES + 1)
    direct = float(np.sum(1.0 / np.abs(1.0 + n * length) ** 3))  # a pair at d = 1
    print(
        f"image sum for d = 1, L = {N}: closed form {image_sum(1.0, length):.10f}, "
        f"direct sum over {2 * N_IMAGES + 1} images {direct:.10f}"
    )

    sim = pigs.Simulation(
        pigs.System(n_particles=N, rotation=pigs.LinearRotor(B=B)),
        potential=pigs.CouplingTensor(chain_tensor(N, length, C_DD))
        + pigs.ExternalField(strength=FIELD),
        trial=pigs.FieldAlignedRotorTrial(a=A_WF),
        grid=pigs.TimeGrid(beta=BETA, n_slices=N_SLICES),
        observables=[pigs.MixedEnergy(), pigs.Polarization()],
        rng=pigs.default_rng(SEED),
        initial=(np.zeros((N, 0)), np.tile([0.0, 0.0, 1.0], (N, 1))),
    )
    sim.equilibrate(n_burn, tune=True)
    blocks = list(sim.run(n_blocks, sweeps))

    energy = np.array([b.means["energy"][2] for b in blocks])  # per rotor
    pol = np.array([b.means["polarization"] for b in blocks])
    print(f"E per rotor (mixed estimator) = {energy.mean():.4f} +- {error(energy):.4f}")
    for k, name in enumerate("xyz"):
        print(f"<P_{name}> = {pol[:, k].mean():+.4f} +- {error(pol[:, k]):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="short run (about 30 s)")
    main(parser.parse_args().quick)
