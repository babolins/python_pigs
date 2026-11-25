"""Ground state of a single linear rotor in a field.

Hamiltonian ``H = B L^2 - u cos(theta)`` with ``B = hbar^2 / 2I = 1`` and field strength
``u = 2`` (energies in units of ``B``). The trial wavefunction is
``Psi_T = exp(a cos(theta))``.

Shows the built-in ``ExternalField`` and ``FieldAlignedRotorTrial``, the
``MixedEnergy``, ``OrientationHistogram`` and ``Polarization`` observables, error bars
from ``pigs.analysis.binning_analysis``, a comparison with exact diagonalisation in a
truncated ``l`` basis, and a checkpoint with ``get_state`` / ``set_state``.

Run with ``uv run python examples/single_dipole.py [--quick]``.
"""

import argparse

import numpy as np

import pigs
from pigs.analysis import binning_analysis

B = 1.0  # rotational constant
FIELD = 2.0  # u
A_WF = 1.0  # trial exponent a
BETA = 8.0
N_SLICES = 129  # tau = beta / (M - 1) = 1/16
L_MAX = 40  # basis size of the exact reference
SEED = 2026


def exact_energy(b: float, u: float, l_max: int) -> float:
    """Lowest eigenvalue of ``b l(l+1) - u cos(theta)`` in the ``m = 0`` sector.

    In the basis ``Y_l0``, ``<l+1| cos(theta) |l> = (l + 1) / sqrt((2l + 1)(2l + 3))``.
    """
    l = np.arange(l_max + 1)
    off = (l[:-1] + 1) / np.sqrt((2 * l[:-1] + 1) * (2 * l[:-1] + 3))
    h = np.diag(b * l * (l + 1.0)) - u * (np.diag(off, 1) + np.diag(off, -1))
    return float(np.linalg.eigvalsh(h)[0])


def error(series: np.ndarray) -> float:
    """Statistical error of the mean of a correlated series (plateau of the binning)."""
    return float(binning_analysis(series)[1].max())


def main(quick: bool) -> None:
    n_blocks, sweeps, n_burn = (100, 100, 300) if quick else (400, 200, 1000)

    histogram = pigs.OrientationHistogram(n_bins=20)
    sim = pigs.Simulation(
        pigs.System(n_particles=1, rotation=pigs.LinearRotor(B=B)),
        potential=pigs.ExternalField(strength=FIELD),  # V = -u cos(theta)
        trial=pigs.FieldAlignedRotorTrial(a=A_WF),
        grid=pigs.TimeGrid(beta=BETA, n_slices=N_SLICES),
        observables=[pigs.MixedEnergy(), histogram, pigs.Polarization()],
        rng=pigs.default_rng(SEED),
    )
    sim.equilibrate(n_burn, tune=True)

    # Run half the blocks, checkpoint, run the rest. Restoring the checkpoint into the same
    # simulation makes it repeat the second half exactly.
    first = list(sim.run(n_blocks // 2, sweeps))
    checkpoint = sim.get_state()
    second = list(sim.run(n_blocks - n_blocks // 2, sweeps))
    sim.set_state(checkpoint)
    replay = list(sim.run(n_blocks - n_blocks // 2, sweeps))
    assert all(
        np.array_equal(a.means["energy"], b.means["energy"])
        for a, b in zip(second, replay, strict=True)
    )

    blocks = first + second
    energy = np.array([b.means["energy"][2] for b in blocks])  # (V_c, T, E): take E
    hist = np.mean([b.means["cos_theta"] for b in blocks], axis=0)
    pol = np.array([b.means["polarization"] for b in blocks])

    exact = exact_energy(B, FIELD, L_MAX)
    err = error(energy)
    print(f"E (mixed estimator) = {energy.mean():.5f} +- {err:.5f}")
    print(f"E (exact)           = {exact:.5f}   z = {(energy.mean() - exact) / err:+.2f}")
    centres = (histogram.bin_edges[:-1] + histogram.bin_edges[1:]) / 2
    print(f"<cos(theta)> from the histogram = {np.sum(hist * centres) * 2 / hist.size:.3f}")
    print(f"polarization = {pol.mean(axis=0).round(3)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="short run (about 30 s)")
    main(parser.parse_args().quick)
