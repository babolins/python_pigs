"""Ground state of a linear rotor in a field, V = -u cos(theta).

Shows the intended API: a user-written potential and trial wavefunction, a user-chosen
RNG, and user-side I/O (np.savez here; any format works). This will not run until the
library is implemented.
"""

import numpy as np
from numba import njit

import pigs

FIELD = 2.0  # u, in units of B
A_WF = 1.0  # trial-function exponent


@njit
def field_coupling(x, u, p, species_p, params):
    return -params[0] * u[2]


@njit
def log_ratio(x_end, u_end, p, xp, up, params):
    return params[0] * (up[2] - u_end[p, 2])


@njit
def kinetic_local(x_end, u_end, lam, B, params):
    a = params[0]
    total = 0.0
    for i in range(u_end.shape[0]):
        c = u_end[i, 2]
        total += B[i] * a * (2.0 * c - a * (1.0 - c * c))
    return total


def main(seed: int = 1, replica: int = 0) -> None:
    system = pigs.System(n_particles=1, rotation=pigs.LinearRotor(B=1.0))
    sim = pigs.Simulation(
        system,
        potential=pigs.Potential(one_body=field_coupling, params=np.array([FIELD])),
        trial=pigs.TrialWavefunction(log_ratio, kinetic_local, params=np.array([A_WF])),
        grid=pigs.TimeGrid(beta=8.0, n_slices=257),
        action=pigs.ExtrapolatedAction(),
        observables=[pigs.MixedEnergy(), pigs.OrientationHistogram(n_bins=50)],
        rng=pigs.default_rng(seed, replica=replica),
        initial=(np.zeros((1, 0)), np.array([[0.0, 0.0, 1.0]])),
    )
    sim.equilibrate(1000, tune=True)

    blocks = list(sim.run(n_blocks=200, sweeps_per_block=50))
    energies = np.array([b.means["energy"] for b in blocks])
    np.savez(f"single_dipole_{replica}.npz", energy=energies, state=sim.get_state())


if __name__ == "__main__":
    main()
