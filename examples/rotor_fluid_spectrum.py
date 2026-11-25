"""Excitation spectrum of a fluid of linear rotors in a periodic box.

``N`` linear rotors move in a cubic periodic box of side ``L`` with no external field,

``H = sum_i [-lam nabla_i^2 + B L_i^2] + sum_{i<j} exp(-r_ij^2 / s^2) [eps - J P_2(u_i.u_j)]``,

with ``lam = hbar^2 / 2m`` and ``B`` the rotational constant. The pair term is a soft
repulsive core (``eps``) plus a short-range anisotropic coupling ``-J P_2(u_i.u_j)`` that
favours parallel or antiparallel dipoles. ``J`` is chosen well below the isotropic-nematic
transition, so the fluid is orientationally isotropic. Both terms are cut off at ``L / 2``.

The example measures the rotational pair correlations ``g_{l1 l2 l}(r)``
(``RotationalPairCorrelation``; ``g_000`` is the ordinary ``g(r)``) and the rotational
structure factor ``S_ab(k)`` (``RotationalStructureFactor``), a Hermitian matrix in the
harmonic indices ``a = (l, m)`` for every ``k`` shell of the box. From ``S`` it computes
the Bijl-Feynman spectrum with ``pigs.analysis.feynman_spectrum``: for each shell, the
eigenvalues of ``F x = E S x`` with ``F = diag(lam k^2 + B l(l+1)) / (4 pi)``. These
energies are variational upper bounds for the lowest excitations of the fluid with the
given wave number ``k`` and angular character ``l`` (``l = 0`` is the density
mode, the phonon; ``l > 0`` mix a rotation with a density wave). They are exact for an
ideal gas, where ``S`` is the identity and ``E = lam k^2 + B l(l+1)``. Interactions shift
them: the repulsive core lifts the density mode (``E = lam k^2 / S(k)`` with ``S(k) < 1``)
and the coupling lowers the ``l = 2`` levels. Levels with different ``m`` are listed
together, sorted, so each shell has ``(l_max + 1)^2 = 9`` values.

Assumptions: the formula for ``F`` needs a uniform single-particle orientation
distribution, so the example checks that the polarisation vanishes and that the nematic
order parameter (largest eigenvalue of ``<(3 u u^T - 1) / 2>``) is at its ideal-gas level;
and ``S`` must be positive definite, which needs block means over many configurations.
The mean of the matrix is exact in the limit of long runs; the error bars are jackknife
errors over groups of blocks.

There is no exact reference. The time step ``tau = 1/8`` and ``beta = 5`` are moderate
choices, and the move schedule uses two bisection levels to keep the bridges narrower
than a quarter of the box.

Run with ``uv run python examples/rotor_fluid_spectrum.py [--quick]``.
"""

import argparse

import numpy as np
from numba import njit

import pigs
import pigs.moves
import pigs.testing
from pigs.analysis import binning_analysis, feynman_spectrum

N = 32
L = 5.0  # density 0.256
LAM = 0.5
B = 1.0
EPS = 3.0  # core height
SIGMA = 0.9  # range of the core and the coupling, V ~ exp(-r^2 / sigma^2)
J = 1.5  # anisotropic coupling -J P_2(u_i.u_j)
CUTOFF = L / 2
BETA = 5.0
N_SLICES = 41  # tau = 1/8
L_MAX = 2
N_SHELLS = 3
N_BINS = 18
N_GROUPS = 10  # jackknife groups
SEED = 2026


@njit
def dot(a, b):
    s = 0.0
    for k in range(a.shape[0]):
        s += a[k] * b[k]
    return s


@njit
def core_and_coupling(dr, ui, uj, i, j, si, sj, params):
    """``exp(-r^2/s^2) [eps - J P_2(u_i.u_j)]``; ``params = [eps, J, s]``."""
    c = dot(ui, uj)
    return np.exp(-dot(dr, dr) / (params[2] * params[2])) * (
        params[0] - params[1] * 0.5 * (3.0 * c * c - 1.0)
    )


class Nematic(pigs.ObservableBase):
    """Nematic order parameter: the largest eigenvalue of ``<(3 u u^T - 1) / 2>``."""

    name = "nematic"
    shape = ()

    def measure(self, view: pigs.PathView) -> np.ndarray:
        _, u = view.center()
        q = 1.5 * (u.T @ u) / u.shape[0] - 0.5 * np.eye(3)
        return np.array(np.linalg.eigvalsh(q)[-1])


def ideal_nematic(n: int, n_samples: int = 2000) -> float:
    """Mean ``Nematic`` value of ``n`` independent random orientations (finite-size level)."""
    rng = np.random.default_rng(0)
    u = rng.normal(size=(n_samples, n, 3))
    u /= np.linalg.norm(u, axis=2, keepdims=True)
    q = 1.5 * np.einsum("sni,snj->sij", u, u) / n - 0.5 * np.eye(3)
    return float(np.linalg.eigvalsh(q)[:, -1].mean())


def error(series: np.ndarray) -> float:
    """Statistical error of the mean of a correlated series (plateau of the binning)."""
    return float(binning_analysis(series)[1].max())


def spectrum(s_blocks: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Feynman spectrum of the mean of ``s_blocks`` (``(n_blocks, 2, n_shells, n_h, n_h)``)."""
    m = s_blocks.mean(axis=0)
    return feynman_spectrum(m[0] + 1j * m[1], k, LAM, B)


def jackknife(s_blocks: np.ndarray, k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Spectrum and its jackknife error, leaving out one of ``N_GROUPS`` groups of blocks."""
    groups = np.array_split(np.arange(len(s_blocks)), N_GROUPS)
    leave_out = np.array([spectrum(np.delete(s_blocks, g, axis=0), k) for g in groups])
    err = np.sqrt(
        (N_GROUPS - 1) / N_GROUPS * ((leave_out - leave_out.mean(axis=0)) ** 2).sum(axis=0)
    )
    return spectrum(s_blocks, k), err


def main(quick: bool) -> None:
    n_blocks, sweeps, n_burn = (100, 50, 100) if quick else (300, 100, 500)

    system = pigs.System(
        n_particles=N,
        translation=pigs.Translation(ndim=3, lam=LAM, boundary=pigs.PeriodicBox(L)),
        rotation=pigs.LinearRotor(B=B),
    )
    potential = pigs.Potential(
        pair=core_and_coupling, params=np.array([EPS, J, SIGMA]), cutoff=CUTOFF
    )
    pigs.testing.check_potential(potential, system, pigs.default_rng(SEED))

    g_rot = pigs.RotationalPairCorrelation(CUTOFF, N_BINS, l_max=L_MAX)
    s_k = pigs.RotationalStructureFactor(N_SHELLS, l_max=L_MAX)
    sim = pigs.Simulation(
        system,
        potential=potential,
        trial=pigs.ConstantTrial(),
        grid=pigs.TimeGrid(beta=BETA, n_slices=N_SLICES),
        observables=[pigs.MixedEnergy(), g_rot, s_k, pigs.Polarization(), Nematic()],
        moves=pigs.moves.MoveSchedule(
            [
                (pigs.moves.Bisection("translation", levels=2), 1.0),
                (pigs.moves.RigidMove("translation"), 3 / (9 * N_SLICES)),
                (pigs.moves.Bisection("rotation", levels=2), 1.0),
            ]
        ),
        rng=pigs.default_rng(SEED),
    )
    sim.equilibrate(n_burn, tune=True)
    blocks = list(sim.run(n_blocks, sweeps))

    energy = np.array([b.means["energy"][2] for b in blocks]) * N
    pol = np.array([np.linalg.norm(b.means["polarization"]) for b in blocks])
    nem = np.array([b.means["nematic"] for b in blocks])
    print(f"N = {N}, L = {L}, density = {N / L**3:.3f}, beta = {BETA}")
    print(f"E (mixed estimator) = {energy.mean():.3f} +- {error(energy):.3f}")
    print(f"|polarisation| per rotor = {pol.mean():.3f}  (1/sqrt(N) = {N**-0.5:.3f} for noise)")
    print(
        f"nematic order = {nem.mean():.3f} +- {error(nem):.3f}"
        f"  (ideal gas of {N} rotors: {ideal_nematic(N):.3f})"
    )

    g = np.array([b.means["g_rot"] for b in blocks])  # (blocks, 2, channels, bins)
    centres = 0.5 * (g_rot.bin_edges[1:] + g_rot.bin_edges[:-1])
    c220 = g_rot.channels.index((2, 2, 0))
    print(f"\n{'r':>5} {'g(r) = g_000':>18} {'g_220 (real part)':>20}")
    for i in range(1, N_BINS, 2):
        print(
            f"{centres[i]:5.2f} {g[:, 0, 0, i].mean():9.3f} +- {error(g[:, 0, 0, i]):.3f}"
            f" {g[:, 0, c220, i].mean():10.3f} +- {error(g[:, 0, c220, i]):.3f}"
        )

    s_blocks = np.array([b.means["s_k_rot"] for b in blocks])
    energies, errors = jackknife(s_blocks, s_k.k)
    print("\nBijl-Feynman spectrum, sorted per shell (free: lam k^2 + B l(l+1)):")
    l = np.repeat(np.arange(L_MAX + 1), 2 * np.arange(L_MAX + 1) + 1)
    for k, e, de in zip(s_k.k, energies, errors, strict=True):
        free = np.sort(LAM * k * k + B * l * (l + 1))
        print(f"k = {k:.3f}")
        print("  E    = " + " ".join(f"{x:6.3f}" for x in e))
        print("  +-   = " + " ".join(f"{x:6.3f}" for x in de))
        print("  free = " + " ".join(f"{x:6.3f}" for x in free))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="short run (about 30 s)")
    main(parser.parse_args().quick)
