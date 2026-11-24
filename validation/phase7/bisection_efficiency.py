"""Efficiency of the default bisection (L = 3, scale 1; IMPLEMENTATION_PLAN step 7.2).

For a 1D harmonic oscillator and for a rotor in a field, one Bisection-only chain each
(M = 17), measuring the integrated autocorrelation time of the end bead per attempt
(tau_int = 1/2 + sum of the autocorrelation function, in attempts; compare step 7.1's
0.6 moves for the stage-0 proposal alone and a free-part rotor acceptance of 0.98 at
B t = 0.125) and the acceptance at each stage (stage 0 over the attempts that ran it,
stage l over the attempts that reached it).

    uv run python validation/phase7/bisection_efficiency.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))

import pigs
from helpers.harness import move_sampler, move_setup  # pyright: ignore[reportMissingImports]  # tests/ is put on sys.path above
from pigs.moves.base import ACCEPTS, ATTEMPTS, NEGATIVE_WEIGHTS, STAGES

LEVELS_USED = 3
N_SLICES = 17
N_BURN = 20_000
N_SAMPLES = 400_000


def integrated_autocorrelation_time(x: np.ndarray) -> float:
    """``1/2 + sum_k rho_k`` with Sokal's automatic window (first ``k > 6 tau``)."""
    d = x - x.mean()
    n = d.size
    f = np.fft.rfft(d, 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    acf /= acf[0]
    tau = np.cumsum(acf) - 0.5
    window = np.arange(n) >= 6 * tau
    k = int(np.argmax(window)) if window.any() else n - 1
    return float(tau[k])


def stage_acceptances(counts: np.ndarray, n_stages: int) -> list[tuple[int, int, float]]:
    out = []
    for stage in range(n_stages):
        attempts = int(counts[STAGES + stage])
        accepts = int(counts[STAGES + n_stages + stage])
        out.append((stage, attempts, accepts / attempts if attempts else float("nan")))
    return out


def measure(name: str, setup, bead, seed: int) -> None:
    run = move_sampler(setup)
    rng = np.random.Generator(np.random.PCG64DXSM(seed))
    run(rng, 1.0, N_BURN, 1)
    setup.counts[:] = 0
    series = run(rng, 1.0, N_SAMPLES, 1)  # one attempt per sample
    counts = setup.counts
    end = bead(series)
    tau = integrated_autocorrelation_time(end)
    print(f"{name}")
    print(
        f"  attempts {counts[ATTEMPTS]}, accepted {counts[ACCEPTS] / counts[ATTEMPTS]:.3f}, "
        f"negative weights {counts[NEGATIVE_WEIGHTS]}"
    )
    print(f"  end-bead integrated autocorrelation time: {tau:.2f} attempts")
    for stage, attempts, rate in stage_acceptances(counts, LEVELS_USED + 1):
        print(f"  stage {stage}: {attempts} attempts, acceptance {rate:.3f}")


def main() -> None:
    oscillator = move_setup(
        pigs.System(1, translation=pigs.Translation(1, 0.5)),
        pigs.TimeGrid(2.0, N_SLICES),
        pigs.HarmonicTrap(1.0),
        pigs.GaussianTrial(0.5),
        pigs.PrimitiveAction(),
        pigs.Bisection("translation", levels=LEVELS_USED),
        initial=(np.zeros((1, 1)), np.zeros((1, 0))),
    )
    measure(
        "1D oscillator (beta = 2, tau = 0.125, exact trial), end bead x_0",
        oscillator,
        lambda s: s[:, 0, 0, 0],
        seed=1,
    )

    rotor = move_setup(
        pigs.System(1, rotation=pigs.LinearRotor(1.0)),
        pigs.TimeGrid(2.0, N_SLICES),  # B tau = 0.125
        pigs.ExternalField(2.0),
        pigs.FieldAlignedRotorTrial(1.0),
        pigs.PrimitiveAction(),
        pigs.Bisection("rotation", levels=LEVELS_USED),
        initial=(np.zeros((1, 0)), np.array([[0.0, 0.0, 1.0]])),
    )
    measure(
        "Rotor in a field (B = 1, E = 2, a = 1, B tau = 0.125), end bead z_0 = u_0 . z",
        rotor,
        lambda s: s[:, 0, 0, 2],
        seed=2,
    )


if __name__ == "__main__":
    main()
