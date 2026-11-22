"""Two numerical checks from the Phase 2 review.

1. The legacy 6th-order block weight (``gfn_pot_6th``) against the factored form
   ln w = -tau a + ln(64/45 - 4/9 e^{-tau (b - a)} + 1/45 e^{-tau (c - a)}), for growing
   slice energies (LEGACY_REVIEW N7, IMPLEMENTATION_PLAN step 5.2).
2. The linear-interpolation error of the rotor table (2000 bins) at typical link angles;
   judged small enough not to act on.
"""

import warnings

import numpy as np

from pigs.dof.rotor_propagator import RotorPropagatorTable, log_density


def legacy_weight(v: np.ndarray, tau: float) -> float:
    a = (v[0] + v[4]) / 2 + v[1] + v[2] + v[3]
    b = v[0] + 2 * v[2] + v[4]
    c = 2 * (v[0] + v[4])
    return 64 / 45 * np.exp(-tau * a) - 4 / 9 * np.exp(-tau * b) + 1 / 45 * np.exp(-tau * c)


def factored_log_weight(v: np.ndarray, tau: float) -> float:
    a = (v[0] + v[4]) / 2 + v[1] + v[2] + v[3]
    b = v[0] + 2 * v[2] + v[4]
    c = 2 * (v[0] + v[4])
    return -tau * a + np.log(
        64 / 45 - 4 / 9 * np.exp(-tau * (b - a)) + 1 / 45 * np.exp(-tau * (c - a))
    )


def main() -> None:
    rng = np.random.default_rng(0)
    tau = 0.01
    print("Extrapolated block weight, log ratio new/old:")
    for energy in (-1e3, -2e4, 2e4):
        old = energy + rng.normal(0, 1, 5)
        new = old + rng.normal(0, 0.1, 5)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            legacy = np.log(legacy_weight(new, tau) / legacy_weight(old, tau))
        factored = factored_log_weight(new, tau) - factored_log_weight(old, tau)
        print(f"  slice energy {energy:8.0f}: legacy {legacy: .6f}   factored {factored: .6f}")
    print("Rotor table (2000 bins), interpolation error of ln rho at typical link angles:")
    for s in (1e-4, 1e-3, 1e-2):
        lookup = RotorPropagatorTable(1.0, [s]).build_lookup()
        angle = np.sqrt(4 * s) * np.sqrt(-np.log(rng.random(2000)))
        c = np.cos(angle)
        error = np.abs(np.array([lookup(x, 0) for x in c]) - log_density(c, s))
        print(f"  B tau = {s:g}: mean {error.mean():.1e}, max {error.max():.1e}")


if __name__ == "__main__":
    main()
