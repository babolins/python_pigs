# Phase 2 review measurements

Scripts behind the findings of the Phase 2 review (LEGACY_REVIEW N6, N7, P7, P8 and the
kernel-allocation fix). They are measurements, not tests: run them to reproduce or update
the numbers below. Each takes a few seconds to a minute.

```bash
uv run python validation/phase2_review/<script>.py
```

| Script | Measures | Result (2026-11-22) |
|---|---|---|
| `lattice_sums.py` | Legacy truncated dipolar lattice sums against the converged sum (N6) | Tensor too weak by 0.66% (N = 12) and 0.33% (N = 48); converged $\sum'r^{-3}=11.034176$ |
| `numerics_checks.py` | Legacy 6th-order block weight against the factored form (N7); rotor table interpolation error | Legacy NaN at slice energies of ±2×10⁴ (τ = 0.01); table error 1e−4 in ln ρ at Bτ = 1e−4, 1e−6 at 1e−2 (not acted on) |
| `proposal_efficiency.py` | Rotor bridge proposal shape (P7); path-end move (P8) | Bridge free-part acceptance 0.57 → 0.98 at Bt = 0.1; end-bead autocorrelation time 5.2 → 0.6 moves |
| `rotor_end_move.py` | Rotor path-end move from the neighbour, with the `pigs` kernels | Free-part acceptance 0.98 at Bt = 0.125, 0.86 at Bt = 1 |
| `kernel_timing.py` | Per-call kernel cost and DOF compile time | Translation `log_link` 1.4 ns (29 ns before the allocation fix); rotor `sample_near` ~95 ns (144 ns before); compile 0.7–1.5 s per DOF bundle |

Timings depend on the machine (these are from the dev container);
the ratios are what matter.
