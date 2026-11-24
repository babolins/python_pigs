# Benchmarks

Informational measurements requested by IMPLEMENTATION_PLAN.md. Each entry says where its
script lives. The host is a shared Apple/aarch64 dev container whose speed drifts by up to
2x between sessions, so compare ratios measured in one run, not absolute times.

## Bisection efficiency (step 7.2), 2026-11-23

`uv run python validation/phase7/bisection_efficiency.py`: default bisection (L = 3,
scale 1), M = 17, one sample per attempt. τ_int is in *attempts* (any segment), so it is not
directly comparable with step 7.1's "0.6 end moves".

| System | Acceptance | End-bead τ_int (attempts) | Acceptance by stage 0/1/2/3 |
|---|---|---|---|
| 1D oscillator, β = 2, τ = 0.125, exact trial | 0.80 | 18.5 | 0.65 / 0.93 / 0.96 / 0.98 |
| Rotor in a field, B = 1, E = 2, a = 1, Bτ = 0.125 | 0.52 | 47.4 | 0.45 / 0.78 / 0.84 / 0.90 |

Stage 0 runs in 2 / (M − 2^L) ≈ 22% of the attempts.

**Scale below 1.** A prototype of the documented algorithm (`/tmp`, not kept) sampled the
exact oscillator distribution at every scale, but at scale < 1 with L ≥ 2 it mixes
pathologically: each bridge stage is an independence proposal given its neighbours, and one
narrower than its target is not geometrically ergodic (chains get stuck in the tails; one
of four replicas at scale 0.6 gave a slice variance of 1.19 against an exact 0.58). Scales
≥ 1 behave well.

## Bisection against hand-written C (step 7.5), 2026-11-23

`validation/phase7/perf/` (README there has the setup and the diagnostic variants).
Translation bisection, L = 3, M = 33, d = 3, primitive action, pair term
`2 exp(-r²/0.5)` with cutoff 1.5 (plus `HarmonicTrap(1)` under open boundaries).

| N | Boundary | pigs ns/move | C ns/move | Ratio |
|---|---|---:|---:|---:|
| 8 | open | 3696 | 540 | 6.9 |
| 8 | periodic | 1944 | 730 | 2.7 |
| 64 | open | 9507 | 965 | 9.9 |
| 64 | periodic | 3805 | 1324 | 2.9 |

Acceptance agrees stage by stage. **Finding** (above the 1.5x threshold): the main cost is
calls between compiled closures that LLVM does not inline (each pays atomic reference
counting on every array argument), worst for the composed open-boundary potential
(`HarmonicTrap + Potential`: tuple params, per-pair wrapper). Forcing
`inline="always"` on every `@njit` brings the ratio to 1.4–2.0x. Allocations and the RNG
are ruled out.

### After step 7.6 (same session as the "before" column, interleaved runs)

| N | Boundary | before ns | pigs ns | C ns | Ratio before | Ratio after |
|---|---|---:|---:|---:|---:|---:|
| 8 | open | 1953 | 455 | 259 | 7.5 | 1.75 |
| 8 | periodic | 997 | 575 | 375 | 2.7 | 1.53 |
| 64 | open | 4989 | 817 | 504 | 9.9 | 1.62 |
| 64 | periodic | 1946 | 975 | 687 | 2.8 | 1.42 |

(The ns in the step 7.5 table were measured on a slower host session; use ratios.)
Changes, each measured by the driver (ratios N = 8 open / 8 per / 64 open / 64 per):

1. Hoist the `params` selection out of the pair loop (`Potential.pair_split` +
   `pair_params`; the old per-pair `select(params)` and tuple indexing did atomic
   incref/decref of the params arrays on every pair): 7.6/2.7/10.0/2.9 (+ `inline` on
   `particle_energy`/`delta` and the potential wrappers) -> 2.4/1.7/2.3/1.7.
   `delta` at N = 64: open 718 -> 190 ns, periodic 425 -> 183 ns (C: 82 ns).
2. `displacement` loops to the compile-time `ndim` (unrolls): N = 64 open 2.3 -> 1.8, periodic 1.7 -> 1.5.
3. `inline="always"` on `particle_energy`, `delta`, `commit`: N = 8 open 4.5 -> 2.4 (periodic unchanged).
4. `inline="always"` on the translation DOF's `sample_bridge`, `log_bridge_density`,
   `log_link`: 2.5/1.8/1.9/1.6 -> 1.75/1.5/1.6/1.4.
Tried and dropped (no measurable effect): inline on the potential term wrappers and
selectors, on `displacement`/`min_image`, on `log_ratio_coarse/full`, on the bisection
helper closures, on `sample_near`/`log_near_density`; hoisting the one-body selection.
Compile time did not grow (first call: SingleBead 2.6 -> 2.2 s, Bisection 3.4 -> 3.2 s,
Bisection rotation 4.2 -> 3.6 s; test_single_bead + test_bisection 38 s -> 35 s).
Remaining gap: the same move with a hand-written `CustomPotential` (d = 3) is 1.4 / 1.15
of C, so the library path's `work`-vector displacement and double r^2 (cutoff test, then
the user function) cost the rest; the trial kernels still select `params` per pair.

## Compile time of move kernels, 2026-11-23

First call of a fresh kernel on the 3-particle translation + rotation system (trap +
dipole-dipole, Gaussian × field trial, primitive action, M = 9): SingleBead 1.0 s,
RigidMove 1.0 s, Bisection (L = 2) 3.4 s (translation) and 3.9 s (rotation).
