# pigs Bisection against hand-written C

Is the compiled `pigs` translation `Bisection` (L = 3, primitive action, `ConstantTrial`,
"particle" energy cache) as fast as hand-written ahead-of-time code? `bisect.c` is the same
move written by hand, following the `Bisection` docstring step by step, with the potential
inlined. `driver.py` times both from the same equilibrated path.

    uv run python benchmarks/numba_vs_c/driver.py                # table below
    uv run python benchmarks/numba_vs_c/driver.py --variants     # diagnostic variants
    uv run python benchmarks/numba_vs_c/driver.py --inline       # every pigs @njit inlined

## Setup

- d = 3, M = 33 (so 25 possible segment starts), beta = 4 (tau = 0.125), lam = 0.5, L = 3.
- Pair term `2 exp(-r^2 / 0.5)` with cutoff 1.5 (`pigs.Potential(pair=..., cutoff=1.5)`).
  Open boundary: plus `pigs.HarmonicTrap(1)`, composed with `+` as a user would. Periodic:
  cubic box 3 (N = 8) or 6 (N = 64), the same density 8/27, minimum image.
- Acceptance is moderate (0.4-0.8 per stage) and the C path agrees with pigs at every
  stage (table). The C cache (`e_particle`, `v_slice`) stays consistent with a full
  recomputation (drift <= 1e-11, printed by the driver).
- C: gcc -O3 -march=native, one `.so` per boundary (compile-time d = 3, `-DPERIODIC`), called
  through ctypes for 10^5 moves per call; RNG xoshiro256** + Marsaglia polar. pigs: the
  harness's `move_setup` kernel in an `@njit` loop (numpy `PCG64DXSM`). Both start from the
  same equilibrated pigs path (400 N M moves), warm up, and are timed interleaved, best of 7.
- The machine is shared and its speed drifts: the same code ran 2x faster in an earlier
  session. Ratios from one interleaved run are stable to a few percent; absolute ns are not.
  (Apple/aarch64 host.)

## Results (ns per attempted move, best of 7, one interleaved run)

| N  | bc       | pigs | C    | ratio | acceptance by stage 0/1/2/3, pigs | C |
|----|----------|-----:|-----:|------:|-----------------------------------|---|
| 8  | open     | 3696 |  540 |  6.9 | 0.57/0.69/0.73/0.82 | 0.57/0.69/0.73/0.83 |
| 8  | periodic | 1944 |  730 |  2.7 | 0.43/0.39/0.37/0.54 | 0.45/0.39/0.37/0.54 |
| 64 | open     | 9507 |  965 |  9.9 | 0.68/0.50/0.53/0.67 | 0.68/0.50/0.53/0.66 |
| 64 | periodic | 3805 | 1324 |  2.9 | 0.39/0.45/0.43/0.56 | 0.42/0.45/0.43/0.56 |

Stage 0 runs in 8 % of the attempts, so its acceptance is the noisiest.

The gap is far above the 1.5x threshold: a finding.

## What causes it

Diagnostic variants (`--variants`, `--inline`), same run conditions, ratio to C:

| N, bc        | pigs | pigs + CustomPotential, runtime d | same, d = 3 literal | pigs, all `@njit` inlined | C, runtime d |
|--------------|-----:|----:|----:|----:|----:|
| 8, open      | 7.5  | 1.8 | 1.9 | 1.7 | 1.18 |
| 8, periodic  | 2.7  | 2.5 | 2.3 | 1.4 | 1.07 |
| 64, open     | 10.0 | 1.5 | 1.3 | 2.0 | 1.18 |
| 64, periodic | 2.8  | 2.1 | 1.8 | 1.5 | 1.05 |

1. **Call boundaries between compiled functions** (main cause). Numba compiles each `@njit`
   closure as its own function; LLVM inlines some and not others, and every call that stays
   passes arrays by NRT struct with an atomic `NRT_incref`/`NRT_decref` pair per array
   argument. In the compiled move (`kernel.inspect_asm`) about 175-190 `NRT_incref` sites
   remain and the energy kernels (`particle_energy`) are real calls (8 array arguments:
   8 increfs and 8 decrefs per call, on every `delta` and `commit`). Evidence: with
   `inline="always"` forced on every `@njit` (monkeypatched, no library change) the
   same move runs 3.7 -> 0.8 us (N = 8 open), 1.9 -> 1.0 (N = 8 per), 9.5 -> 1.9 (N = 64
   open), 3.8 -> 2.0 us (N = 64 per). A single-kernel microbenchmark shows the same effect:
   `log_link` took 0.6 ns when inlined into the caller and 6 ns in a loop where it was not
   (scratch test, not in this directory).
   Whether LLVM inlines depends on code size, so it is fragile: the open-boundary
   `CustomPotential` with d = 3 inlined completely and its `energy.delta` ran at C speed
   (89 vs 82 ns at N = 64), the periodic one (a bit bigger) did not (185 vs 92 ns).
2. **The open-boundary library potential is worst** (7-10x). `HarmonicTrap + Potential(pair)`
   is a two-term sum: `params` is a tuple, each term is selected with `params[k]` and the
   pair passes through the `_pair_term` wrapper (cutoff test, then `select(params)`, then
   the user function), the displacement is built in a scratch vector `work` by a runtime-length
   loop (`displacement` over `x.shape[0]` with alias checks and vectorised-loop preambles
   in the IR). `energy.delta` at N = 64, open: library 1147 ns, the same physics as a
   `CustomPotential` 89-128 ns, C 82 ns. Merging the trap and pair into one `Potential` term
   already halves the N = 64 move (4820 -> 2203 ns in an early run).
3. **Run-time dimension.** The energy kernels read d from array shapes. Unrolling to d = 3
   saves 10-20 % (custom potential, runtime d -> d = 3: 1.5 -> 1.3 and 2.1 -> 1.8). C with a
   run-time d is only 5-18 % slower than C with d = 3, so this alone is small.
4. **Not the cause:**
   - Allocations: none per move (about 20 NRT allocations over 10^5 moves, from the loop
     start).
   - Random numbers: normal draws 6.6 ns (numpy `PCG64DXSM`, ziggurat) vs 8.2 ns (xoshiro +
     polar); uniforms 5.7 ns vs 1.8 ns. A move draws 21 normals and about 5 uniforms:
     about 170 ns (pigs) vs about 180 ns (C), the same.
   - The DOF kernels in isolation: `log_link`, `log_bridge_density`, `log_near_density`,
     `sample_bridge` run at 0.6-1.4 ns (open) and 1.6-29 ns (periodic) vs C 0.9-1.4 and
     1.4-22 ns when inlined (periodic `log_bridge_density` is 12 vs 7 ns). `log(1.0)` in
     the periodic image sum costs nothing measurable (C with it skipped: same time).
   - The "particle" cache algorithm: identical in both codes.
5. After forcing inlining the residual is 1.4-2.0x. Candidates, not isolated further: the
   runtime-length loops and closure-array reads (`periodic[a]`, `box[a]`, `link_coef[p, k]`)
   in the boundary and DOF kernels, `log_ratio_coarse` argument checks (it raises on bad ranges),
   the `old = c[:, p]` strided view, and the `MoveState`/`MoveScratch` tuples carried through
   every call.

## Proposed fixes (made later, see below)

- Make the call boundaries disappear on the hot path: `@njit(inline="always")` (Numba-IR
  inlining) on the small kernels the move calls: the energy kernels (`particle_energy`, `delta`, `commit`), the DOF
  kernels, `log_ratio_coarse` and the trial kernels. This alone brought the move to 1.4-2.0x
  here; the cost is compile time, which the memory notes call a non-issue in production.
  Check that tests still compile few kernels (CI time).
- Give the energy kernels a leaner pair path: evaluate `pair(dr, ...)` from scalars (no
  `work` vector and `displacement` call), and let `Potential.__add__` fold one-body-only
  terms (like `HarmonicTrap`) into the one-body kernel without creating a second `params`
  tuple entry on the pair path.
- Specialise the energy kernels on d (a closure constant, as `Translation` already does),
  so inner loops over coordinates unroll.
- Re-run this script after each change; target <= 1.5x for all four rows.

These were applied afterwards (hoisted `params` selection, compile-time `ndim` loops,
`inline="always"` on the energy and translation-DOF kernels). Ratios to C then: 1.75 / 1.53 /
1.62 / 1.42 for N = 8 open / 8 periodic / 64 open / 64 periodic. The tables above are the
measurement before those changes; `../README.md` has the latest ratios.

## Files

- `bisect.c`: the C move (`run`), a cache-consistency check (`drift`) and micro-benchmarks.
- `driver.py`: builds both, times them interleaved, prints the tables and RNG costs.
- `build/`: compiled `.so` files, created on the first run (git-ignored).
