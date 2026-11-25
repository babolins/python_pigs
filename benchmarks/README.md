# Benchmarks

Informational measurements and long-running checks. Nothing here runs in CI, and none of it
is a pass/fail test; the tests that guard correctness live in `tests/`. The host that produced
the numbers below was a shared Apple/aarch64 dev container whose speed drifts by up to 2x
between sessions, so compare ratios measured in one run, never absolute times.

## Numba vs hand-written C

`numba_vs_c/` times the compiled pigs translation `Bisection` (L = 3, M = 33, d = 3,
primitive action, `ConstantTrial`, "particle" cache) against `bisect.c`, the same move written
by hand in C (gcc -O3 -march=native, the potential inlined), both starting from the same
equilibrated path and timed interleaved. Pair term `2 exp(-r^2/0.5)` with cutoff 1.5, plus
`HarmonicTrap(1)` under open boundaries; periodic box 3 (N = 8) or 6 (N = 64). Acceptance
agrees with C at every stage.

Ratio pigs / C, ns per attempted move (interleaved runs, 2026-11-23):

| N  | boundary | first measurement | after inlining and hoisting the pair parameters | 2026-11-25, move kernels inlined too |
|----|----------|------------------:|------------------------------------------------:|-------------------------------------:|
| 8  | open     | 6.9               | 1.75 (455 / 259 ns)                             | 1.64 (427 ns)                        |
| 8  | periodic | 2.7               | 1.53 (575 / 375 ns)                             | 1.44 (544 ns)                        |
| 64 | open     | 9.9               | 1.62 (817 / 504 ns)                             | 1.61 (810 ns)                        |
| 64 | periodic | 2.9               | 1.42 (975 / 687 ns)                             | 1.40 (958 ns)                        |

The first measurement found calls between compiled closures that LLVM did not inline (each
pays atomic reference counting on every array argument), worst for the composed open-boundary
potential. Allocations and the RNG were ruled out. The fixes were: select the pair
parameters once outside the pair loop, loop over the compile-time dimension, and
`inline="always"` on the energy and translation-DOF kernels. The remaining gap is the
library potential's scratch-vector displacement and its two evaluations of r^2 (a hand-written
`CustomPotential` is 1.4 / 1.15 of C). The target is 1.5x. Details, diagnostic variants and
the cause analysis: `numba_vs_c/README.md`. Compile times of the move kernels (first call, a
3-particle translation + rotation system, M = 9): SingleBead 1.0 s, RigidMove 1.0 s,
Bisection (L = 2) 3.4 s (translation) and 3.9 s (rotation).

Rerun (about a minute, needs gcc; do it on a quiet machine):

    uv run python benchmarks/numba_vs_c/driver.py                # the table
    uv run python benchmarks/numba_vs_c/driver.py --variants     # diagnostic variants
    uv run python benchmarks/numba_vs_c/driver.py --inline       # every pigs @njit inlined

`--moves` and `--reps` shorten it. The C libraries are built into `numba_vs_c/build/`
(git-ignored).

## Error model and forced inlining (2026-11-25)

Same host (shared aarch64 dev container, Numba 0.68.1), same move as above (translation
`Bisection`, L = 3, M = 33, d = 3, beta = 4, primitive action, `ConstantTrial`, "particle"
cache), ns per attempted move, best of 7 with the variants interleaved in one process, load
average 0.6 to 1.0 while measuring. Compare ratios, not absolute times. "Before" is the
library with Numba's default error model and without `forceinline`; "after" recompiles the
user's functions with `error_model="numpy"` and marks the library wrappers
`forceinline=True`. The fused column is a hand-written `CustomPotential` with the literal
dimension 3 (default error model).

| case | N | before | after | fused |
|------|---|-------:|------:|------:|
| i: periodic Gauss, cutoff 1.5 | 8 / 64 / 256 | 542 / 962 / 2295 | 548 / 962 / 2284 | 628 / 966 / 2085 |
| ii: open, trap, Gauss | 8 / 64 / 256 | 461 / 1236 / 2987 | 463 / 1236 / 2977 | 419 / 1073 / 2370 |
| iii: open, trap, rational | 8 / 64 / 256 | 1415 / 5638 / 15548 | 364 / 886 / 2138 | 645 / 836 / 1550 |
| iv: trap, Gauss (cutoff 1.5), rational `5/(1+2r^2)^3` | 8 / 64 | 1887 / 7424 | 473 / 1104 | 597 / 775 |
| v: periodic Lennard-Jones, `dot` helper | 8 / 64 | 2127 / 12524 | 1245 / 3313 | 1374 / 3174 |
| vi: rotors, dipolar + core + trap, rotation `Bisection` | 8 / 64 | 3138 / 15720 | 994 / 2312 | 1113 / 1937 |

The built-in `DipoleDipole` with a core and a trap (rotation `Bisection`, N = 64) went from
15940 to 2300. Cases v and vi start from random overlapping configurations, so only the
ratios are meaningful; all variants agree on the initial energy and the acceptance.

Trial wavefunctions (`log_ratio` of a rigid move, N = 64, open, ns per call; McMillan is the
README example `-(b^2/r^2)^2.5`): McMillan 1492 to 813, Gaussian * McMillan 1523 to 812.
`PairGaussianTrial` (no division) is unchanged, 191 to 183. A whole rigid move with McMillan
goes from 3125 to 1770 ns, because only the two end slices evaluate the trial.

Mechanism. Under the default error model every float division can raise
`ZeroDivisionError`, and a function with a raise path keeps its array arguments alive across
the call; Numba's reference-count pruner cannot remove those increment/decrement pairs when
LLVM has not inlined the callee, and LLVM declines for the larger pair functions, so each pair
paid about 11 ns of atomics (a Gaussian has no division and was inlined by luck).
`error_model="numpy"` removes the raise path; on its own it accounts for nearly all of the
gain (case iii: 5640 to 886 with nothing else changed). Inlining the wrappers at Numba-IR
level (`inline="always"`) instead made case i 2x slower, because the cutoff branch defeats
the pruner (four increments and four decrements per pair in the inner loop), while LLVM-level
`forceinline=True` does not, and it helps the multi-term rotor case (vi, N = 8: 1537 to 990).

What is not explained. The library chain is still 1.2 to 1.8x behind the best fused kernel
once that kernel is recompiled the same way (iii 878 against 592, iv 1088 against 611, vi
2306 against 1591, v 3323 against 2759, i 964 against 804). Candidates, none isolated: the
run-time dimension in the displacement and its scratch vector (measured at 10 to 20 % in
the Gaussian study above), the one-body chain, and indexing tuple parameters per pair.
`fastmath` was measured and gives at most 2 to 3 %, so it is not used (it would also let
no-NaN/no-inf assumptions reach the hard-core `inf` energies). Not measured: N = 256 for
cases iv to vi, x86, other Numba versions. Compile time is unchanged within noise (cases i
and vi, three fresh processes each).

Rerun the dense and rational cases (open boundary, no cutoff; the C column is printed for
the Gaussian only):

    uv run python benchmarks/numba_vs_c/driver.py --pair rational --no-cutoff
    uv run python benchmarks/numba_vs_c/driver.py --pair gauss --no-cutoff

## Performance baseline

`baseline.py` reports sweeps per second of the default schedule on three systems (`sd`: one
dipole, M = 65; `cluster`: 4 trapped particles with a Gaussian pair interaction, M = 33;
`cluster64`: 64 lattice rotors with the Ewald dipolar tensor, M = 33).
`inline="always"` on the move kernels, the dispatch chain and `run_steps` (`moves/`) removed
the atomic reference counting on the ~25 array arguments of every move attempt (2026-11-25,
best of 5, load average 1.1; compile times unchanged):

| case      | ns/move before | ns/move after |
|-----------|---------------:|--------------:|
| sd        | 1346           | 1178          |
| cluster   | 690            | 503           |
| cluster64 | 2510           | 2352          |

A single-bead rotor attempt went from 280 to 178 ns. Later runs under load 3-5 (another
process on the machine) gave 1203-1224, 514-518 and 2491-2546 ns for the "after" column,
with spreads up to 1.1.

## Comparison with the original Fortran implementation

Speed against the original Fortran PIGS code (gfortran 12.2 -O2 -march=native, aarch64,
Numba 0.68.1, one timed process at a time, load average below 1) at equal numbers of Monte
Carlo steps. The Fortran code was built unmodified, except for one dipole case that was
ported to its current problem interface. pigs was configured to match its move mix: bisection
(L = 3, scale 1) plus rigid moves with the same weights, extrapolated action, "particle"
cache, `MixedEnergy` only; for the single-bead runs `SingleBead` with a scale that matches the
Fortran acceptance (1.0 for translations, 0.6 for rotors). There is no step-size tuning in the
original. Compile time is excluded from the pigs timings and reported separately; the
Fortran code does no equilibration in these runs, so its energies carry a start-up transient
and only the timing is compared.

Single-bead moves only (work per attempt is the same in both codes; pigs timed after the
inlining of the move kernels, at load average 2.7-2.8, so the pigs column is if anything
pessimistic: the same run before the change gave 295 / 326 / 243 ns):

| case                           | N  | M  | Fortran ns/attempt | pigs ns/attempt | pigs / Fortran | acceptance F / pigs |
|--------------------------------|---:|---:|-------------------:|----------------:|---------------:|--------------------:|
| single dipole                  | 1  | 65 | 164                | 182             | 1.11           | 0.711 / 0.719       |
| two rigid rotors               | 2  | 33 | 167                | 215             | 1.29           | 0.717 / 0.725       |
| isotropic harmonic oscillator  | 16 | 65 | 182                | 136             | 0.75           | 0.454 / 0.454       |

Bisection plus rigid moves, same number of attempted moves:

| case                          | N  | M  | L | Fortran ns/move | pigs ns/move | pigs / Fortran | bisection acceptance F / pigs |
|-------------------------------|---:|---:|--:|----------------:|-------------:|---------------:|------------------------------:|
| single dipole                 | 1  | 65 | 3 | 570             | 1504         | 2.64           | 0.061 / 0.899                 |
| single dipole                 | 1  | 33 | 3 | 558             | 1387         | 2.49           | 0.059 / 0.774                 |
| single dipole                 | 1  | 65 | 2 | 415             | 868          | 2.09           | 0.245 / 0.961                 |
| isotropic oscillator          | 1  | 65 | 3 | 843             | 504          | 0.60           | 0.947 / 0.956                 |
| isotropic oscillator          | 16 | 65 | 3 | 1026            | 508          | 0.50           | 0.947 / 0.956                 |
| isotropic oscillator          | 16 | 33 | 3 | 958             | 489          | 0.51           | 0.864 / 0.876                 |
| two rigid rotors              | 2  | 33 | 3 | 561             | 1858         | 3.31           | 0.057 / 0.820                 |
| two rigid rotors              | 2  | 33 | 2 | 426             | 1056         | 2.48           | 0.238 / 0.925                 |
| two rigid rotors              | 2  | 65 | 3 | 585             | 2007         | 3.43           | 0.061 / 0.915                 |
| trapped dipoles (2D + rotors) | 19 | 33 | 3 | 3042            | 3890         | 1.28           | 0.219 / 0.315                 |

Conclusions:

- Equal work (single bead): pigs is 1.1-1.3x slower per attempt for rotors and 1.3x faster
  for translations (before the move kernels were inlined: 1.2x to 1.65-1.8x slower).
  The Fortran figures and the other tables below date from before that change.
- Translations under bisection: pigs is about 2x faster per move, with the same acceptance
  and the same number of beads evaluated per attempt (6.8 of at most 7).
- Rotors under bisection: pigs is 2.1-3.4x slower per move, but the comparison is of unequal
  work. The original's rotor bisection rejects at its first stage 94% of the time
  (acceptance 6%) and so evaluates only about 3.1 of 7 beads per attempt, against 6.0-6.7
  in pigs. Per bead evaluated the ratio is 1.7-2.2, consistent with the single-bead ratio.
  The proposal laws differ (half-normal angle against a tangent-plane Gaussian), so the
  acceptances are not comparable.
- Interacting many-body case (19 trapped dipoles): 1.28x slower per move, 1.23x per bead.
  A 61-dipole run was dropped: the original sat at zero rigid acceptance in a collapsed
  state, so the two codes were in different regimes.
- Overheads: the original's I/O is below 3% of its wall time; pigs adds 3-15% when driven by
  `Simulation.run` with a per-sweep observable. pigs compile time is 5-7.4 s for the
  single-degree-of-freedom cases and 13 s for the dipole case, once per process. Peak memory
  is 13-14 MB for the original and 290-440 MB for pigs (interpreter and Numba).

## Deep validation

`deep_validation.py` is the deferred deep check of the physics tests whose precision is only
about 1-3% of the energy (a bias of that size could pass at a threshold of about 4 standard
errors, and in `test_coupled_rotors` and `test_rotor_cluster` even the difference between the
two actions is below resolution). It reruns a module's exact comparisons with a fresh seed at
`k` times the module's sweeps per block, and prints, for every compared component, the mean,
the exact value, the standard error (binning analysis) and the z-score. The aim is a
standard error of 1e-3 |E| and a rejection of the wrong action; it needs a bigger machine
(about 64x the test's sweeps).

    uv run python benchmarks/deep_validation.py test_coupled_dofs --config default --seed 1 --factor 64
    uv run python benchmarks/deep_validation.py test_coupled_dofs --config default \
        --seed 1 2 3 4 --factor 16 --json default.json      # four seeds, pooled in the run
    uv run python benchmarks/deep_validation.py --pool a.json b.json   # pool saved runs
    ... --dry-run                                           # only print what would run

Several seeds are independent chains. They are pooled per component by inverse-variance
weighting (mean = sum(w m) / sum(w), SE = sum(w)^(-1/2), w = 1/SE^2) and the pooled z-score
is reported; no component should drift above |z| of about 4 as the error shrinks. Use
different seeds for every run you intend to pool (the defaults of the tests are fixed seeds).
A run of `test_coupled_dofs` at `--factor 1` takes about 25 s.

Convention a module must follow to be supported (the runner sets the module's seed and sweeps
before calling `samples`, and clears the `functools.cache` of every module function):

- module-level `SEEDS` (dict keyed by config) or `SEED` (int), and `SWEEPS_PER_BLOCK` (dict
  keyed by config, or int);
- `samples(config)` returning the block means as an array of shape (n_blocks, n_components);
- `exact(config)` or `reference(config)` returning the exact vector of the same n_components.

Supported now: `test_coupled_dofs` (configs `default`, `single`) and `test_rotor_cluster`
(configs `main`, `pair`, `small_primitive`, `small_extrapolated`; the latter was checked only
for the import and the shapes, not run). Component labels are known for these two; others are
labelled `c0, c1, ...`. What the other target files would need, without changing the tests
now:

- `test_single_dipole` (10.2): `SEED` is already scalar, but the sweeps per block are the
  fourth entry of each `CONFIGS` tuple (needs a `SWEEPS_PER_BLOCK` dict); `samples(name)`
  returns a dict (energy, polarization, histogram) and `reference(name)` a `TransferMatrix`,
  so it needs a flat `samples` (e.g. energy and polarization columns) and an `exact(name)`
  vector from the transfer matrix.
- `test_coupled_rotors` (10.5): scalar `SEED` and `SWEEPS_PER_BLOCK` exist, but `samples`
  takes `(beta, n_slices, name, n_blocks, sweeps)` and returns a dict, and `reference` returns a
  `TransferMatrix`; it needs `samples(name)` / `exact(name)` wrappers with a flat component
  vector (energy, polarization, `<z1 z2>`).
- `test_action_convergence` (10.6): seed and sweeps are fields of the frozen `Config` (not
  module-level), and the functions are private (`_samples`, `_exact`); it needs `SEEDS` /
  `SWEEPS_PER_BLOCK` dicts and public `samples` / `exact`. Its comparison of the two actions
  and the beta series would also need the runner to take the "other action" reference.
- `test_periodic` (10.7): fixed literal seeds inside the builders (7, 11, 13), sweeps as
  separate constants (`FREE_SWEEPS`, `PAIR_SWEEPS`, `SLAB_SWEEPS`), three sample functions
  returning dicts and exact references as separate functions; it needs the seed and sweeps
  hoisted into `SEEDS` / `SWEEPS_PER_BLOCK` dicts and `samples(config)` / `exact(config)` for the
  configs `free`, `pair` and `slab`.

## Bisection efficiency

Default bisection (L = 3, scale 1), M = 17, one sample per attempt (2026-11-23). The
integrated autocorrelation time is in attempts of any segment.

| system                                           | acceptance | end-bead tau_int (attempts) | acceptance by stage 0/1/2/3 |
|--------------------------------------------------|-----------:|----------------------------:|-----------------------------|
| 1D oscillator, beta = 2, tau = 1/8, exact trial  | 0.80       | 18.5                        | 0.65 / 0.93 / 0.96 / 0.98   |
| rotor in a field, B = 1, E = 2, a = 1, B tau = 1/8 | 0.52     | 47.4                        | 0.45 / 0.78 / 0.84 / 0.90   |

Stage 0 runs in 2 / (M - 2^L), about 22%, of the attempts. A bisection `scale` below 1 mixes
pathologically for L >= 2: each bridge stage is an independence proposal given its
neighbours, and one narrower than its target is not geometrically ergodic (chains stick in
the tails; one of four replicas at scale 0.6 gave a slice variance of 1.19 against an exact
0.58). Scales of 1 and above behave well. The script that measured this is not kept.
