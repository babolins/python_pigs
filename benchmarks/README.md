# Benchmarks

Informational measurements and long-running checks. Nothing here runs in CI, and none of it
is a pass/fail test; the tests that guard correctness live in `tests/`. The host that produced
the numbers below was a shared aarch64 dev container whose speed drifts by up to 2x
between sessions, so compare ratios measured in one run, never absolute times.

## Engine vs hand-written C

`engine_vs_c/` times the C++ engine's translation `Bisection` (L = 3, M = 33, d = 3,
beta = 4, primitive action, `ConstantTrial`, "particle" cache) against `bisect.c`, the same
move written by hand in C (gcc -O3 -march=native, the potential inlined), both from the same
equilibrated path. Pair term `2 exp(-r^2/0.5)` with cutoff 1.5, plus `HarmonicTrap(1)` (open)
or a periodic box of 3 (N = 8), 6 (N = 64) or 9.5 (N = 256). Each pigs variant is a
`Simulation` with a one-move schedule, timed with the engine's `attempt` (a C++ loop, no Python
per attempt), interleaved with C, best of 7 (2026-11-26, shared aarch64 container, 4
performance cores, GCC 12.2, xsimd 2 lanes). The acceptance of every stage agrees with C within
noise, and the energy-cache drift after the run is at most 2e-11 in every variant (C's equals
it).

Variants: **a** `@njit` pair (the prototyping path), **b** user C++ pair, batched form, **c**
user C++ pair, scalar form, **d** user C++ pair and trap in one fused module (open only).
Open boundaries add the built-in `HarmonicTrap` as a second plugin (not in d). ns per attempt
(ratio to C):

| N   | boundary | a: @njit    | b: C++ batched | c: C++ scalar | d: fused    | C    |
|-----|----------|------------:|---------------:|--------------:|------------:|-----:|
| 8   | open     | 347 (1.34)  | 288 (1.11)     | 302 (1.17)    | 278 (1.07)  | 259  |
| 8   | periodic | 484 (1.30)  | 410 (1.10)     | 409 (1.10)    |             | 373  |
| 64  | open     | 727 (1.45)  | 529 (1.06)     | 568 (1.14)    | 562 (1.12)  | 500  |
| 64  | periodic | 890 (1.31)  | 786 (1.16)     | 785 (1.15)    |             | 680  |
| 256 | periodic | 2158 (1.35) | 2105 (1.31)    | 2095 (1.31)   |             | 1602 |

Before the row was made lean (several passes: displacements per dimension with a runtime
stride, compaction of the partners into buffers, a scatter; then a separate serial loop summing
`pair_out`), the C++ columns were 412 / 461 (N = 8 open), 818 / 888 and 818 (N = 64 open),
2480 / 2485 (N = 256 periodic), slower than `@njit` for the open systems and N = 256. The
row is now one fused pass per partner (displacement, cutoff, term, accumulation into `out[j]` and
into the energy, no buffers; compile-time dimension), which beats `@njit` everywhere. Repeats
agree to a few percent (the scalar open column is the noisiest). The batched form goes through
the gather and compaction path only where a SIMD batch has 4 or more lanes (x86 AVX2 /
AVX-512; `run_x86.sh` measures it); with 1 or 2 lanes it uses the fused pass too, so b and c are
the same code here. The remaining gap to C is the minimum-image division (C does the same) and
the generic pair plumbing. The serial `e += pair_out[j]` loop was worth 15 % at N = 256 on its
own.

Lennard-Jones (fcc start, periodic, cutoff 2.5, density 0.8, lam 0.05, so N = 108 and 256: a
box of 64 at this density is smaller than twice the cutoff). ns per attempt, ratio to the
batched C++ term, and the plugin call `particle_energy` alone (a C loop over the same path, no
engine):

| N   | @njit        | C++ batched  | C++ scalar   | particle_energy: @njit / batched / scalar |
|-----|-------------:|-------------:|-------------:|-------------------------------------------:|
| 108 | 1656 (1.32)  | 1255 (1.00)  | 1263 (1.01)  | 504 / 268 / 278 ns                         |
| 256 | 2472 (1.23)  | 2003 (1.00)  | 1983 (0.99)  | 948 / 716 / 713 ns                         |

The batched and scalar forms are equal here: aarch64 NEON has two lanes. With
`PIGS_CXXFLAGS=-DPIGS_NO_SIMD` the batched term is unchanged within noise (N = 256: 2006), so
xsimd does not pay on this machine; the x86 script measures that on AVX2 / AVX-512.
`particle_energy` is 30 to 40 % of an LJ attempt at N = 108.

`vmath.h` (xsimd) against libm, arrays of 4096, ns per element and the largest error in ulp
(`engine_vs_c/vmath_bench.cpp`): exp 1.1 against 1.5 (0.76 ulp), log 1.55 against 1.49 (0.58),
sqrt 0.25 against 0.50 (exact), erfc 2.0 to 2.9 against 2.5 to 6.1 (measured before the change below). xsimd's erfc is inaccurate:
up to 30 ulp on [0, 1] and 3.4e4 ulp (relative 8e-12) on [1, 3], against 2.5 ulp for libm. So
`pigs::erfc` of a batch now applies `std::erfc` to each lane (exp, log and sqrt stay xsimd); the
table's xsimd erfc column is the unused raw routine.

Rerun (about 2 minutes; a quiet machine; needs gcc):

    uv run python benchmarks/engine_vs_c/driver.py                # the tables
    uv run python benchmarks/engine_vs_c/driver.py --quick        # about 30 s
    benchmarks/run_x86.sh                                         # all of it, to results/*.md

### FMA contraction in `_core`

`_core` is built with `-ffp-contract=off` (added when results had to match Numba bit for bit).
The Gaussian tables above, rebuilt with contraction allowed (twice each, ratio to C, same
interleaved driver) differ by at most 2 % from the build without it (for example N = 64 open,
batched: 1.64, 1.70 off; 1.64, 1.69 on), which is within the run-to-run spread. And three fast
tests fail with contraction on (`test_periodic_minimum_image[cpp]`,
`test_periodic_wrap_into_box[cpp]`, `test_angle_between`): the exact antisymmetry of the minimum
image, `wrap(x + nL) == wrap(x)` and `angle_between(a, a) == 0` depend on it. So the flag stays;
`-DPIGS_FMA=ON` (CMake option) builds without it, for measuring on x86, where a fused
multiply-add is more likely to matter. User C++ terms compiled at run time always use the
compiler's default (contraction allowed).

## Overhead per sweep for small systems

`sweep_overhead.py`: `Simulation.run` with the default schedule and `MixedEnergy` +
`CenterPotential`, trapped particles with a Gaussian pair, microseconds per sweep (2026-11-26,
after the fix below). Steps per sweep is the default (about N M / 7 bisection attempts).

| N  | M  | steps | total | engine `run_steps` | params check | measure | rest |
|----|----|------:|------:|-------------------:|-------------:|--------:|-----:|
| 1  | 17 | 3     | 9.0   | 0.7 (8 %)          | 2.4          | 3.8     | 2.0  |
| 1  | 65 | 9     | 10.3  | 2.1 (21 %)         | 2.4          | 3.7     | 2.0  |
| 4  | 17 | 10    | 16.4  | 5.8 (35 %)         | 4.5          | 3.9     | 2.1  |
| 4  | 65 | 34    | 35.1  | 24.5 (70 %)        | 4.5          | 3.9     | 2.1  |
| 16 | 17 | 37    | 48.9  | 38.0 (78 %)        | 4.6          | 4.1     | 2.1  |
| 16 | 65 | 136   | 196.7 | 184.7 (94 %)       | 4.7          | 4.3     | 2.3  |

Python costs 8 to 13 us per sweep whatever the size, so a one-particle sweep (3 attempts,
0.7 us in C++) is 90 % Python. cProfile: `np.array_equal` over the potential's parameter
leaves (the check `Simulation._sync_potential_params` makes: about 0.6 us per leaf), the
`MixedEnergy.measure` call (`kinetic_local` plus array arithmetic), `BlockAccumulator.add`
and `np.mean` in `CenterPotential`. The check ran twice per sweep (in `step` and again in
`measure`); `run` now skips the second (before: N = 4, M = 17 took 20.8 us per sweep, now 16.4;
N = 1, M = 65 12.9, now 10.3). The check now compares `(shape, tobytes())` snapshots (exact, bitwise;
about 10x cheaper per leaf than `np.array_equal`; the table above predates this). Not done,
proposals: (1) keep a version counter in `CppParams`; (2) move
the built-in observables (mixed energy, centre potential) into the C++ engine and accumulate
there, which would remove most of the rest; (3) tell users with tiny systems to measure every
k-th sweep, which the current API allows by calling `step` and `measure` themselves.

## History: Numba engine against C

Before the C++ rewrite the same move on the Numba engine (`@njit` kernels, compiled by LLVM)
was compared with `bisect.c`. Ratio pigs / C (open and periodic, N = 8 and 64) as the work
progressed:

| N  | boundary | first measurement | after inlining and hoisting the pair parameters | 2026-11-25, move kernels inlined too |
|----|----------|------------------:|------------------------------------------------:|-------------------------------------:|
| 8  | open     | 6.9               | 1.75                                            | 1.64                                 |
| 8  | periodic | 2.7               | 1.53                                            | 1.44                                 |
| 64 | open     | 9.9               | 1.62                                            | 1.61                                 |
| 64 | periodic | 2.9               | 1.42                                            | 1.40                                 |

The cause was calls between compiled closures that LLVM did not inline, each paying atomic
reference counts per array argument (and, for a float division, the error model's raise path);
the C++ engine has neither. The C++ engine's ratios above are the same move, same setup and
a comparable machine.

## Performance baseline

`baseline.py` reports sweeps per second of the default schedule on three systems (`sd`: one
dipole, M = 65; `cluster`: 4 trapped particles with a Gaussian pair interaction, M = 33;
`cluster64`: 64 lattice rotors with the Ewald dipolar tensor, M = 33). On the C++ engine
(2026-11-26, best of 5, load average 0.8) and, for reference, the Numba engine (2026-11-25):

| case      | ns/move, Numba | ns/move, C++ engine (first) | ns/move, lean pair row |
|-----------|---------------:|----------------------------:|-----------------------:|
| sd        | 1178           | 847                         | 849                    |
| cluster   | 503            | 402                         | 399                    |
| cluster64 | 2352           | 3140                        | 2010                   |

`cluster64` (the dense tensor pair loop, a precompiled built-in term) regressed to 3140 with
the first C++ engine; the fused pair row brings it to 2010 (2026-11-26, best of 5, interleaved
with the other cases, load average about 1).

## Comparison with the original Fortran implementation

(Measured on the Numba engine, before the C++ rewrite; the pigs column is out of date.)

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
