# Implementation Plan: `pigs` v0.1

This is a step-by-step, test-driven plan for the first working version of `pigs`:
closed-path, ground-state PIGS as specified in [ARCHITECTURE.md](ARCHITECTURE.md). Each
step names the tests to write first, the design sections it implements, the legacy
findings it addresses, and the Fortran source it replaces.

**How references are written**

- **ARCH §n** refers to a section of [ARCHITECTURE.md](ARCHITECTURE.md).
- **LR B*n*, N*n*, P*n*, A*n*, T*n*, §n** refer to findings and sections in
  [LEGACY_REVIEW.md](LEGACY_REVIEW.md).
- **`file.f90:a-b`** refers to lines in [legacy/](legacy/). Fortran slices are numbered
  1..M; `pigs` numbers them 0..M−1.

---

## 0. Ground rules

### 0.1 The test-driven loop

1. **Red.** Write or un-skip the tests for the step, including the edge cases listed. Run
   them and watch them fail for the right reason.
2. **Green.** Write the minimum implementation that makes them pass.
3. **Refactor.** Clean up while the tests stay green. Run the whole fast suite
   (`uv run pytest -m "not slow"`) before moving on.
4. A step is done when its listed tests pass, no previously passing test fails, and the
   public docstrings in the stub are accurate.

The placeholder tests created with the skeleton are the starting point. Remove a file's
`pytestmark = skip` once its step starts, and add the extra tests listed here.

### 0.2 Statistical tests without flakiness

Many tests are Monte Carlo tests. Four rules keep them both meaningful and stable:

- **Fixed seeds.** Every stochastic test uses a fixed seed, so a run is deterministic. A
  failure therefore means the code changed, not bad luck.
- **Strict thresholds.** The acceptance threshold is chosen *as if* the seed were random,
  at a per-assertion false-alarm rate of α = 10⁻⁴ (|z| < 3.9). Tests that make many
  assertions apply a Holm–Bonferroni correction. This way, changing the seed or the
  random stream almost never turns a correct implementation red.
- **Correlated samples are never treated as independent.** Errors come from one of:
  - independent replicas;
  - binning analysis;
  - sampling configurations far enough apart (more than 5 integrated autocorrelation
    times).
- **Each statistical helper is tested with a positive control**: a deliberately wrong
  input that the helper must detect.

### 0.3 Reference solutions

These references make most physics tests *exact at finite τ*. The only allowed
discrepancy is then statistical, so sampling bugs cannot hide behind time-step error.

| Reference | Exact for | Used in |
|---|---|---|
| **Gaussian path covariance.** For a harmonic potential, a Gaussian Ψ_T and the primitive action, the discrete path density is a multivariate Gaussian whose $M\times M$ precision matrix is known in closed form. | Translations, primitive action, any $M$ and τ | Steps 6.4, 7.2, 7.3, 7.4 |
| **1D transfer matrix on a grid.** Every action in this library factorises over beads: the extrapolated block weight is $\sum_k c_k\prod_s e^{-\tau a_{k,s}V_s}$, a sum of 3 products. Marginals and $E_\text{mix}$ are therefore matrix products. | 1D translations; rotors in the $m=0$ sector after integrating over azimuths | Steps 6.4, 7.x, 10.x, 11 (arbitration) |
| **Free-rotor correlations.** The exact free propagator composes, so $\langle P_l(u_s\cdot u_{s'})\rangle=e^{-Bl(l+1)\tau\lvert s-s'\rvert}$. | Free rotors, any action | Steps 2.3, 7.2 |
| **Exact diagonalisation** in a Legendre ($m=0$) basis or a 1D grid basis | Continuum ground states (β → ∞, τ → 0) | Step 10 |

### 0.4 Test helpers to build first (step 0.5)

- `tests/helpers/stats.py`:
  - `assert_mean_close(samples_or_replicas, expected, alpha)`, a z-test using binning
    errors;
  - `assert_hist_matches(samples, cdf_or_pdf, bins, alpha)`, a χ² test that merges bins
    until each expects ≥ 5 counts;
  - `assert_same_distribution(a, b, alpha)`, a two-sample KS test or Welch t-test;
  - `holm(pvalues, alpha)`.
- `tests/helpers/reference.py`: the Gaussian path covariance, the 1D transfer matrix (both
  actions), free-rotor correlations, and exact diagonalisation for the single dipole, two
  coupled rotors and the 1D quartic oscillator.
- `tests/helpers/harness.py`: builds `Path` together with the compiled kernels, without a
  `Simulation`. Kernels and moves can then be tested before the driver exists.

### 0.5 Legacy behaviour that is wrong, or merely different, stays out of the library

Phase 11 compares against the legacy code, and some comparisons need legacy behaviour
that is physically incorrect (the truncated dipolar lattice sums and their doubled
self term, step 3.4 and LR B16; the B15 kinetic formulas) or only less efficient (the half-normal rotor proposal and random-walk
path-end move, steps 2.3 and 7.2). None of it is ever in `pigs`: not as an option, not
behind a flag, not with a default that is off. A user cannot turn on what does not exist.

- Legacy-mimic code lives only in `validation/legacy/`, for example as subclasses of the
  library's DOF and move classes, or as precomputed inputs (such as a legacy `smat`
  tensor) passed to general library classes like `CouplingTensor`.
- Its names say what it is (`legacy_truncated_smat`, `LegacyHalfNormalRotor`), its
  docstrings start with a warning that it is physically incorrect or legacy-only, and it
  emits a `UserWarning` when constructed.
- Where a published result depends on incorrect behaviour, Phase 11 also runs the correct
  version and reports the size of the difference (step 11.4).

### 0.6 Test-suite run time

Kernel compilation is negligible in a production run, but it dominates the test suite,
which CI runs on every push. Most of the suite's time is spent compiling kernel chains,
not sampling (170 s after Phase 6, of which ~35 builds of move setups and simulations at
~1.4 s each). So tests are written to compile as few kernels as possible:

- Build one setup per *distinct* configuration (DOF, cache strategy, action, system
  shape, potential and trial structure) and share it across the tests of a module
  (`functools.cache` or a module-scoped fixture).
- Parameter values are runtime arguments: vary them without recompiling (for move
  setups, `setup.state._replace(trial_params=...)`; kernels never close over values).
- Kernels never close over the path either: start a test from a fresh path with the same
  compiled kernels instead of building a new setup.
- A configuration that only repeats a code path another test already compiles needs a
  reason to exist.

---

## Milestones

| Milestone | Delivered by | What works | Status |
|---|---|---|---|
| **M0** | Phase 0 | Tooling, statistical helpers, reference solvers | Done (2026-11-22) |
| **M1** | Phases 1–2 | RNG, geometry, boundaries, grid, path storage, DOF kernels, rotor propagator | Done (2026-11-22) |
| **M2** | Phases 3–5 | Potentials and energy cache, trial wavefunctions, both actions | Done (2026-11-22) |
| **M3** | Phase 6 | **Walking skeleton**: a minimal `Simulation` with `SingleBead` moves and the primitive action reproduces the exact harmonic-oscillator path distribution | Done (2026-11-23) |
| **M4** | Phase 7 | Bisection and rigid moves, the schedule and the compiled sweep | Done (2026-11-24) |
| **M5** | Phases 8–9 | Observables, full driver, tuning, checkpointing, concurrency, analysis | Done (2026-11-24) |
| **M6** | Phase 10 | Physics validation against exact results | Done (2026-11-24) |
| **M7** | Phase 11 | **Cross-validation against the legacy Fortran code** | |
| **v0.1** | Phase 12 | Examples run, documentation is accurate, all non-legacy tests pass | |

---

## Phase 0: Tooling and test infrastructure

### Step 0.1: Pytest configuration and markers

- **Refs:** ARCH §10.
- **Do:**
  - Add the `legacy` marker next to `slow` in `pyproject.toml`.
  - Add a `validation` dependency group containing `h5py`. It is used only to read
    legacy output; the library never imports it.
  - Add a `conftest.py` option `--run-legacy`. Legacy tests are skipped unless it is
    given and the reference data exists.
- **Tests:** `tests/test_package.py`, which already exists, still passes.

### Step 0.2: Numba smoke tests

- **Refs:** ARCH §2, §8.
- **Tests first** (`tests/unit/test_rng.py::test_user_bit_generators_work_in_numba`):
  - A `@njit(nogil=True)` kernel draws `random()`, `standard_normal()` and `integers()`
    from PCG64DXSM, Philox, SFC64 and MT19937 generators.
  - A kernel built by the closure-factory pattern (ARCH §5.1) calls a user `@njit`
    function.
  - **Edge case:** a parameter changed in `params` changes the result without a new
    compilation. Check that the dispatcher's signature count is unchanged.

### Step 0.3: Statistical helpers

- **Refs:** this plan, §0.2.
- **Tests first** (`tests/helpers/test_stats.py`):
  - On known distributions (normal, exponential, uniform), the helpers pass.
  - **Positive controls:** a mean shifted by 5σ fails; a histogram from a different
    distribution fails.
  - On an AR(1) series with ρ = 0.9, `assert_mean_close` uses the binning error, not the
    naive standard error.
  - **Edge cases:** bins with too few expected counts are merged; constant
    (zero-variance) samples are compared exactly rather than divided by zero.

### Step 0.4: Reference solvers

- **Refs:** this plan, §0.3.
- **Tests first** (`tests/helpers/test_reference.py`):
  - The Gaussian path covariance reproduces the analytic continuum results for the
    harmonic oscillator as τ → 0 and β → ∞: $E=\omega/2$ and $\langle x^2\rangle=1/2m\omega$.
  - The transfer matrix with the primitive action agrees with the Gaussian covariance for
    the harmonic oscillator, to grid accuracy.
  - The transfer matrix with the extrapolated action converges to exact diagonalisation
    as τ⁶ or faster on the quartic oscillator.
  - The $m=0$ rotor transfer matrix matches exact diagonalisation for the single dipole as
    β → ∞.
  - Exact diagonalisation converges in basis size.
  - **Edge cases:** the grid range and resolution are checked so the reference is
    converged to better than 10⁻⁶ relative.

### Step 0.5: Kernel test harness

- **Refs:** ARCH §5.2.
- **Do:** write `tests/helpers/harness.py`. It grows step by step as kernels appear, and
  its tests live with the kernels it serves.

---

## Phase 1: Foundations (no Monte Carlo)

### Step 1.1: Random number helpers (`pigs/rng.py`)

- **Refs:** ARCH §8.
- **Legacy findings fixed:** LR B1, B2, B6.
- **Fortran replaced:** `main.f90:136-147` (seeding); `mersenne_twister.f90:359-361`
  (uniform draws on the closed interval [0, 1]).
- **Tests first** (`tests/unit/test_rng.py`):
  - `default_rng()` uses PCG64DXSM. The `bit_generator=` argument selects others.
  - The same `(seed, replica)` reproduces the same stream. Different replicas, and
    replica 0 compared with no replica, give different streams.
  - `spawn_rngs(seed, n)[k]` gives the same stream as `default_rng(seed, replica=k)`.
  - `as_generator` returns a `Generator` passed to it *unchanged* (identity, not a copy),
    wraps a `BitGenerator`, and accepts an integer or `None`.
  - **Edge cases:**
    - `seed=0` is a valid seed, not a sentinel for "unseeded" (the legacy treated 0
      specially; LR B2);
    - a negative or non-integer `replica` raises;
    - `None` gives fresh entropy each call, so two generators differ.

### Step 1.2: Geometry kernels (`pigs/_kernels/geometry.py`)

- **Refs:** ARCH §6.1.
- **Legacy findings fixed:** LR B5, B10, B12.
- **Fortran replaced:**
  - `utilities.f90:21-46` (`generate_rotation`), which built the transpose;
  - `utilities.f90:49-72` (`quat_rot`);
  - `utilities.f90:75-115` (random axis and angle);
  - `sampling.f90:1669-1690` (`rot_avg`).
- **Tests first** (`tests/unit/test_geometry.py`):
  - `safe_acos` returns 0 at 1+1e−15 and π at −1−1e−15, with no NaN.
  - `rotation_matrix` is orthogonal with determinant +1. It rotates $\hat x$ to $\hat y$
    for axis $\hat z$ and angle +π/2, which is the check the legacy transpose would fail.
  - `rotate_about_axis` agrees with `rotation_matrix`.
  - `random_perpendicular_axis` returns a unit vector perpendicular to `u`, with a
    uniform azimuth (χ² test).
  - `sample_truncated_angle` follows the half-normal truncated at π (χ² test). For
    σ ≫ π it tends to uniform on [0, π].
  - **Edge cases:**
    - `u` along each coordinate axis, including ±$\hat z$;
    - antipodal inputs to `normalized_midpoint` give a deterministic unit vector
      perpendicular to `a`, and draw no random numbers (check that the RNG state is
      unchanged);
    - nearly antipodal inputs (|a+b| ≈ 1e−12) are stable;
    - rotation by angle 0 and by angle π.

### Step 1.3: Boundaries (`pigs/boundary.py`)

- **Refs:** ARCH §4.4.
- **Legacy findings fixed:** LR N3, B9.
- **Fortran replaced:** `utilities.f90:7-18` (`distance`); the wrapping with `floor`
  repeated throughout `sampling.f90`, for example `:206-208`.
- **Tests first** (`tests/unit/test_boundary.py`):
  - With `OpenBoundary`, `displacement` is `xi - xj` and `wrap` does nothing.
  - With `PeriodicBox`, every displacement component lies in [−L/2, L/2]. `wrap` maps
    coordinates into [0, L), and `wrap(x + nL) == wrap(x)` for n in {−3..3}.
  - A dimension with length `inf` is neither wrapped nor imaged.
  - `min_periodic_length` is correct for mixed, all-`inf` and scalar lengths.
  - **Edge cases:**
    - a displacement of exactly ±L/2, where either sign is fine but the result must be
      consistent and its magnitude equal to L/2;
    - coordinates exactly at L, which wrap to 0;
    - very large coordinates (1e8·L);
    - lengths ≤ 0 or NaN raise;
    - `ndim` not matching the number of lengths raises.

### Step 1.4: Time grid (`pigs/path.py::TimeGrid`)

- **Refs:** ARCH §4.1, and the slice-requirement table in §6.2.
- **Fortran replaced:** `main.f90:153-179` (slice validation) and `main.f90:200` (τ).
- **Tests first** (`tests/unit/test_time_grid.py`):
  - `tau == beta / (M - 1)`, `center_slice == (M - 1) // 2` and `level_tau(k) == 2**k * tau`.
  - `validate(link_multiple=2)` accepts every odd M ≥ 3. `link_multiple=8` accepts
    9, 17, 25, … and rejects 15 and 23.
  - The error message lists *every* violated requirement and suggests the nearest valid M.
  - **Edge cases:** M = 1 and M = 2 raise; β ≤ 0 raises; M = 3, the smallest valid grid;
    `min_links` larger than M − 1 raises.

### Step 1.5: System and DOF configuration

- **Refs:** ARCH §4.2.
- **Legacy finding fixed:** LR A6 (single species only).
- **Fortran replaced:** `main.f90:6-10` (global scalars `lambda`, `brot`, `np`,
  `ndims`).
- **Tests first** (new `tests/unit/test_system.py`):
  - Scalar `lam` and `B` broadcast to per-particle arrays, and arrays of length N are
    accepted. `species_array()` defaults to zeros, with dtype int64.
  - `ndim` and `orientation_width` are 0 when the corresponding DOF is absent.
  - **Edge cases:**
    - no DOF at all raises;
    - arrays with the wrong length raise;
    - negative `lam` or `B` raises;
    - `lam = 0` is allowed (a frozen-mass limit), but a translation move on it is rejected
      at schedule validation, step 7.4;
    - N = 1 is allowed.

### Step 1.6: Path storage and initial conditions (`Path`, `PathView`)

- **Refs:** ARCH §4.3, and the observable helpers in §4.4.
- **Legacy finding fixed:** LR A7 (no restart from a full path).
- **Fortran replaced:** `data_structures.f90:34-54` (allocation); `main.f90:208-234`
  (initial path and `conf_file`).
- **Tests first** (`tests/unit/test_time_grid.py`, plus a new `test_path.py`):
  - Arrays have shapes `(M, N, d)`, `(M, N, 3)`, `(M,)` and `(M, N)`, and are
    C-contiguous float64.
  - A single configuration is replicated to every slice. A full path is copied, not
    aliased. A callable receives `(system, rng)`.
  - Initial orientations are normalised. Initial positions are wrapped under periodic
    boundaries.
  - `PathView` arrays are not writeable. `center()`, `ends()` and `slices(w)` return the
    right slices.
  - `unwrapped()` reproduces every minimum-image link exactly, has no link longer than
    L/2, keeps the centre slice in place, and equals `x` for open boundaries.
  - **Edge cases:**
    - a wrong shape or dtype raises;
    - an orientation of zero length raises;
    - `slices(w)` with 2w+1 > M raises;
    - absent DOFs give arrays with a trailing dimension of 0.

---

## Phase 2: Degree-of-freedom kernels

### Step 2.1: Free-rotor propagator (`pigs/dof/rotor_propagator.py`)

- **Refs:** ARCH §6.1.
- **Legacy findings:** fixes LR N1 and P2; keeps the design choice in LR §6.3.
- **Fortran replaced:** `greens_function.f90:218-253` (`init_rot_gfn`) and
  `greens_function.f90:256-279` (`lookup_gfn_rot`).
- **Tests first** (`tests/unit/test_rotor_propagator.py`):
  - `required_lmax` grows as $\sqrt{\text{cutoff}/(B\tau)}$, not as
    $\text{cutoff}/(B\tau)$ (LR N1), and the dropped terms are below $e^{-\text{cutoff}}$.
  - $\int\rho\,d\Omega=1$ to 1e−8 for $B\tau\in\{10^{-4},10^{-2},1,10\}$.
  - **Composition:** $\rho(2\tau)$ equals $\rho(\tau)$ convolved with itself, checked by
    quadrature over the sphere.
  - Legendre moments: $\int P_l\,\rho\,d\Omega/(\ldots)=e^{-B\tau l(l+1)}$ for l = 1, 2, 3.
  - The table is finite everywhere. Where the series loses positivity or precision, the
    asymptotic form is used, and the two forms agree where both are valid.
    *Done differently:* the fall-back is an exact integral (Mehler–Dirichlet with the
    $l$-sum Poisson-resummed into images), not an asymptotic form, which is only
    $O(B\tau)$-accurate and diverges at the antipode; the two agree to 1e−10 where the
    series is valid. See ARCH §6.1.
  - `lookup` interpolates linearly and agrees with the direct series to the expected
    interpolation error.
  - **Edge cases:**
    - $\cos\gamma=\pm1$ exactly, and $|\cos\gamma|>1$ (clamped);
    - very small $B\tau$ (10⁻⁵), where the table build finishes in under 1 s;
    - very large $B\tau$ (20), where ρ ≈ 1/4π;
    - `n_bins` = 2;
    - **B = 0.** `LinearRotor` accepts it (step 1.5, mirroring `lam = 0`), but the free
      propagator is then a delta function and $\sqrt{B\tau}$ widths vanish. Decide
      whether B = 0 is meaningful (a frozen, infinitely heavy rotor) and handle it
      specially, or reject it in `LinearRotor`; then test the choice, including a mixture
      where only some particles have B = 0.
      *Decided:* B = 0 (and λ = 0, for the same reason) is meaningful: an infinitely
      heavy particle whose worldline is constant in imaginary time. It has no table;
      `bridge_sigma = 0`, `log_link = 0`, zero-width proposals return their centre, and
      `log_bridge_density` is 0 at σ = 0, so no kernel produces NaN and only rigid
      moves move the particle. A non-constant initial worldline for such a particle has
      zero weight, so step 8.3 must reject it (see there). ARCH §6.1.
  - **Legacy check:** for $B\tau=0.03$ the table matches the legacy `init_rot_gfn`
    formula, evaluated with its huge lmax, to 1e−10 near the peak.

### Step 2.2: Translation kernels (`pigs/dof/translation.py`)

- **Refs:** ARCH §6.1 (the kernel table and contracts 1–3) and §4.4.
- **Fortran replaced:**
  - `greens_function.f90:66-86` (`gfn_free_trans`);
  - `sampling.f90:1693-1704` (`trans_avg`);
  - `sampling.f90:1754-1771` (`transition_trans`);
  - the proposals in `sampling.f90:203-208` and `:914-921`.
- **Tests first** (`tests/unit/test_dof_translation.py`):
  - `log_link` = −|Δ|²/(4λ_p 2^k τ), using minimum-image Δ under periodic boundaries.
  - `bridge_sigma(p, k)` = √(λ_p 2^k τ), with a different value for each particle when
    λ is per-particle.
  - The `sample_bridge` mean and covariance match the exact free bridge.
  - `apply_rigid` composed with its inverse is the identity.
  - **Edge cases:**
    - a bridge across a periodic boundary: the midpoint of x = 0.1 and x = L − 0.1 is
      0 (or L), not L/2;
    - d = 1;
    - λ = 0, which gives σ = 0 and must not produce NaN;
    - an `inf` dimension inside a `PeriodicBox`.

### Step 2.3: Linear-rotor kernels (`pigs/dof/linear_rotor.py`)

- **Refs:** ARCH §6.1.
- **Legacy findings fixed:** LR B5, B12.
- *Done differently (Phase 2 follow-up):* proposals are a Gaussian step in the tangent
  plane (a Rayleigh angle, `sample_truncated_rayleigh`), not the legacy half-normal angle.
  This is the small-τ free propagator, so the free part of a bridge's acceptance rises from
  about 0.57 to 0.98 or more for $Bt\le0.1$, and the density is smooth at θ = 0. The
  legacy shape is needed only for step 11.6 and lives in the validation code (§0.5).
- **Fortran replaced:**
  - `greens_function.f90:28-45` (`gfn_free_rot`);
  - `sampling.f90:1707-1723` (`transition_rot`);
  - `utilities.f90:49-72` (`quat_rot`);
  - `utilities.f90:75-93` (the rigid axis and angle).
- **Tests first** (`tests/unit/test_dof_rotor.py`):
  - The proposals of `sample_near` follow $e^{-\theta^2/2\sigma^2}/\sin\theta$ over the
    sphere (χ² in θ, uniform in azimuth).
  - `log_link(a, b, p, k)` equals the table lookup of $a\cdot b$ at level k, for the right
    B_p.
  - `project` renormalises vectors whose norm has drifted.
  - **Edge cases:**
    - neighbours a = b (θ = 0: `log_bridge_density` must stay finite in ratios; define
      the limit);
    - antipodal neighbours;
    - σ > π;
    - `u` exactly along ±$\hat z$;
    - two particles with different B use different tables;
    - a particle with B = 0, handled as decided in step 2.1.

### Step 2.4: DOF contract tests, shared across DOFs

- **Refs:** ARCH §6.1 (contracts 1–3).
- **New file:** `tests/unit/test_dof_contracts.py`, parametrised over `Translation`
  (open and periodic) and `LinearRotor`. Any future DOF must pass it.
- **Tests first:**
  1. **`sample_near` is symmetric.** Estimate the transition density by histogramming
     (old → new) and (new → old) on a binned manifold, and require them to agree (χ²).
     *Added:* `log_near_density` matches the histogram of `sample_near` draws around two
     different centres, including one on the periodic cell edge (contract 1b; needed by
     the path-end move of step 7.1).
  2. **`log_bridge_density` matches `sample_bridge`.** The histogram of draws matches
     exp(log density) after normalisation (χ²). Also check that the dropped constant
     doesn't depend on (a, b): compare the empirical normalisation at two different
     (a, b) pairs.
  3. **Rigid moves preserve links:** every `log_link` is unchanged after `apply_rigid`.
     **Inverse symmetry:** transforms and their inverses are proposed with equal
     probability (histogram of the transform parameters).
- **Edge cases:** σ small (1e−3) and large (rotor: 3; translation: comparable to L/2 in
  a periodic box).

---

## Phase 3: Potentials and the energy cache

### Step 3.1: Potential containers and composition (`pigs/potentials/base.py`)

- **Refs:** ARCH §5.1 and §6.5.
- **Fortran replaced:** the `vext`/`vint` interface of `problem_template.f90:113-133`,
  which changes from compile-time binding to runtime closures.
- **Tests first** (`tests/unit/test_potentials.py`):
  - A potential with only a one-body term, only a pair term, or both, can be built.
  - `A + B` sums the energies. `params` becomes a tuple, and the sum keeps each term's
    `cutoff` and `images` declaration (ARCH §6.5), so a short-range minimum-image term
    and an image-summed long-range term can be combined and validated separately.
  - `images` is `"minimum"` (default) or `"included"`; anything else raises.
  - Changing `params` needs no recompilation (signature count unchanged).
  - **Edge cases:**
    - `Potential()` with neither term means V = 0 and is allowed;
    - adding three potentials together;
    - a function that isn't `@njit` gives a clear `TypeError` that names the function;
    - a negative `cutoff` raises.

### Step 3.2: Energy kernels (`pigs/potentials/kernels.py`)

- **Refs:** ARCH §5.1 and §5.3.
- **Fortran replaced:** `potential.f90:41-68` (`update_potential`) and
  `potential.f90:129-147` (`vtot`).
- **Tests first** (`tests/unit/test_energy_kernels.py`):
  - On random configurations, `particle_energy` and `slice_energy` equal a brute-force
    Python sum, for an open and a periodic boundary, with species-dependent `params`.
  - `pair_out[j]` holds each partner's contribution, and `pair_out[p]` is left untouched.
  - `slice_energy` counts each pair once and fills `e_out` with the per-particle energies.
    Check that $\sum_p e_p = V_\text{one} + 2V_\text{pair}$.
  - **Edge cases:**
    - N = 1 (no pairs);
    - N = 2;
    - a translation or rotation DOF absent (zero-length `x` or `u` passed to user
      functions);
    - pairs beyond `cutoff`.

### Step 3.3: Cache strategies, commit and drift (`kernels.py`)

- **Refs:** ARCH §5.3.
- **Legacy findings fixed:** LR P1, B8.
- **Fortran replaced:** `potential.f90:7-38` (`reinit_potential`).
- **Tests first:**
  - `test_cache_strategies_agree`: after 10⁴ random accepted and rejected single-particle
    updates, `"none"`, `"particle"` and `"pair"` give identical ΔV sequences (to 1e−12)
    and identical caches.
  - `test_commit_keeps_cache_consistent`: `recompute()` reports a drift below 1e−10 after
    10⁵ commits.
  - `test_drift_tolerance_handles_zero_energy`: `drift_exceeds(0, 0)` is `False`;
    `drift_exceeds(0, 1e-12)` is `False`; `drift_exceeds(1, 1 + 1e-6)` is `True`.
  - **Cost check:** with the `"particle"` strategy, a counting pair function sees exactly
    N − 1 calls per proposal and 2(N − 1) per accepted proposal.
  - **Edge case:** the `"pair"` strategy refuses to allocate if M·N² exceeds a
    configurable memory limit.

### Step 3.4: Built-in potentials (`pigs/potentials/library.py`)

- **Refs:** ARCH §6.5.
- **Fortran replaced (formulas reproduced):**
  - `single_dipole.f90:195-203`;
  - `iso_harmonic_oscillator.f90:229-237`;
  - `quartic_oscillator.f90:182-190`;
  - `int_rigid_rotors.f90:188-207`;
  - `int_1d_harmonic_oscillators.f90:210-229`;
  - `polarized_trapped_dipoles.f90:290-318`;
  - `triangular_lattice.f90:273-304` (the `smat` tensor coupling).
- **Tests first** (`test_builtin_potentials_values`):
  - Each built-in matches its formula at hand-computed points.
  - `DipoleDipole` is symmetric. With `fixed_axis`, it ignores `u`.
  - `CouplingTensor` requires $S_{ij}=S_{ji}^T$.
  - **Edge cases:**
    - `DipoleDipole` at r → 0, which must give inf, not NaN, and is documented;
    - `ExternalField` with a non-unit axis, which is normalised or rejected (pick one
      and test it);
    - `CouplingTensor` with the wrong shape.
- **Note:** the legacy cross-checks (Phase 11) need couplings equivalent to
  `int_rigid_rotors` (α cos θ₁ cos θ₂) and `int_1d_harmonic_oscillators`
  (mγ²(x₁ − x₂)²/2). Either add them as built-ins or define them in the test cases.
  *Decided (Phase 3):* no new built-ins. The rotor coupling is a `CouplingTensor` with
  $S_{12}=S_{21}=\alpha\,\hat z\hat z^T$ and $S_{ii}=0$; the harmonic coupling is a
  one-line user pair function, defined in the case.
- *Decided (Phase 3):* `ExternalField` normalises a non-unit axis; a zero axis raises.
  `DipoleDipole` returns `+inf` at r = 0 and is rejected by `Potential.validate` under a
  periodic box (moving dipoles under periodic boundaries are R1).
- **Lattice sums, with dipolar tensors by Ewald summation first** (Phase 2 review). The legacy
  `triangular_lattice` builds `smat` by direct summation over periodic images out to
  `rcut = 50·nmax` (`triangular_lattice.f90:206-245`). In 2D the neglected tail decays
  only as $2\pi/(A\,r_\text{cut})$, so the tensor is **0.66% too weak for N = 12 and
  0.33% for N = 48**. Because the far images couple to the total polarisation, this
  biases the energy of polarised states, and published results used these sums.
  `deformed_square_lattice.f90:232` has the same flaw: it stops when a *single term* is
  below `tolerance`, which leaves a much larger tail.
  - **Do:** a module `pigs/potentials/lattice_sums.py`, structured so that dipoles are
    the first case, not the only one (ARCH §6.5):
    - an Ewald core for long-range asymptotic terms, with the dipole–dipole tensor
      first; charge–charge, charge–dipole and quadrupole terms slot in the same way;
    - direct summation for short-range parts, stopped by a bound on the whole neglected
      tail, never by the size of a single term (the legacy N6 mistake);
    - `dipolar_coupling_tensor(sites, lattice_vectors, ...)`, which returns the
      $S_{ij}$ of `CouplingTensor` for 2D lattices in a 3D dipole field, and for 3D
      lattices, converged to a stated tolerance.
    There is no truncated or direct-sum-only mode (§0.5). The same core will later
    tabulate image-summed pair functions for moving particles (`images="included"`;
    out of scope for v0.1).
  - **Tests first:**
    - the self sum of the unit triangular lattice is
      $\sum'r^{-3}=11.034176$ for the $zz$ component and $-11.034176/2$ in-plane
      (reference: direct sum to R = 1500 plus the continuum tail, converged to 1e−6);
    - the result does not depend on the Ewald splitting parameter (to 1e−10);
    - $S_{ij}=S_{ji}^T$ and the in-plane trace relations hold;
    - **positive control:** the legacy truncation, reproduced in the test, differs from
      the helper by the predicted $2\pi/(A\,r_\text{cut})$ (−0.66% at N = 12).

### Step 3.5: `pigs.testing.check_potential`

- **Refs:** ARCH §6.5 and §10.
- **Tests first:**
  - Passes for all built-ins.
  - Raises for an asymmetric pair term (for example one that depends on `i` only).
  - Raises for a function that returns NaN in part of configuration space.

---

## Phase 4: Trial wavefunctions

### Step 4.1: Trial containers and kernels (`pigs/trial/base.py`, `kernels.py`)

- **Refs:** ARCH §6.3.
- **Legacy finding fixed:** LR A5.
- **Fortran replaced:** the `ln_trial_wf` contract in `problem_template.f90:96-106` and
  the per-problem `elocal` kinetic terms, for example `single_dipole.f90:68-97`.
- **Design (revised in Phase 4).** $\ln\Psi_T=\sum_i f(x_i,u_i)+\sum_{i<j}w(\mathbf{dr}_{ij},u_i,u_j)$.
  Each term gives a value function, with the potential signatures, and a function for its
  analytic derivatives. A pair term may couple `dr` and both orientations, so DOFs are not
  assumed separable. The library assembles
  $\sum_i[-\lambda_i(\nabla_i^2F+|\nabla_iF|^2)-B_i(\nabla_{S,i}^2F+|\nabla_{S,i}F|^2)]$.
  Terms compose with `*`, with `params` as a flat tuple, as `Potential.__add__` does.
  `make_trial_kernels(trial, boundary)` builds `log_ratio` and `kinetic_local`.
  `CustomTrial(log_ratio, kinetic_local)` is the escape hatch.
- **Tests** (`tests/unit/test_trial.py`, `tests/unit/test_trial_kernels.py`):
  - containers:
    - a value function without its derivatives raises;
    - combined kernels sum values and Laplacians, and accumulate gradients;
    - a pair cutoff gives exactly zero beyond it, without calling the user function;
    - products of three, and `ConstantTrial` as the identity;
    - `params` can be reassigned without recompiling;
    - `validate` checks the periodic cutoff rule and runs the term validators;
  - kernels:
    - `log_ratio` and `kinetic_local` equal brute-force references for one-body,
      pair, and both, under open and periodic boundaries, with species params, for
      N = 1, 2, 4 and absent DOFs;
    - a closed-form two-particle case with a cross term;
    - particles with λ = 0 or B = 0 are skipped;
    - `log_ratio` does not allocate.

### Step 4.2: Built-in trials and `check_trial`

- **Refs:** ARCH §6.3.
- **Fortran replaced (formulas reproduced):**
  - `single_dipole.f90:86-96` and `:175-184` ($e^{a\cos\theta}$);
  - `iso_harmonic_oscillator.f90:95-106` and `:195-204` ($e^{-ar}$);
  - `quartic_oscillator.f90:71-81` and `:163-172` (Gaussian).
- **Tests** (`tests/unit/test_trial_library.py`, `tests/unit/test_check_trial.py`):
  - The derivatives of each built-in equal the analytic forms and central or geodesic
    differences.
  - The kinetic terms equal the legacy formulas, and exact ground states give a constant
    local energy.
  - `GaussianTrial` passes in d = 1, 2, 3 (the legacy quartic hard-codes d = 3:
    `quartic_oscillator.f90:78`).
  - `check_trial` passes for every built-in, for products, for pair Jastrows, for a
    non-separable pair term in `dr`, `u_i` and `u_j`, and for a periodic pair term with a
    smooth cutoff.
  - **Positive controls**, each of which raises:
    - a wrong factor;
    - the B15 flat-space rotor derivatives;
    - a non-tangent gradient;
    - a wrong pair-gradient sign, next to a one-body term;
    - an asymmetric pair term;
    - a `CustomTrial` with a wrong λ, a NaN, or an inconsistent `log_ratio`.

*Decided (Phase 4):*
- **One- and two-body Jastrow with analytic derivatives** (user decision). The first
  Phase 4 version supported only products $\prod_i\phi(x_i,u_i)$ with a hand-written
  per-particle kinetic term. It was replaced before commit, because pair trials (for
  example a dipolar Jastrow coupling `dr` and the orientations) were wanted, and those
  need gradients for the cross terms. Finite differences were considered for the kinetic
  term. The user chose analytic derivatives, which are exact; `check_trial` verifies
  them.
- **Derivative functions add into zeroed buffers.** Products then chain without
  temporaries. `log_ratio` never allocates. `kinetic_local` runs once per measurement and
  allocates its $O(N)$ buffers.
- **`ExponentialTrial` is rejected in d = 1.** The kink of $e^{-\alpha|x|}$ adds
  $2\lambda\alpha\,\delta(x)$ to $H\Psi_T/\Psi_T$, which a pointwise local energy cannot
  carry. On $-\tfrac12\partial_x^2+\tfrac12x^2$ with α = 1, the mixed energy would come
  out as −0.26 instead of 0.5. At r = 0 in d ≥ 2, its kinetic term is `+inf`.
- **`GaussianTrial` and `ExponentialTrial` reject periodic boxes.** They are
  origin-centred functions of the wrapped position, which would jump at the box edge.
- **`check_trial` does more than compare kinetic terms.** It also requires `log_ratio` to
  vanish for a null move and to be antisymmetric, since the finite differences are built
  from it, and pair terms to be symmetric.
  - Its tolerance is `rtol · max(|K|, |K_fd|, Σ(λ_i + B_i))`.
  - Rotor second differences are taken along two orthogonal geodesics, whose sum is the
    Laplace–Beltrami operator.
  - Positions are wrapped, as in a simulation.
- **No `np.dot` in the library.** In compiled code it needs SciPy's BLAS, which is only a
  development dependency. A test keeps it out, as one does for `cache=True`.

---

## Phase 5: Actions

### Step 5.1: Primitive action (`pigs/action/primitive.py`)

- **Refs:** ARCH §6.2.
- **Fortran replaced:** `greens_function.f90:110-143` (`gfn_pot_2nd`), without the
  cut-path branch at `:131-134`.
- **Tests first** (`tests/unit/test_action_primitive.py`):
  - `log_ratio_full(v_old, v_new, s0, s1)` equals $-[S(\text{new})-S(\text{old})]$ computed
    from scratch, for random ranges; the ½ weights at slices 0 and M − 1.
  - `log_ratio_coarse(…, k)` uses step 2^k τ on the coarse beads only, and gives half
    weights at the path ends.
  - Neither kernel reads a slice outside its range (NaN-poisoned slices).
  - `validate` accepts any odd M ≥ 3.
  - **Edge cases:**
    - a range that starts at 0, ends at M − 1, or covers the whole path;
    - a single slice (s0 = s1), at any k;
    - k = 0;
    - a coarse range whose spacing doesn't divide (s1 − s0), or out of bounds, raises.

### Step 5.2: Extrapolated action (`pigs/action/extrapolated.py`)

- **Refs:** ARCH §6.2.
- **Legacy findings:** LR N2; fixes B7.
- **Fortran replaced:** `greens_function.f90:147-214` (`gfn_pot_6th`), including its
  block-range logic at `:162-174`.
- **Tests first:**
  - For constant V, the block weight is exactly $e^{-4\tau V}$, because the coefficients
    sum to 1.
  - `log_ratio_full` equals the from-scratch difference of $\sum_\text{blocks}\ln w$ for
    random ranges. **Edge cases:** ranges starting on and off a block boundary (blocks
    start at 0, 4, 8, …); ranges at 0 and M − 1; a single-slice change at a block
    boundary, which touches two blocks.
  - Only the blocks that overlap the changed range are evaluated, checked by filling
    every other slice with NaN. This also prevents the legacy habit of adding a
    neighbouring block (`greens_function.f90:162-166`).
  - A configuration with w < 0 makes `log_ratio_full` return `ok = False`.
  - *Decided:* `negative_policy="reject"` stays the default. It avoids defining a
    threshold for "non-negligible", which depends on the observable. The documentation
    (README, ARCH §6.2, docstring) tells users to watch the reported fraction as the sign
    of a time step too large for the extrapolated action.
  - With `negative_policy="raise"`, a negative proposal raises. A negative *current*
    weight always raises with a diagnostic message naming the block (LR B7); it is
    checked before the proposal.
  - `validate` rejects (M − 1) % 8 ≠ 0 with a message that suggests valid M.
  - **Edge cases:** M = 9, the smallest valid grid with a single block on each side of
    the centre; very large τV, where w can underflow and must not give log(0) = −inf
    unless the weight really is zero.
- **Method (Phase 2 review): evaluate the block weight in factored form.** The legacy
  evaluates $w=\tfrac{64}{45}e^{-\tau a}-\tfrac49e^{-\tau b}+\tfrac1{45}e^{-\tau c}$
  directly, where $a,b,c$ are sums of whole-slice potentials and so grow with N. At
  τ = 0.01 its log-ratio is NaN once slice energies reach about ±2×10⁴. The coefficients
  sum to 1, so $e^{-\tau a}$ factors out exactly:
  $\ln w=-\tau a+\ln\big(\tfrac{64}{45}-\tfrac49e^{-\tau(b-a)}+\tfrac1{45}e^{-\tau(c-a)}\big)$.
  The bracket involves only potential *differences* within a block, and its sign alone
  decides `ok`. In `log_ratio_full`, form $-\tau(a_\text{new}-a_\text{old})$ from the
  differences of the per-slice ΔV, not from the totals.
  - **Extra tests:** adding a constant C to every slice energy shifts each $\ln w$ by
    exactly $-4\tau C$ (to rounding) and leaves `log_ratio_full` unchanged; slice energies of
    ±10⁸ give finite results equal to a reference computed in extended precision.

*Decided (Phase 5):*
- **Kernels return the log weight ratio** $\ln(W_\text{new}/W_\text{old})$. `v_old` is the
  path's `v_slice`; `v_new` holds the proposal on `s0..s1` and is never read elsewhere, so
  a move need not keep it in sync. The primitive `log_ratio_coarse` is shared by both actions.
- **`slice_weights()` was dropped**: nothing used it. **`negative_policy` belongs to
  `ExtrapolatedAction` only**; the primitive action cannot produce negative weights.
  Negative weights raise `RuntimeError`, bad ranges `ValueError`. There is no separate
  debug mode: `log_ratio_coarse` always checks its range, at the cost of one integer test.
- **The largest exponential is factored out of the bracket**, not only $e^{-\tau a}$. With
  only $e^{-\tau a}$ factored out, a proposed bead in a hard core (one slice ~10⁸ above
  its neighbours) still overflows both bracket terms and gives inf − inf = NaN. Factoring
  out $e^{\max(0,x,y)}$ never overflows. Such a bead has a negative weight at block
  positions 1 and 3, and a finite positive one ($\ln w\approx-\tau c+\ln\tfrac1{45}$) at
  the block centre.
- **Extended-precision reference**: `tests/helpers/reference.py::extrapolated_log_weight_exact`
  uses 60-digit `decimal` with an unbounded exponent range. float128 is not enough, since
  $e^{10^6}$ overflows it too.
- `tests/unit/test_action_integration.py` runs the kernels with the energy cache as a
  Phase 6 move will (per-slice `delta`, `v_new`, `log_ratio_full`, then `commit`), and checks
  both actions against the `ActionBlock` definitions that the transfer-matrix and
  Gaussian-path references use.

---

## Phase 6: Walking skeleton (milestone M3)

The goal is the smallest complete simulation: single-bead moves with the primitive action
on a harmonic oscillator, compared against the *exact* discrete path distribution.

**Carried over from Phase 3.**

- A move evaluates and accepts one slice at a time through the energy kernels
  (`delta`, then `commit` on acceptance; ARCH §5.3). A move that changes several slices
  (bisection, rigid) must hold one `pair_out` row per slice it changes, shape
  `(n_changed, N)`, because `commit` needs the `pair_out` of its own `delta`. The
  kernels take row views, so they need no change. `tests/helpers/harness.py::energy_setup`
  builds a path with a filled cache for move tests.
- `commit` writes the proposed coordinates as given, so the move must project
  (wrap / normalise) them before `delta`.
- `Simulation.__init__` must call `potential.validate(system)` (cutoff against the box,
  DOFs the built-ins need).
- The fast suite grew from 22 s to about 73 s in Phase 3, almost all Numba compilation in
  `test_energy_kernels.py` (34 s). Kernels are already shared between parametrised cases;
  measure again at step 6.4 together with the compile-time budget.

**Carried over from Phase 5.**

- A move keeps one `v_new` scratch array of length M and writes only the slices it
  changes, `v_slice[s] + dv`. It then calls `log_ratio_coarse` at each intermediate stage and
  `log_ratio_full` at the end. `ok = False` counts as a rejection and increments
  `MoveStats.negative_weights`.
- `Simulation.__init__` should check that the initial path has positive extrapolated
  weights (`block_log_weight` over all blocks), so that a bad start fails at setup with a
  clear message, not at the first move that touches the block.

**Resolved before Phase 3: kernels do not allocate.** The Phase 2 review found DOF and
geometry kernels allocating small scratch arrays (`np.empty(3)`) on every call, which
Numba does not elide: translation `log_link` cost 29 ns against 1.4 ns for the bare
arithmetic. The boundary's primitive is now the per-component `min_image(d, a)`, and the
geometry helpers return 3-tuples. `tests/unit/test_allocations.py` counts allocations per
call and keeps every DOF kernel at zero. Moves and energy kernels should follow the same
rule; extend that test as they are written.

### Step 6.1: `MoveStats` and the move interface (`pigs/moves/base.py`)

- **Refs:** ARCH §6.4.
- **Legacy finding fixed:** LR B4.
- **Fortran replaced:** `data_structures.f90:13-22` and `:56-97`.
- **Tests first:**
  - Counters are int64, and per-stage arrays have length `levels + 1`.
  - `acceptance` is NaN when there are no attempts.
  - `to_dict()` contains only plain data.
  - **Edge case:** counts above 2³¹ round-trip correctly (the legacy overflowed).

### Step 6.2: `SingleBead` move (`pigs/moves/single_bead.py`)

- **Refs:** ARCH §6.4 and §6.1 (contract 1).
- **Fortran replaced:** `sampling.f90:7-99` (`beadmove_r`) and `sampling.f90:174-269`
  (`beadmove_t`), without the cut branches at `:32-35`, `:58-66`, `:198-201` and
  `:228-236`.
- **Tests first** (through the harness, in `tests/unit/test_moves_detailed_balance.py`):
  - **Detailed balance (translation):** a 1D harmonic oscillator with a Gaussian Ψ_T and
    the primitive action, M = 9. Every bead's mean, variance and pairwise covariance
    match the exact Gaussian path covariance (reference, §0.3).
  - **Detailed balance (rotor):** a free rotor with Ψ_T = 1 gives
    $\langle P_1(u_s\cdot u_{s+1})\rangle=e^{-2B\tau}$ and
    $\langle P_2\rangle=e^{-6B\tau}$.
  - The end beads include the trial ratio: the end-bead marginal is correct for a
    non-optimal Ψ_T (α ≠ mω/2).
  - On acceptance the energy cache and path are updated; on rejection they are unchanged
    bit for bit.
  - **Edge cases:** slice 0, slice M − 1, the centre slice; N = 1 and N = 3 interacting
    particles (compared with the transfer matrix in 1D); `scale` ≠ 1 gives the same
    distribution.

### Step 6.3: Minimal `MoveSchedule` and compiled sweep

- **Refs:** ARCH §3 and §6.4.
- **Fortran replaced:** `sampling.f90:1803-1844` (`trial_r`, `trial_t`) and
  `main.f90:290-294`.
- **Tests first** (`tests/unit/test_schedule.py`):
  - With one move, `sweep` performs exactly `steps_per_sweep` attempts.
  - Move selection frequencies match the weights (χ²).
  - The sweep runs inside a single compiled call: a counter of entries into Python stays
    at 0 during a sweep.
  - **Edge cases:** a zero weight is never selected; all weights zero raises; a single
    move with weight 1.

### Step 6.4: Minimal `Simulation` with `MixedEnergy`

- **Refs:** ARCH §5.2 and §7.
- **Fortran replaced:** `main.f90:200-244` (setup) and `:320-349` (the measurement
  loop), plus the per-problem `elocal` convention (LR §4.7).
- **Tests first** (new `tests/unit/test_simulation_minimal.py`):
  - `Simulation(...)` builds with a primitive action, a `SingleBead` move and
    `MixedEnergy`.
  - `sweep()` advances the chain.
  - `measure()["energy"]` returns per-particle (V_c, T, E).
  - **Physics:** for the 1D harmonic oscillator at finite τ, the mean of E_mix equals the
    exact discrete value from the Gaussian path covariance, within 3.9 standard errors.
  - **Zero-variance check:** with the exact ground state as Ψ_T, every E_mix sample is
    the same to 1e−10.
  - **Edge case:** an observable name used twice raises.
  - **Compile time.** Every `Simulation` recompiles its kernel chain (ARCH §5.1), and this
    is the first step where that cost can be measured. Baseline from Phase 2: compiling
    one DOF bundle (all eight kernels) takes 0.7–1.4 s, independent of the rotor table
    size. Record the time to construct and
    run the first sweep. (Numba's disk cache is not used: it misses changes in called
    functions from other modules, ARCH §2. If startup cost ever makes it worth
    revisiting, the invalidation has to cover the whole call graph.) Add a test with a
    generous budget so that later phases cannot quietly make startup much slower.
  - **Fast-suite time.** The suite took 68 s at the end of Phase 3 and 102 s at the end
    of Phase 4, mostly compilation. `test_check_trial.py` alone takes 18 s, because every
    `check_trial` call compiles fresh trial kernels and most tests build new trial
    objects. The option deferred from Phase 4: cache `make_trial_kernels` per (trial,
    boundary), as `Boundary.build_kernels` already caches per `ndim`, and reuse trial
    objects across tests. This only saves test time, not simulation time. Decide here,
    together with the compile-time budget.

**Outcome (2026-11-23).**

- Move kernels take `(state, scratch, rng, scale, counts)`: `MoveState` (path arrays,
  energy cache, potential and trial params), `MoveScratch` (shared by every move of a
  schedule), and the move's `int64` counter row. `MoveStats` is a view of that row, so
  nothing is copied back from compiled code. Layout: `ATTEMPTS`, `ACCEPTS`,
  `NEGATIVE_WEIGHTS`, then per-stage attempts and accepts (`pigs/moves/base.py`).
- **`rng.integers` allocates on every call inside Numba** (measured: one allocation per
  call); `rng.random()` does not. Moves draw indices with `pigs.moves.base.random_index`.
  Phase 7 moves must do the same.
- The sweep dispatches through a chain of compiled closures and is one compiled call
  (tested by counting Python calls during a sweep).
- With the extrapolated action at τ = 0.25 (quartic trap), about 0.25% of single-bead
  proposals have a negative weight and are rejected; the sampled marginals still match
  the transfer matrix. A clean statistical test that *separates* the two actions at
  M = 9 does not exist: wherever they differ by ≥ 5σ, the signed reference has ~5e-3
  negative mass that `max(w, 0)` sampling cannot reproduce. That the move calls
  `log_ratio_full` is covered by the negative-weight counting test instead.
- **Compile time:** constructing a `Simulation` and running its first sweep takes 2.9 s in
  a fresh process and 1.4 s for each further `Simulation` in the same process (new
  objects, so new kernels). The budget test allows 30 s.
- **Fast-suite time:** 170 s (105 s after Phase 5). The growth is compilation: about 35
  move setups and simulations at ~1.4 s each in the new test files
  (`test_single_bead.py` 19 s, `test_simulation_minimal.py` 19 s,
  `test_single_bead_systems.py` 11 s), and `test_allocations.py` (17 s, one subprocess
  compiling every kernel). Decision: no kernel caching in the library (startup is
  small next to a production run). The test suite instead compiles fewer kernels (§0.6):
  about 14 of the Phase 6 builds repeat a configuration and go in Phases 7 and 8 (see
  their "Carried over" notes), and step 12.3 reviews the whole suite.

---

## Phase 7: Production moves (milestone M4)

**Carried over from Phase 6.**

- Draw indices with `pigs.moves.base.random_index`, never `rng.integers`, which allocates
  on every call inside Numba (2.8 ns against 14.7 ns per draw). Re-run the index-draw
  benchmark once bisection exists, since it draws more indices per move.
- Write the Phase 7 move tests to share setups from the start (§0.6).
- Add a harness helper that gives an existing `MoveSetup` a fresh path and cache (same
  compiled kernels; checked to cause no recompilation), then consolidate the Phase 6 move
  tests: `test_moves_detailed_balance.py` needs one setup instead of three (the trial
  α is a runtime parameter), and `test_single_bead.py` can drop about three builds that
  repeat a configuration (e.g. the reproducibility test).

### Step 7.1: Bisection structure and bookkeeping

- **Refs:** ARCH §6.4.
- **Fortran replaced:** `sampling.f90:353-553` (`bisectmove_r`) and
  `sampling.f90:811-1028` (`bisectmove_t`), without the cut dispatch at `:379-382` and
  `:838-841`.
- **Tests first** (new `tests/unit/test_bisection_mechanics.py`; deterministic, using a
  scripted RNG or instrumented kernels):
  - Segment starts are uniform on [0, M − 1 − 2^L].
  - The midpoints at stage l are exactly the beads at spacing 2^(L−l) inside the segment.
  - Stage 0 runs only when the segment touches slice 0 or slice M − 1.
  - **Stage-0 proposal (Phase 2 review).** The end bead is drawn with `sample_near`
    around the bead at the other end of the segment (2^L slices away), of width
    `scale · link_sigma(p, L)`, and the acceptance includes
    `log_near_density(old) − log_near_density(new)`. For translations at `scale = 1`
    this is exactly the coarse free link, which then cancels. The legacy instead stepped
    the end bead around its *old* position (`sampling.f90:861-883`). On a 1D oscillator
    end bead the new proposal cut the integrated autocorrelation time from 5.2 moves to
    0.6. For rotors the free-part acceptance is 0.98 at $Bt = 0.125$.
    - **Test:** for a free particle with Ψ_T = 1 and V = 0, stage 0 is always accepted
      at `scale = 1`.
  - A rejection at stage l evaluates no later stages and leaves the path and caches
    exactly as they were.
  - The per-stage counters are consistent: attempts at stage l + 1 equal accepts at
    stage l.
  - **Edge cases:**
    - M − 1 = 2^L, where the segment touches *both* ends and both endpoints move at
      stage 0;
    - L = 1;
    - a segment ending exactly at M − 1;
    - `validate` rejects M − 1 < 2^L.

### Step 7.2: Bisection detailed balance

- **Refs:** ARCH §6.4 and §6.1 (contract 2).
- **Tests first** (`tests/unit/test_moves_detailed_balance.py`):
  - `test_bisection_free_particle_bridge`: the harmonic-oscillator path covariance is
    exact under the primitive action, for L = 1, 2, 3.
  - `test_bisection_free_rotor_bridge`: free-rotor $P_1$ and $P_2$ correlations at
    separations 1, 2, 4 and 8.
  - `test_bisection_endpoint_with_trial`: end marginals with a non-optimal Ψ_T.
  - **Cross-move consistency:** with the extrapolated action, a Bisection-only chain and
    a SingleBead-only chain give the same bead marginals (two-sample tests). The 1D
    transfer matrix is the arbiter.
  - **Rotor bridges with near-antipodal neighbours** (large τ, small B·τ⁻¹): no NaN, and
    the distribution still matches.
  - `scale` ∈ {0.5, 1, 2} gives the same distribution with different acceptance.
  - **Efficiency check:** record the end-bead integrated autocorrelation time and the
    per-stage acceptance of the default bisection in `validation/BENCHMARKS.md`
    (informational; compare with step 7.1's numbers).

### Step 7.3: `RigidMove`

- **Refs:** ARCH §6.4 and §6.1 (contract 3).
- **Legacy finding fixed:** LR N4.
- **Fortran replaced:** `sampling.f90:1315-1385` (`rigidmove_r`) and
  `sampling.f90:1484-1556` (`rigidmove_t`).
- **Tests first:**
  - The free links are unchanged after a rigid move, so only the potential and the two
    trial ratios enter.
  - Detailed balance: the harmonic-oscillator path covariance is exact with
    {RigidMove + SingleBead}. A RigidMove alone is not ergodic, so test it in
    combination.
  - The scale is absolute and doesn't change with τ.
  - **Edge cases:**
    - a rigid translation across a periodic boundary, where links are invariant through
      the minimum image;
    - a rigid rotation by an angle near π;
    - N = 1 with no pair terms.

### Step 7.4: Full schedule and default schedule

- **Refs:** ARCH §6.4.
- **Fortran replaced:** `main.f90:181-197` (the `times` and `ninner` heuristics) and
  `sampling.f90:1803-1844`.
- **Tests first** (`tests/unit/test_schedule.py`):
  - The default `steps_per_sweep` proposes every (particle, DOF, bead) about once,
    computed from `steps_hint`.
  - `default_schedule` includes bisection for each DOF present and none for absent ones.
  - `validate` rejects moves on absent DOFs, `lam = 0` translations, and grids too short
    for the bisection level.
  - A DOF with no moves keeps its coordinates bit for bit (frozen).
  - **Edge cases:** a translation-only system; a rotation-only system; mixed moves
    (translation and rotation) with weight ratio 1:3.
  - **Physics:** the harmonic-oscillator path covariance is exact under the full default
    schedule.


### Step 7.5: Performance check against a hand-compiled reference

- **Refs:** ARCH §2. Numba was chosen on the expectation, not a measurement, that its
  code is as fast as ahead-of-time compiled code; per-call costs measured so far are near
  the arithmetic floor (1.4 ns for a free link), but no whole move has been compared.
- **Do:** write one complete move (translation bisection with the primitive action and a
  pair potential) by hand in C or Cython, with the potential inlined, and time it
  against the compiled `pigs` move on the same system, path and random stream. Use N = 8
  and N = 64, L = 3, open and periodic boundaries.
- **Acceptance:** informational; record ns per move for both in
  `validation/BENCHMARKS.md`. A gap above ~1.5× is a finding to investigate (for example
  allocations, missed inlining or bounds checks) before Phase 8 builds on the moves.
- **Found:** 2.7–9.9× (worst for the composed open-boundary potential); see step 7.6.

### Step 7.6: Close the performance gap (added in Phase 7)

- **Cause:** every pair evaluation re-selected its term's parameters from the `params`
  tuple inside the per-pair kernel, paying atomic reference counting on an array per pair,
  and the energy and hot DOF kernels were separate calls with the same per-argument cost.
- **Done:** `Potential` now exposes `pair_split` and `pair_params`; the energy kernels
  select parameters once per particle and loop with `pair_split` (`pair` is unchanged for
  users). `displacement` loops to a compile-time `ndim`. `inline="always"` on
  `particle_energy`, `delta`, `commit` and the translation `sample_bridge`,
  `log_bridge_density`, `log_link`; every other inlining tried had no measurable effect
  and was dropped. No test changed.
- **Result:** 1.4–1.75× of C (N = 8/64, open/periodic), compile time unchanged, fast
  suite 428 s → 231 s (the leaner potential path also compiles faster).

### Phase 7 outcome (2026-11-24)

- **Bisection** follows the docstring algorithm: stage 0 moves the path ends that lie in
  the segment, drawn around the other segment end with `scale * link_sigma(p, L)`; stages
  1..L bridge the midpoints; per-stage acceptance with the telescoping coarse action; the
  random-draw order is documented and checked against a Python oracle. Its acceptance
  steps are called *stages* (counters `stage_attempts`, `n_stages = levels + 1`), so
  "level k" only means a spacing exponent (TimeGrid, DOF and action kernels).
- **Scale < 1 is pathological for bisection** (independence proposals narrower than the
  target); step 7.2 tests scales {1, 1.5, 2} instead of {0.5, 1, 2}, and step 8.5 floors
  tuning at 1.
- **`steps_per_sweep` rule changed:** the least-covered DOF gets each (particle, bead)
  proposed about once (`W / sum_i w_i / h_i` per DOF, maximum over DOFs). The Phase 6 sum
  of hints over-counted moves on one DOF and under-covered mixed weights.
- **Default schedule:** per DOF, `Bisection(levels=min(3, max_level))` and a `RigidMove`
  with weight `(2^L - 1) / (9 M)` (about 10% of the work), default scales.
- The plan's "validate rejects `lam = 0` translations" (step 1.5) is superseded by the
  step 2.1 decision: such particles are allowed, and only rigid moves move them.
- Cross-move consistency (step 7.2) uses the transfer matrix as the common arbiter of the
  Bisection and SingleBead chains, without a direct two-sample test (one build fewer).
- The compiled schedule function is `run_steps` (built by `MoveSchedule.build_runner`);
  `Simulation.sweep()` runs `steps_per_sweep` of its steps. Action kernels are
  `log_ratio_coarse`/`log_ratio_full`; `TimeGrid.center` is `center_slice`.
- Bisection draws two indices per attempt, like SingleBead, so the index-draw benchmark
  needed no re-run.
- Fast suite: 231 s, 1298 tests (host about 15% faster than for the 170 s Phase 6
  figure's session; Bisection builds cost 3.3–3.7 s against ~1 s for SingleBead).

---

## Phase 8: Observables, driver, state and concurrency (milestone M5)

**Carried over from Phase 7.**

- Trial kernels still select `params` per pair inside `log_ratio` (step 7.6 fixed only the
  energy kernels); apply the same `pair_split`/`pair_params` split when a benchmark with
  a pair trial term shows it matters.
- The rotor DOF kernels are not inlined, and no rotor bisection has been compared with C;
  measure before changing them.
- `HarmonicTrap` and `QuarticTrap` accept a periodic box, but an origin-centred trap is
  discontinuous at the box edge (as `GaussianTrial`, which already rejects it). Decide at
  step 8.3 together with the other construction checks.
- **Numba against C is under review** (ARCH §2). Re-run `validation/phase7/perf/driver.py`
  (extended as needed) whenever a hot path changes, and report the ratio and the manual
  tuning it took at each end-of-phase review.
- The three move kernels repeat the "which coordinate array holds the proposal" branch
  (`dof_index`) about seven times; fold it into one helper when a fourth move or DOF
  arrives.

**Carried over from Phase 6.**

- Once `get_state`/`set_state` exist (step 8.6), add a test fixture that builds a
  `Simulation` once per module, snapshots its state right after construction and
  restores it before each test. `test_simulation_minimal.py` then needs about 4 builds
  instead of 12: nine of them are the same one-particle oscillator.
- `check_interval` is stored but unused until step 8.4.

### Step 8.1: Built-in observables

- **Refs:** ARCH §6.6.
- **Legacy finding fixed:** LR B13.
- **Fortran replaced:**
  - the `elocal` routines;
  - `single_dipole.f90:24-64` (cos θ histogram and polarisation);
  - `iso_harmonic_oscillator.f90:24-73` and `:207-226` (g(r) and radial density, with
    the normalisation bug);
  - `triangular_lattice.f90:27-48` (polarisation).
- **Tests first** (`tests/unit/test_observables.py`):
  - `MixedEnergy` returns per-particle (V_c, T, E) with T = E − V_c.
  - `CenterPotential(window=w)` averages over 2w + 1 slices.
  - `PairCorrelation` tends to 1 for uniform random points in a periodic box. Its
    `bin_edges` are correct, and pairs are counted once.
  - `RadialDensity` integrates to N. (The legacy wrote the unnormalised array: LR B13.)
  - `Polarization` and `OrientationHistogram` agree for fixed configurations, and the
    histogram integrates to 1.
  - A plain-Python user observable is accepted, and `bind` is called exactly once before
    sampling.
  - **Edge cases:**
    - `r_max` > L/2 in a periodic box raises for `PairCorrelation`;
    - N = 1 for `PairCorrelation` raises or returns zeros (pick one and document it);
    - cos θ = ±1 exactly falls in the end bins;
    - an observable returning the wrong shape raises.

### Step 8.2: `BlockAccumulator`

- **Refs:** ARCH §6.7.
- **Fortran replaced:** `main.f90:321-364` (running block means and `init_collection`).
- **Tests first** (`tests/unit/test_accumulators.py`):
  - Block means equal `numpy.mean` of the samples added.
  - `reset()` starts a new block.
  - `get_state`/`set_state` in the middle of a block preserves the result.
  - **Edge cases:** reading means of an empty block raises; scalar and multi-dimensional
    observables; mixed dtypes are converted to float64.

### Step 8.3: Full `Simulation` driver

- **Refs:** ARCH §5.2 and §7.
- **Fortran replaced:** `main.f90:52-282` (initialisation) and `main.f90:284-372`
  (equilibration and main loop).
- **Tests first** (new `tests/unit/test_simulation.py`):
  - Construction validates everything together: grid against action and moves, cutoff
    against box, DOFs against schedule. Each failure gives one clear message.
  - Cutoffs are checked per pair term: an `images="minimum"` term needs
    `cutoff <= L_min / 2`; an `images="included"` term needs periodic boundaries and has
    no cutoff check; a sum of the two passes when each term does.
  - A particle with λ = 0 or B = 0 (step 2.1) must start from a worldline that is
    constant in imaginary time in that DOF; anything else raises.
  - The constructor warns when the RMS bridge width at the coarsest level exceeds L/4
    (ARCH §4.4).
  - `run()` yields `n_blocks` results, each with `n_sweeps`, means for every observable,
    move statistics and a finite `energy_drift`.
  - `equilibrate()` records no observables.
  - **Edge cases:**
    - `n_blocks = 0` yields nothing;
    - `sweeps_per_block = 1`;
    - calling `run()` without `equilibrate()` is allowed;
    - an observable that raises an exception propagates it, and the simulation stays
      usable.

### Step 8.4: Periodic recomputation and renormalisation

- **Refs:** ARCH §4.3 and §5.3.
- **Legacy finding fixed:** LR B8.
- **Fortran replaced:** `main.f90:298-305` and `:324-331` (`check_freq`), and
  `utilities.f90:118-151` (`renormalize`).
- **Tests first:**
  - Every `check_interval` sweeps the energies are recomputed and the orientations
    renormalised.
  - Drift is reported in `BlockResult.energy_drift`.
  - An artificially corrupted cache is detected and repaired.
  - **Edge cases:** `check_interval = 1`; `check_interval` larger than the run; all
    energies zero (free rotors) gives no NaN.

### Step 8.5: Step-size tuning

- **Refs:** ARCH §6.4.
- **Tests first:**
  - `equilibrate(tune=True)` moves each move's acceptance towards the target (within
    ±0.1 for the harmonic oscillator).
  - Scales are frozen afterwards: `run()` never changes them.
  - **Edge case:** a move that is always accepted (free particle, exact bridge) stays
    within its bounds and does not diverge.
  - **Bisection scale is floored at 1** (decided in Phase 7): below 1 each bridge stage is
    an independence proposal narrower than its target, which is exact in the limit but not
    geometrically ergodic (`Bisection` docstring, BENCHMARKS.md step 7.2). Tuning a
    bisection whose acceptance is below target at scale 1 leaves the scale at 1 (fewer
    `levels` is the remedy) and says so in the tuning report. Test: a stiff oscillator
    where the acceptance at scale 1 is below the target; the tuned scale is exactly 1.
  - **Physics:** the path covariance is still exact after tuning, because tuning happens
    only before production.

### Step 8.6: State and restart

- **Refs:** ARCH §7.
- **Legacy finding fixed:** LR A7.
- **Fortran replaced:** none; the legacy code had no restart capability.
- **Tests first** (`tests/unit/test_state.py`):
  - `get_state()` contains only plain data. It survives `pickle` and
    `np.savez(allow_pickle=False)` after flattening.
  - **Exact continuation:** n sweeps in one go equal k sweeps, `get_state`, a new
    `Simulation` with `set_state`, then n − k sweeps, bit for bit. Checked with
    PCG64DXSM, Philox, SFC64 and MT19937, and mid-block.
  - **Edge cases:**
    - a state from a different `STATE_VERSION` raises;
    - a state from a differently configured simulation (N, M or bit-generator type)
      raises with a diff of what differs;
    - restoring into a simulation that has already run.

### Step 8.7: Concurrency

- **Refs:** ARCH §9.
- **Tests first** (`tests/unit/test_concurrency.py`):
  - Two threads running the same seed give bit-identical results. Different replicas
    differ.
  - Building simulation B doesn't change simulation A (rotor tables, statistics).
  - Two threads take less than 1.6× the single-thread wall time, which shows the GIL is
    released.
  - A `ProcessPoolExecutor` with the `spawn` start method runs 2 replicas.
  - **Edge case:** the same `Generator` passed to two simulations is detected where
    possible (identity check), with a warning.

### Phase 8 outcome (2026-11-24)

- **State** is a flat dict (arrays, numbers, strings; the RNG state as a JSON string), so
  `np.savez(**state)` works without pickle. `set_state` checks configuration keys (N, M,
  d, orientation width, cache strategy, move names, bit generator) and lists every
  difference; a failed `set_state` changes nothing. There is no simulation-level
  accumulator state: `run()` can only be checkpointed between blocks.
  `BlockAccumulator.get_state` remains for custom drivers.
- **Counters:** `equilibrate()` zeroes the move counters at its end; `run()` never resets
  them, and `BlockResult.index` continues across `run()` calls and restarts.
- **Periodic check:** every `check_interval` sweeps (`sweep()`, not `step()`), project
  every bead and recompute the cache; `RuntimeWarning` above `1e-10 + 1e-8 max|V|`.
- **Tuning:** `R = min(20, n)` rounds, `scale *= exp(a - target)`, bounded to
  `[max(min_scale, s0/100), 100 s0]` (`Move.min_scale`, 1 for Bisection); a warning names
  a move that ends at a bound with its acceptance on the wrong side. (Changed in Phase 10:
  Bisection is no longer tuned, see the Phase 10 outcome.)
- **`PairCorrelation`** is density-normalised (`g -> 1`) only when every dimension is
  periodic; otherwise it is the pair-distance density (legacy normalisation, B13 fixed).
  It rejects N = 1.
- **Shared generators:** a lock-guarded weak registry (`id(bit_generator)` -> live
  owner), registered only after construction succeeds; the one deliberate piece of
  module-level mutable state (ARCH §9).
- `HarmonicTrap` and `QuarticTrap` reject periodic dimensions (shared
  `_validation.reject_periodic`). Construction checks and the bridge-width warning come
  before any kernel is built, so their tests compile nothing.
- `test_simulation_minimal.py` restores a snapshot per test: 8 compiling builds instead of
  14 (not 4: trial parameters cannot be changed on a `Simulation`, so each α needs its
  own build).
- Numba against C (driver re-run, no hot path changed): 1.75 / 1.53 / 1.62 / 1.41, as
  after step 7.6.
- End-of-phase review: kernel assembly and the pre-compilation checks moved out of
  `Simulation.__init__` into `pigs/_assembly.py`; the snapshot-and-restore pattern of three
  test files is `tests/helpers/harness.py::SharedSimulation`; observables that normalise in
  `bind` raise before it; `equilibrate` has one sweep loop; `set_state` takes any mapping
  (the `np.load` result directly).
- Fast suite: 261 s, 1431 tests (231 s after Phase 7; the concurrency tests add ~15 s).

---

## Phase 9: Analysis tools

### Step 9.1: `pigs.analysis.statistics`

- **Refs:** ARCH §6.7.
- **Legacy finding fixed:** LR A9.
- **Python replaced:** `polarpigs_analysis.py:10-47` (binning and correlation).
- **Tests first** (`tests/unit/test_analysis.py`):
  - For an AR(1) series with known ρ:
    - `binning_analysis` plateaus at the exact standard error;
    - `integrated_autocorrelation_time` ≈ (1 + ρ)/(2(1 − ρ));
  - The jackknife equals the standard error for the mean, and is correct for a ratio
    estimator.
  - `combine_replicas` gives the inverse-variance weighting.
  - **Edge cases:** series shorter than `min_bins`; constant series (error 0); NaN input
    raises; multi-dimensional observables along axis 0.

### Phase 9 outcome (2026-11-24)

- Behaviour is fixed by the docstrings in `pigs/analysis/statistics.py`. All four functions
  take samples along axis 0 (lists accepted, `ArrayLike`), reject non-finite input, and
  treat further axes as independent components.
- `binning_analysis` returns the whole curve (bin sizes 1, 2, 4, ... while at least
  `min_bins` bins remain); it does not pick the plateau. The automated choice (Jonsson's
  rule) stays in `tests/helpers/stats.py`, which tests keep independent of the library.
- `integrated_autocorrelation_time` uses the `1/2 + sum rho` convention (so
  `error = sqrt(2 tau var / n)`), an FFT autocorrelation and Sokal's window (`c = 5`); a
  constant component gives exactly 1/2.
- `jackknife` returns the bias-corrected estimate; `n_blocks` blocks of `n // n_blocks`
  samples, the remainder unused.
- `combine_replicas` treats a zero error as an infinite weight (the zero-variance case of
  step 10.3).
- Tests are exact where possible: AR(1) references in `tests/helpers/reference.py` give
  the exact expected binning error at every bin size, τ_int is checked against an O(n²)
  brute force, and the jackknife against the identity `x̄² − s²/n`. Team B's tests are in
  `tests/unit/test_analysis_estimators.py`.
- End-to-end check (`MixedEnergy` of a two-particle trap, 8 replicas of 4096 sweeps): the
  τ_int error agrees with the replica scatter (ratio 1.06).
- Numba against C: no hot path changed, driver not re-run.
- End-of-phase review: `validation/phase7/bisection_efficiency.py` uses
  `integrated_autocorrelation_time(window_c=6)` (identical to its old routine), and
  `tests/helpers/test_stats.py` uses the shared `ar1_series`.
- Fast suite: 263 s, 1481 tests (261 s after Phase 8; the analysis tests take ~2 s).

---

## Phase 10: Physics validation against exact results (milestone M6)

All tests are marked `slow`. Each compares to a reference from §0.3. The number of
replicas is chosen so the target standard error is ≤ 10⁻³·|E₀|.

| Step | Test file | System | Reference | Checks |
|---|---|---|---|---|
| 10.1 | `physics/test_harmonic_oscillator.py` | 3D isotropic harmonic oscillator, N = 4, non-interacting, exponential and Gaussian Ψ_T | Gaussian path covariance (finite τ), and $E_0=3\omega/2$ | E per particle at finite τ, *exact*; radial density against $\lvert\psi_0\rvert^2$ |
| 10.2 | `physics/test_single_dipole.py` | Linear rotor, −u cos θ, several u/B values | $m=0$ transfer matrix (finite τ) and diagonalisation | E; ⟨cos θ⟩; cos θ histogram |
| 10.3 | `physics/test_coupled_oscillators.py` | 2 coupled 1D oscillators | $E_0=(1+\sqrt{1+2\gamma^2})/2$, and zero variance with the exact Ψ_T | Every E sample is identical |
| 10.4 | `physics/test_free_rotors.py` | N free rotors, Ψ_T = 1 | E = 0; uniform orientation; $e^{-Bl(l+1)\tau\Delta s}$ correlations | Exact |
| 10.5 | `physics/test_coupled_rotors.py` (new) | 2 rotors, α cos θ₁ cos θ₂ − u Σ cos θ | Two-rotor $m_1=m_2=0$ transfer matrix (finite τ, both actions) and diagonalisation in the $P_lP_{l'}$ basis | E, ⟨cos θ⟩, ⟨cos θ₁ cos θ₂⟩ exact; E as β → ∞ |
| 10.6 | `physics/test_action_convergence.py` | 1D quartic oscillator | Transfer matrix and diagonalisation | The simulation reproduces the exact finite-τ energy of each action at several τ and β (the orders τ², τ⁶ are asserted on the reference in the fast suite); the primitive error is resolved at coarse τ; convergence in β at rate E₂ − E₀ (a symmetric trial does not overlap the odd first excited state) |
| 10.7 | `physics/test_periodic.py` (new) | Free gas in a box; a spring-bound pair in a box; the same pair in a slab (periodic x, y, open z, trapped in z) | Free links (any action); Gaussian path of the relative coordinate (and of z) | E = 0, uniform density, g = 1, link correlations $e^{-q^2\lambda\tau s}$; pair and slab E and g(r) exact; minimum image exercised across the box faces |
| 10.8 | `physics/test_harmonic_cluster.py` (new) | **Interacting:** N = 6 particles in 3D, trap ½mω²x² plus pair term ½k\|x_i − x_j\|² | Normal modes: $E_0=\tfrac d2[\omega+(N-1)\sqrt{\omega^2+Nk/m}]$. The action is quadratic, so the primitive action's Gaussian path covariance is exact at finite τ. | E and the full bead covariance at finite τ, exact; zero variance with the exact Ψ_T. This is the many-partner test of the energy cache and of acceptance updates for every partner, under every move type. |
| 10.9 | `physics/test_dipolar_rotor_pair.py` (new) | **Interacting:** 2 rotors at fixed separation $\mathbf r\parallel\hat z$, with the full anisotropic dipole term $D(\hat n_1\cdot\hat n_2-3n_{1z}n_{2z})$; positions frozen | Lowest eigenvalue by sparse diagonalisation in the $\lvert l_1m_1\rangle\lvert l_2m_2\rangle$ basis. The total $M$ is conserved, so use $M = 0$, and converge in $l_\max$. | E as β → ∞. This is the first test of a pair term that depends on all orientation components, not just $n_z$. |

**Edge cases across these tests:** β just above convergence; the smallest valid M for
each action; per-particle masses in a mixture (10.1 with two values of λ, compared with
the exact per-species E).

### Phase 10 outcome (2026-11-24)

- **No sampling bug found.** 69 slow tests in 9 files compare the full driver
  (`Simulation`, `equilibrate`, `run`) against exact references. Every finite-τ
  comparison is exact (`GaussianPath`, transfer matrices), and the β → ∞ limits carry a
  rigorous bound on the mixed estimator, `0 ≤ E_mix − E₀ ≤ e^{−βΔ}(⟨H⟩_T − E₀)/|c₀|²`, below
  0.2 of the statistical error. Every file also checks that the same samples reject a
  plausible wrong reference (λ, B, k, τ or D off by 5%, the other action, no minimum
  image). Coverage includes:
  - all three move types and all three cache strategies on a 6-particle interacting
    cluster, including the bead covariance;
  - pair trial terms;
  - per-particle λ and B;
  - periodic and slab boundaries;
  - a pair term that depends on every orientation component;
  - the smallest valid M of each action.
- **Library change: bisection is not step-size tuned.** Its acceptance collapses above the
  natural widths (3D, 3 levels: 0.96 at scale 1, 0.06 at 1.4). The tuner therefore
  oscillated between its floor of 1 and ~1.6 and ended wherever the round count left it. Its
  "use fewer levels" warning also fired falsely, because it reported the acceptance
  measured before the final clip. `Move.tuned` (False for `Bisection`) replaces
  `Move.min_scale`. `equilibrate(tune=True)` leaves bisection scales as given and warns
  only if a bisection's acceptance during tuning is below
  `simulation.BISECTION_LOW_ACCEPTANCE = 0.1`.
- **New references** (fast tests in `tests/helpers/test_reference.py`):
  - `TransferMatrix.rotor_pair_m0`: two rotors, product grid of the m₁ = m₂ = 0 sector,
    exact at finite τ for both actions;
  - `rotor_vector_matrices` and `dipolar_rotor_pair_energies`: Condon–Shortley matrix
    elements and diagonalisation at fixed total M.

  `tests/helpers/physics.py` holds the shared test systems: pair spring (optionally
  shifted with a cutoff), Gaussian pair Jastrow, single-axis trap and trial for slabs,
  `HarmonicCluster` with its exact Ψ_T and `GaussianPath`, and `collect`.
- **Plan corrections** (the table above is updated):
  - 10.6: the orders τ², τ⁶ are properties of the action formula, which the reference
    shares, and the fast suite asserts them. This file checks that the simulation follows
    the reference at each τ and β. The β rate is E₂ − E₀, not E₁ − E₀: a symmetric trial
    does not overlap the odd first excited state.
  - 10.7: replaced by three exactly solvable cases (free gas, spring-bound pair in a box,
    pair in a slab).
  - 10.5: uses the exact two-rotor transfer matrix as well as the diagonalisation.
- **Precision against the 10⁻³ |E₀| target:**
  - Met for 10.1, 10.3 (finite τ), 10.8 and 10.9. 10.9 meets it only with a fitted
    three-term Jastrow (`a(n₁z² + n₂z²) + b n₁z n₂z + c n₁·n₂`, c₀² = 0.9994); Ψ_T = 1
    would need ~10⁸ sweeps.
  - Missed within the 150 s per-file budget, by a factor 2–5: 10.2 (2.7·10⁻³), 10.5
    (2.3·10⁻³), 10.6 (1–6·10⁻³) and 10.7 (4–5·10⁻³ of the physical energy, without the
    spring's constant shift).
  - These comparisons are exact at finite τ, so the target only sets their sensitivity.
- **Default schedule:** its fixed 3 levels are accepted rarely at coarse τ (~0.15 at
  τ = 0.125 in 3D, natural widths). Several tests therefore use 2 levels for efficiency,
  not correctness. Its rigid move accepts everything when V is nearly flat, so tuning
  rightly warns at the upper bound (free rotors, a weak field).
  Decided: no τ-dependent default; choosing move parameters is up to the user, and the
  caveats are documented (`default_schedule`, `Bisection`, ARCHITECTURE §7).
- **Run time:** slow suite 9.5 min on a quiet machine, every file ≤ 94 s. Fast suite
  1485 tests.
- Numba against C: no hot path changed (the tuning change is Python-level), driver not
  re-run.

---

## Phase 11: Cross-validation against the legacy Fortran code (milestone M7)

### 11.0 Principle

The new and legacy codes sample the **same discrete distribution** when they share β, M,
the action, the potential and Ψ_T:

- the trapezoid weights are identical: `greens_function.f90:110-143`;
- the 6th-order blocks are aligned the same way: blocks start at Fortran slice 1, which
  is `pigs` slice 0 (`greens_function.f90:162-174`).

Their expectation values must therefore agree **exactly at finite τ**, not just in the
limit τ → 0. The comparison is purely statistical, and any significant difference is a
bug in one of the codes.

The move schedules don't need to match. Only the stationary distribution is compared, in
Tier 1 below. Tier 2 matches the proposals too, and compares acceptance ratios as a
stricter diagnostic.

### Step 11.1: Legacy build harness (`validation/legacy/build.sh`)

- **Refs:** LR T7. The CMake build fails on Debian-named HDF5 libraries, so the script
  compiles directly with `h5fc`, as was done for the legacy review.
- **Do:**
  - Compile the core with each of the 6 problems used below, in two variants: default
    (6th order) and `-DSECOND_ORDER`.
  - Record the `gfortran` and HDF5 versions and the legacy source checksum in
    `validation/legacy/build/BUILD_INFO.json`.
- **Test** (`tests/legacy/test_build.py`, marked `legacy`): every binary exists and runs
  a tiny input, writing an `.h5` file with `energy_per_particle`.

### Step 11.2: Case definitions as the single source of truth (`validation/legacy/cases/*.toml`)

Each case file holds the physical parameters, which both codes read, plus
legacy-specific and new-specific settings. The case-file loader translates parameters
between the two codes:

| Legacy namelist key (`main.f90:48-50`) | `pigs` equivalent |
|---|---|
| `beta`, `nslice` | `TimeGrid(beta, n_slices)` |
| `lambda`, `brot` | `Translation(lam=…)`, `LinearRotor(B=…)` |
| `np`, `ndims`, `periodic`, `side` | `System`, `PeriodicBox(side)` |
| `bilevel` | `Bisection(levels=…)` |
| `t_fac`, `r_fac` | `Bisection(scale=…)` |
| rigid widths `t_fac·√(λτ)`, `r_fac·√(Bτ)` | `RigidMove(scale=…)`, absolute |
| `prot_move`, `times/(times+1)` (`main.f90:182`) | `MoveSchedule` weights (Tier 2 only) |
| `r_only` / `t_only` | DOF frozen (no moves) |
| `-DSECOND_ORDER` build | `PrimitiveAction()` |
| `&PROBVARS` | potential and trial `params` |

### Step 11.3: Legacy runner (`validation/legacy/run_legacy.py`)

- **Replaces:** `pptypes.py` and `polarpigs_sub.py.in`, which require Python 2 and SGE
  (LR T3, T4).
- **Do:**
  - Write the namelist file.
  - Run R replicas, R ≥ 32, as parallel subprocesses using
    `polarpigs <input> <outdir> <index>` (`main.f90:58-100`).
  - **Give every replica an explicit, distinct, non-zero seed.** This avoids the shared
    seed in LR B1 and the weak automatic seed in LR B2, including the `rank + pid = 83`
    collision.
  - Read `energy_per_particle` and the problem datasets with `h5py`. Fortran is
    column-major, so the axes come back reversed (LR §3.4).
  - Drop the blocks before convergence, average each replica, and write
    `validation/legacy/reference/<case>.json`. It records, per observable, the
    per-replica means, the overall mean, its standard error and R, together with the
    case parameters and `BUILD_INFO`.
- **Test:**
  - The runner refuses to reuse seeds.
  - It detects identical replicas (a regression guard for LR B1).
  - Its JSON matches a schema.
- **Commit** the reference JSON files, which are small. Raw output goes in
  `validation/legacy/output/`, which is gitignored.

### Step 11.4: Comparison cases

L1–L6 are legacy problems that compile with the current core (LR §2). They exercise the
core well, but their interactions are weak tests. Only L3 and L4 interact, and both have
N = 2, so each particle has one partner. In both, the interaction depends on a single DOF:
L3 is quadratic in $x$, and L4 is a product of $n_z$ components.

No compiling legacy problem covers:

- interactions with many partners;
- an anisotropic interaction that couples positions and orientations, which is the
  research use case;
- both DOFs moving under an interaction;
- interactions under periodic boundaries.

L7–L9 add these. They need legacy problem files ported or written first (step 11.4a).

Everything else in the case files follows the default parameters.

| Case | Legacy problem | Settings | Builds | Observables compared |
|---|---|---|---|---|
| L1 | `single_dipole` | `r_only`, u_mf = 2, a_wf = 1, B = 1, β = 8, M = 257, bilevel = 3 | 6th and 2nd order | (V_c, T, E); polarisation z; cos θ histogram (legacy is normalised per particle and per bin count: `single_dipole.f90:38-53`; renormalise before comparing) |
| L2 | `iso_harmonic_oscillator` | `t_only`, N = 4, mass = 1, ω = 1, λ = 0.5, a_wf = 1, β = 6, M = 129 | 6th and 2nd order | (V_c, T, E); radial density (the legacy writes it unnormalised, LR B13: normalise in the runner) |
| L3 | `int_1d_harmonic_oscillators` | `t_only`, N = 2, d = 1, mass = 1, λ = 0.5, γ = 0.5, β = 6, M = 65 | 6th order | E. Ψ_T is exact only for mass = 1 (`int_1d_harmonic_oscillators.f90:173-198` against `:72-79`), so both codes must show zero variance |
| L4 | `int_rigid_rotors` | `r_only`, N = 2, α = 1, u_mf = 1, γ_wf = 1, B = 1, β = 8, M = 129 | 6th and 2nd order | (V_c, T, E) |
| L5 | `quartic_oscillator` | `t_only`, N = 1, d = 3 (hard-coded by the legacy: `quartic_oscillator.f90:78`), k = 1, a_wf = 0.5, λ = 0.5, β = 6, M = 65 and M = 129 | 6th and 2nd order | (V_c, T, E); radial density. The two M values let Tier 1 confirm that both codes have the same τ error |
| L6 | `free_rotors` | Both DOFs, periodic, N = 4, side = 5, B = 1, β = 4, M = 65 | 6th order | Tier 2 only; E = 0 trivially |
| L7 | `polarized_trapped_dipoles` (ported, step 11.4a) | **Interacting, both DOFs:** 2D trap, N = 7 (the smallest filled shell its `calculate_sites` accepts; then 19), dipolar coupling of positions and orientations, field $u_\text{mf}$ | 6th and 2nd order | (V_c, T, E); $g(r)$; polarisation |
| L8 | `triangular_lattice` (ported, step 11.4a) | **Interacting, many partners, periodic lattice sums:** N = 12 (nmax = 2), rotations only, positions pinned, coupling tensor `smat` (`triangular_lattice.f90:159-249`) | 6th and 2nd order | (V_c, T, E); polarisation (4 components) |
| L9 | `periodic_gaussian_core` (new, step 11.4a) | **Interacting under periodic boundaries:** 3D box, N = 8, Gaussian-core repulsion $\varepsilon e^{-r^2/2\sigma^2}$ with $\sigma$ small enough that $V(L/2)<10^{-8}\varepsilon$, translations only, Ψ_T = 1 | 6th and 2nd order | (V_c, T, E); $g(r)$ up to L/2 |

**L8 and the legacy lattice sums.** The legacy `smat` has two errors that published
results share: it is truncated, which makes it 0.66% too weak (N6, step 3.4), and its
diagonal blocks lack the ½ of the self-image energy, which makes the energy of polarised
states 2.4% too high at N = 12 (B16). `CouplingTensor` uses the same energy formula as
the legacy `vext` + `vint`, so passing it the legacy tensor unchanged reproduces both
errors. The Tier 1 comparison must compare like with like, so L8 passes the legacy tensor,
read from the step 11.4a driver output, to `CouplingTensor` through `validation/legacy/`
(`legacy_truncated_smat`, which warns on use; §0.5). L8 then also runs `pigs` twice more
and reports each shift in (V_c, T, E) and the polarisation, with error bars, in
`REPORT.md`: once with the Ewald tensor with its diagonal blocks doubled (isolating N6),
and once with `dipolar_coupling_tensor` as it is (the correct result). Those numbers tell
whether published results need correcting. `deformed_square_lattice` has the same flaw but is out of scope (LR B14).

Together, the cases cover these combinations:

| | N = 1 | N = 2 | N ≥ 7 |
|---|---|---|---|
| No interaction | L1, L5 | | L2 (4), L6 (4) |
| Interaction depends on one DOF | | L3 (x), L4 ($n_z$) | L8 (all of $\hat n$), L9 (x, periodic) |
| Interaction couples x and $\hat n$ | | | L7 |

**Legacy quirks to control for:**

- **LR B6:** in `r_only` runs, rare translation moves happen. Set `lambda` to a small
  positive value so they are harmless. Positions don't enter the potential in L1 or L4.
- **LR B5:** NaN rejections. They are negligible, but a significant disagreement in a
  rotor case should first be re-run with the new code's `angle_between` (atan2) replaced
  by a plain `acos` to rule this out.
- **LR N1:** the rotor table's precision floor in the tails. Choose Bτ ≥ 0.01, so the
  legacy table build is fast (LR P2) and the tails don't matter.
- **LR B4:** acceptance counters overflow. Keep legacy runs below 2³¹ attempts per
  replica, or compute acceptance ratios from shorter runs.

### Step 11.4a: Porting and writing the interacting legacy problems

The goal is to put interacting physics through the **unchanged legacy core**, so that L7–L9
test the core rather than new code.

- **Location.** Ported and new problem files live in `validation/legacy/problems/`.
  Nothing under `legacy/` is modified.
- **Porting rules** for `polarized_trapped_dipoles` and `triangular_lattice`:
  1. Change only the interface: the current signatures (`problem_template.f90`), and
     `ln_trial_wf` returning a *ratio* computed from `sim%xt*` and `sim%x*` (LR B14).
     Keep `vext`, `vint` and `init_problem` byte-for-byte where possible. Review the
     diff against the original, and commit it as `*.port.diff`.
  2. Replace `kin()` with the correct local kinetic energy (LR B15). The ported files
     therefore differ deliberately from the originals in this one place. Record that in
     each file's header.
  3. `triangular_lattice` needs only steps 1 and 2 (it fails to compile only in
     `ln_trial_wf`). `polarized_trapped_dipoles` needs the full interface change.
- **New problem.** Write `periodic_gaussian_core.f90` directly against
  `problem_template.f90`.
- **Tests first** (`tests/legacy/test_ported_problems.py`, marked `legacy`):
  - A small Fortran driver, `validation/legacy/problems/check_energy.f90`, links a
    problem module. It reads configurations from a text file and prints `vtot`, the
    pair terms and `kin` for each.
  - On 100 random configurations, the results match `pigs`'s `slice_energy` and
    `kinetic_local` for the equivalent potential and trial, to 1e−12 relative.
  - For L8, the `smat` tensor printed by the driver matches the tensor passed to
    `pigs.CouplingTensor`.
  - These tests separate porting mistakes from core disagreements: once they pass, a
    Tier 1 failure on L7–L9 points to a sampling bug, not a potential bug.
- **Edge cases:**
  - L7 rejects N not in {7, 19, 37, …} (`polarized_trapped_dipoles.f90:226-230`);
  - L8 requires an even nmax (`triangular_lattice.f90:194-197`);
  - L9 rejects any σ for which $V(L/2)$ exceeds the tolerance.

### Step 11.5: Tier 1, expectation values (`tests/legacy/test_legacy_agreement.py`)

- **Markers:** `legacy` and `slow`. The test runs only with `--run-legacy` when the
  reference JSON is present.
- **For each case and build:**
  1. Run R new-code replicas with matched physics, using the default schedule and the
     seeds from `spawn_rngs`.
  2. Per observable component, compute $z=(\mu_\text{new}-\mu_\text{legacy})/\sqrt{\text{SE}_\text{new}^2+\text{SE}_\text{legacy}^2}$
     from per-replica means; use Welch's t-test if R is small.
  3. Apply Holm–Bonferroni across all components and cases, at a family-wise α = 0.01.
- **Positive controls**, which must *fail* the comparison and so prove the test has power:
  - the new code at M = 65 compared with the legacy at M = 129 for L5 with the primitive
    action, where the τ² bias is several standard errors;
  - the new code with u_mf changed by 2% for L1;
  - the new code with the dipole strength `c_dd` changed by 2% for L7. This shows that
    the comparison can detect a wrong interaction, not just a wrong one-body term.
- **Arbitration:** if a case disagrees, compare both codes with the exact finite-τ
  transfer-matrix reference (§0.3) for L1, L3 and the 1D slices of L5. The code that
  misses the exact value is the one with the bug.
- **Report:** write a summary table (case, observable, legacy, new, z, p) to
  `validation/legacy/REPORT.md`.

### Step 11.6: Tier 2, acceptance ratios with matched proposals

- **Goal:** with identical proposal kernels, the acceptance ratio of each move type is a
  property of the stationary distribution, so the two codes must agree.
- **Do:**
  - Configure a "legacy-mimic" schedule:
    - the legacy proposal shapes, which `pigs` deliberately does not have (§0.5): a
      half-normal rotor angle and a level-0 random walk around the old end bead. Write
      them in `validation/legacy/mimic.py` as subclasses of `LinearRotor` and
      `Bisection` (`LegacyHalfNormalRotor`, `LegacyBisection`). They are not physically
      wrong, only slower, but follow §0.5 anyway;
    - bisection with `levels = bilevel` and `scale = r_fac`/`t_fac`;
    - rigid moves with absolute widths `r_fac·√(Bτ)` and `t_fac·√(λτ)`
      (`sampling.f90:1345`, `:1514`);
    - weights `times : 1` (`main.f90:182`) and `prot_move`.
  - Parse the legacy `*.accr.txt` (`data_structures.f90:115-181`): per-type and
    per-stage acceptance.
- **Test:**
  - Per-level bisection acceptance and rigid acceptance agree within combined binomial
    standard errors (Holm-corrected).
  - The legacy stage indexing matches: stage 0 is the endpoint move and stage L the
    final one (`sampling.f90:394-505`).
- **Interpretation:** a Tier 2 failure with a Tier 1 pass points to a proposal-width or
  stage-structure mismatch, not to a physics bug.

---

## Phase 12: Examples and documentation (v0.1)

### Step 12.1: Examples run

- `examples/single_dipole.py` and `examples/harmonic_trap.py` run to completion with
  reduced lengths, through a `--quick` flag.
- **Test:** `tests/test_examples.py` (slow) runs both with `--quick`.

### Step 12.2: Documentation is accurate

- **Test:** README code blocks are extracted and executed (`tests/test_readme.py`, slow),
  so the documented API cannot drift from the code.
- Update [ARCHITECTURE.md](ARCHITECTURE.md) wherever the implementation deviated, and
  record why in a "Decisions" appendix.
- Update the README status banner.

### Step 12.3: Test-suite review

A critical pass over the whole suite with one question: can substantially the same
coverage come from fewer compiled kernels (§0.6)? This may mean rewriting tests, for
example several unit tests sharing one richer system that exercises more code paths at
once, merging parametrisations that compile separate kernels without testing a separate
code path, or folding the allocation subprocess (`test_allocations.py`, which compiles
every kernel a second time) into fewer, larger cases. The aim is a fast suite that CI can
run on every push; record the suite time before and after.

### Step 12.4: Release checklist for v0.1

- [ ] All non-legacy tests pass: `uv run pytest`, including the slow tests.
- [ ] Tier 1 legacy agreement passes for L1–L5 and L7–L9, and all three positive
      controls fail as expected.
- [ ] Tier 2 has been run, with any discrepancies explained in `validation/legacy/REPORT.md`.
- [ ] Performance baseline recorded: sweeps per second for L1, L2 and a 64-particle
      dipolar system, for both codes. This is informational only, with no pass/fail
      threshold.
- [ ] No mutable module-level state (`grep` audit, plus `test_concurrency.py`).
- [ ] Test-suite review (step 12.3) done; fast-suite time recorded.

---

## Out of scope for v0.1

- Everything on the roadmap below.
- Cross-validation for the remaining stale legacy problems (`deformed_square_lattice`,
  `periodic_potential`, `lattice_model_1d`; LR B14). `polarized_trapped_dipoles` and
  `triangular_lattice` are ported in step 11.4a.
- The `feynman_spectrum` post-processor (LR T1).

---

## Roadmap after v0.1

R1 comes first: it is the main limitation for the research use case (dipolar particles
that move under periodic boundaries). The order of the others is not yet decided.

### R1: Long-range interactions between moving particles in a periodic box

- **Limitation in v0.1** (stated in the README): pair terms with `images="minimum"` must
  have `cutoff <= L_min / 2`, so a long-range interaction between moving particles in a
  periodic box cannot be simulated. Long-range interactions work under open boundaries,
  in traps and for pinned lattices.
- **Design, already in place in v0.1:** an image-summed pair interaction is pairwise and
  periodic in `dr`, so it fits the pair interface and the per-particle energy cache
  unchanged. Pair terms declare `images="included"` (step 3.1), each term of a composite
  potential is validated on its own (step 8.3), and the Ewald core exists (step 3.4).
- **Do:**
  - a builder in `pigs/potentials/lattice_sums.py` that tabulates the image-summed pair
    function over the cell for a fixed box: for dipoles, the six independent
    components of the dipole tensor $T_{ab}(\mathbf{dr})$ on a grid, so that
    $\phi=\hat n_i^T T(\mathbf{dr})\,\hat n_j$ (or $\hat z^T T\hat z$ for a fixed
    polarisation);
  - smooth interpolation (for example tricubic), with the grid chosen from a requested
    accuracy, and the singular nearest-image term $1/r^3$ evaluated analytically rather
    than interpolated;
  - a `Potential` wrapper with `images="included"`, composable with a short-range term
    (steep repulsion, or a fitted potential minus its dipolar asymptote; ARCH §6.5).
- **Tests first:**
  - the table matches a direct Ewald evaluation at random displacements, to the
    requested accuracy, including near the cell boundary and near $\mathbf{dr}=0$;
  - the pair function is periodic and symmetric under $i\leftrightarrow j$
    (`check_potential`);
  - **consistency with pinned lattices:** particles frozen at lattice sites give the
    same energy as the step 3.4 `CouplingTensor` for the same lattice;
  - the result does not depend on the Ewald splitting parameter or the box replica
    count used to build the table;
  - the cost per pair evaluation is recorded in `validation/BENCHMARKS.md`.
- **Physics validation:** a small dipolar system in a periodic box against an
  independent reference (exact diagonalisation for two particles, or published results),
  and convergence in box size.

### R2: The broken path and off-diagonal estimators

ARCH §12 and LR §8; the v0.1 design keeps it cheap to add.

### R3: Nonlinear rotors

A new DOF (quaternion state) implementing the same kernel bundle and passing
`test_dof_contracts.py`.

### R4: Neighbour lists and many-body potentials

Beyond the `CustomPotential` escape hatch.

---

## Appendix: map from existing test stubs to steps

| Stub file | Step(s) |
|---|---|
| `tests/unit/test_rng.py` | 0.2, 1.1 |
| `tests/unit/test_numba_patterns.py` (new) | 0.2 (closure-factory pattern) |
| `tests/test_conftest.py` (new) | 0.1 (`--run-legacy` gate) |
| `tests/helpers/test_stats.py`, `test_reference.py` (new) | 0.3, 0.4 |
| `tests/unit/test_geometry.py` | 1.2 |
| `tests/unit/test_boundary.py` | 1.3, 8.3 (cutoff and link warnings), 1.6 (`unwrapped`) |
| `tests/unit/test_time_grid.py` | 1.4, 1.6 |
| `tests/unit/test_rotor_propagator.py` | 2.1 |
| `tests/unit/test_dof_translation.py` | 2.2 |
| `tests/unit/test_dof_rotor.py` | 2.3 |
| `tests/unit/test_dof_contracts.py` (new) | 2.4 |
| `tests/unit/test_potentials.py` | 3.1, 3.4, 3.5 |
| `tests/unit/test_energy_kernels.py` | 3.2, 3.3 |
| `tests/unit/test_trial.py` | 4.1, 4.2 |
| `tests/unit/test_action_primitive.py`, `test_action_blocks.py`, `test_action_extrapolated.py`, `test_action_integration.py` (new) | 5.1, 5.2 |
| `tests/unit/test_moves_detailed_balance.py` | 6.1, 6.2, 7.2, 7.3 |
| `tests/unit/test_bisection_mechanics.py` (new) | 7.1 |
| `tests/unit/test_schedule.py` | 6.3, 7.4 |
| `tests/unit/test_simulation_minimal.py`, `test_simulation.py` (new) | 6.4, 8.3–8.5 |
| `tests/unit/test_observables.py` | 8.1 |
| `tests/unit/test_accumulators.py` | 8.2 |
| `tests/unit/test_state.py` | 8.6 |
| `tests/unit/test_concurrency.py` | 8.7 |
| `tests/unit/test_analysis.py`, `test_analysis_estimators.py` (new) | 9.1 |
| `tests/physics/*` | 10.1–10.9 |
| `tests/legacy/*` (new) | 11.1–11.6, including 11.4a (`test_ported_problems.py`) |
