# Golden-Master Reference Data (`tests/golden/`)

This directory contains golden-master reference data generated from the legacy Fortran 95
`polarpigs` code, along with the tests that validate `pigs` against it and the tools to
regenerate the reference files from an external checkout of `polarpigs`.

The legacy Fortran source is intentionally excluded from this repository (`.gitignore`d under
`legacy/`) due to third-party licensing constraints, so **running the tests requires no Fortran
compiler or legacy source**:

```bash
uv run pytest tests/golden/test_golden_snapshots.py      # Layer 1 (fast, deterministic, rtol=1e-11)
uv run pytest tests/golden/test_golden_observables.py    # Layer 3 (@pytest.mark.slow, |z| < 4)
```

---

## Reference Systems (`tests/golden/data/*.npz`)

Each `.npz` file holds 8 equilibrated path snapshots with pure-function evaluations (Layer 1),
autocorrelation-corrected block means and binning error bars (Layer 3), and a JSON `meta` string
recording system parameters, compiler version and flags, `fortran_source_sha256`, and date:

| File | Fortran problem | Action | Physics covered |
| --- | --- | --- | --- |
| `free_particle_1d_periodic.npz` | `periodic_potential.f90` (`v_0 = 0`) | 6th-order extrapolated | Periodic minimum-image & boundary wrapping, $V = 0$ |
| `ho_3d_primitive.npz` | `iso_harmonic_oscillator.f90` | 2nd-order primitive | 3D harmonic oscillator, exact trial, primitive action |
| `ho_3d_extrapolated.npz` | `iso_harmonic_oscillator.f90` | 6th-order extrapolated | 3D harmonic oscillator, exact trial, 6th-order action |
| `periodic_potential_1d.npz` | `periodic_potential.f90` | 6th-order extrapolated | 1D periodic cosine potential & trial kinetic energy |
| `single_dipole.npz` | `single_dipole.f90` | 6th-order extrapolated | Single quantum linear rotor in an external field |
| `dipolar_chain_1d_field.npz` | `lattice_model_1d.f90` ($u_f = 1$) | 6th-order extrapolated | 5 interacting rotating dipoles on a 1D periodic ring + field |
| `dipolar_chain_1d_zero_field.npz` | `lattice_model_1d.f90` ($u_f = 0$) | 6th-order extrapolated | 5 interacting rotating dipoles on a 1D periodic ring (zero field) |

Layer-2 move traces are intentionally omitted because `pigs` deliberately uses different RNGs
(PCG64 vs. MT19937) and improved move algorithms (Rayleigh rotational proposals, interior-anchor
Stage-0 bisection, wrapped-Gaussian periodic image sums, Poisson-resummed rotor propagator tails).

---

## Regenerating the Reference Data

### 1. Prerequisites

- System toolchain: `gfortran`, `cmake`, `libhdf5-dev` (Fortran HDF5 module + shared library),
  `libopenblas-dev`, `liblapack-dev`.
- A local checkout of `polarpigs` (placed at `legacy/polarpigs/` or any path passed via
  `--fortran-dir`) containing the bug/stability fixes and `#ifdef GOLDEN_DUMP` instrumentation
  specified below.

### 2. Required Fortran Prerequisites (on top of upstream `polarpigs`)

Before generating golden data, the external `polarpigs` source must include:

1. **Bug & stability fixes** (so the oracle itself is numerically sound):
   - `sampling.f90`: initialize `test` in `rigidmove_r` and `rigidmove_t`, and clamp
     `dot_product(v, avg)` to `[-1.0_dp, 1.0_dp]` in `transition_rot`.
   - `greens_function.f90`: evaluate `gfn_pot_6th` via log-sum-exp (factoring out $e^{-\tau a}$
     and shifting by $\max(0, x, y)$) to avoid overflow/underflow at large slice energies.
   - `single_dipole.f90` & `lattice_model_1d.f90`: implement the exact rotational local kinetic
     energy $T_L = B \sum_i [2 a u_{iz} - a^2 (1 - u_{iz}^2)]$ averaged over end slices `1` and
     `nslice` in `kin()`.
   - `periodic_potential.f90`: fix the `sin_term ** 2` typo in `kin()`.
2. **CMake option (`CMakeLists.txt`):**
   - Expose `option(WITH_GOLDEN_DUMP "Enable golden-master snapshot/series dumps" OFF)`.
   - When `ON`, add `-DGOLDEN_DUMP` to the Fortran compiler flags.
   - Leave the default (`OFF`) build completely unchanged.
3. **Non-invasive `#ifdef GOLDEN_DUMP` output in `main.f90`:**
   - Must **never** consume RNG draws or mutate the live simulation state (evaluate perturbations
     and Green's functions on an isolated local copy of the state).
   - Write two full-precision (`ES25.17E3`) text files into the run directory alongside the usual
     HDF5 output (`<stem>` = `<name>_0000000000.000`):
     - `<stem>.golden_series.txt`: header `SERIES_HEADER nouter np ndims t_only r_only` followed by
       one line per outer block: `block v_c t_est e_mix pol_x pol_y pol_z` (all energies per
       particle; polarization vector is `0 0 0` for translation-only systems).
     - `<stem>.golden_snapshots.txt`: 8 evenly spaced snapshots over production blocks. Each
       snapshot block has the sections parsed by `tests/golden/tools/convert.py`:
       `SNAPSHOT <id> <ndims> <np> <nslice> <cslice>`, `X`, `XROT`, `V_SLICE`, `LN_TRIAL`,
       `ELOCAL`, `PAIRS <n_pairs>`, `XT`, `XTROT`, `V_PERT`, `GFN_FREE_TRANS`, `GFN_FREE_ROT`,
       `GFN_POT_2ND`, and (for 6th-order builds) `GFN_POT_6TH`.

### 3. Single-Command Regeneration

```bash
uv run python tests/golden/tools/generate.py --fortran-dir /path/to/polarpigs
```

(If your checkout is at `legacy/polarpigs`, `--fortran-dir` can be omitted.)

What `generate.py` does automatically:
1. Builds **both** default (`-DWITH_GOLDEN_DUMP=OFF`) and instrumented (`-DWITH_GOLDEN_DUMP=ON`)
   Fortran binaries for each problem/action pair in a temporary directory.
2. **Verifies non-invasiveness:** runs both binaries with identical namelists and seeds and asserts
   bit-for-bit equality of `accr.txt` and all 5 HDF5 output datasets (`energy`, `kin`, `pot`,
   `x`, `xrot`).
3. Runs the 7 reference systems and invokes `tests/golden/tools/convert.py` to convert 1-based
   Fortran indices and column-major layouts to Python conventions, compute autocorrelation-corrected
   binning error bars, embed provenance metadata, and write `tests/golden/data/*.npz`.
4. **Sanity-checks the oracle** against exact analytical / transfer-matrix benchmarks (3D harmonic
   oscillator exact ground state, single dipole vs. `TransferMatrix.rotor_m0`, free particle
   $E = 0$, and zero-field dipolar chain $\mathbb{Z}_2$ symmetry) before reporting success.
