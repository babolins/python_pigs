# Branch B (`cpp-core`): C++ engine with batched C++ physics and a Numba prototyping path — PLAN

Base: branch A (`numba-inlining`, commit efa67db, the Numba baseline). Research: /tmp/pB/research/BRIEF-toolchain.md,
BRIEF-architecture.md. This file is committed on the branch as `PLAN_CPP_CORE.md` and removed when
the branch is done (decisions move into docs/).

## Goals and constraints (from the user, 2026-11-25)
- Performance path: user potentials and trial wavefunctions written in C++, batched pair interface.
  Prototyping path: today's `@njit` functions keep working with the same API shape.
- Consider moving more than the pair loop into C++: we port the whole sweep engine (moves, DOFs,
  actions, energy cache, schedule, RNG draws). Python keeps the API, validation, observables,
  analysis, checkpoints and the block loop.
- Target: modern x86-64 Linux (and WSL2); macOS nice to have; native Windows not a target. Source
  distribution is the supported path (`pip install .`/`uv sync` builds with a system C++20 compiler
  and cmake >= 3.18); wheels optional later. Dev box is aarch64 (2 SIMD lanes): x86 numbers are
  measured on the user's machine later.
- Keep the interface shape. Each term owns its parameters (functor-like terms), which removes the
  "params is any Numba value" constraint and fixes the reassign-after-construction bug.

## Architecture
```
Python  pigs.Simulation, System, TimeGrid, moves/actions config, observables, analysis, state
   |      (validation, assembly, block loop, measurements)            nanobind, GIL released per sweep
C++     pigs._core (precompiled at install, -O3, -march=native by default for source builds)
          Path + EnergyCache, Boundary, DOFs (translation, linear rotor + propagator tables),
          actions (primitive, extrapolated), moves (SingleBead, Bisection, Rigid), schedule,
          RNG adapter (NumPy bitgen_t + libnpyrandom normals), counts/scales
   |      calls physics once per bead through a C ABI table (no per-pair indirection)
Physics plugins (C ABI, `include/pigs/abi.h`, versioned):
   (a) built-in terms (C++ headers, precompiled into _core);
   (b) user C++ terms: generated TU (pigs headers + user struct) compiled at runtime by the system
       compiler, cached by hash in the user cache dir, loaded with ctypes; batched pair loop with
       gather/compaction/scatter in the pigs headers, xsimd-backed `pigs::vmath`;
   (c) user @njit terms: today's per-bead kernel factories exported as `numba.cfunc` (raw pointers,
       shapes frozen in the closure, values read live), error_model="numpy".
```
Energy plugin (sketch; B2 finalises it): `particle_energy(ctx, slice, p, xp, up, pair_out)` and
`slice_energy(ctx, slice, e_out)`, both ADD into the output arrays and return the sum; `pairwise`
flag (false for many-body custom terms: forces cache "none"). The core sums several plugins
(e.g. a precompiled HarmonicTrap + a user C++ pair). All C++ terms of one Potential are compiled
into one TU when a runtime compile happens anyway (fused pair loop). Trial plugin: `log_ratio`
(per end-bead move) and `kinetic_local` (per measurement).

Parameters: each term owns float64 NumPy buffers (a 1-D array, or a dict of named arrays/scalars
for C++ terms). Shapes are structural (in the compile hash / cfunc closure); values are read through
pointers at call time, so in-place changes and `term.params = same-shape value` (copied in place)
never recompile and always reach a running Simulation. `Potential.params` of a sum stays a tuple of
the terms' params (backwards compatible).

User-facing API (target shape):
```py
pot = pigs.Potential(pair=lj_njit, params=np.array([1.0, 1.0]), cutoff=2.5)  # unchanged
cpp = pigs.Potential.from_cpp(SOURCE, params={"eps": 1.0, "sigma": 1.0}, cutoff=2.5)
pot = cpp + pigs.HarmonicTrap(1.0)
trial = pigs.TrialWavefunction.from_cpp(SOURCE, params={"b": 1.1}, cutoff=...) * pigs.GaussianTrial(
    0.2
)
cpp.params["eps"] = 2.0  # live, no recompile
```
SOURCE defines one struct with whichever of `one_body`, `pair` (scalar) or `pair_batch` (batched),
and for trials `*_derivs`, it provides; pigs generates the params struct. Custom (many-body)
kernels: `CustomPotential`/`CustomTrial` accept either njit kernels (as today, new params rule) or
C++ source (`from_cpp`).

## Phases (each: RA if needed -> test writers -> implementers; all checks green; commit)
B0 Build system. scikit-build-core + nanobind, `src/pigs/_core` extension (C++20), `cpp/` and
   `include/pigs/` trees, pyproject (`no-build-isolation-package`, build deps in dev + docs groups,
   editable rebuild, cache-keys), CI workflow and docs job updated, developer docs (build, dev loop,
   compiler requirements). Smoke test: `pigs._core` imports, version, a trivial bound function.
B1 C++ foundations with Python bindings in `pigs._core.testing`: RNG adapter (bitgen capsule,
   libnpyrandom normals, uniform, random_index), boundary (min image, wrap, displacement), geometry,
   DOF kernels (translation incl. periodic image sums; linear rotor incl. propagator table build and
   lookup), actions (primitive, extrapolated incl. negative-weight policy and coarse dominance).
   Tests: the existing DOF/action/geometry/propagator contract tests parametrised over both
   implementations (Numba reference still present), plus statistical checks of the samplers.
B2 Physics plugin ABI (C, `pigs/abi.h`) and energy cache + trial in C++, with the Numba path only:
   user and built-in njit terms exported as numba.cfunc per bead (params rebuilt from a `double**`
   context, values live). Per-term params ownership: float64 arrays or tuples of them; assignment
   copies in place (reaches a running Simulation). Tests: energy-cache and trial-kernel tests
   parametrised over numba/cpp; params semantics. (Spec: SPEC-B2 in the lead's notes.)
B3 Moves, schedule and sweep in C++; Simulation switched to the C++ engine; get_state/set_state;
   tuning; negative-weight policy/exceptions mapped to Python errors; GIL released per sweep;
   bit_generator lock per sweep. The Numba engine kernels are deleted (Numba stays only for the
   prototyping path). Full fast + slow suites green (statistical and physics tests unchanged except
   where they test Numba mechanics, which are removed or replaced).
B4 C++ physics terms: public headers (`pigs/potential.h`, `pigs/trial.h`, `pigs/vmath.h` over
   vendored xsimd) with the batched pair interface (gather/compaction/scatter) and the scalar
   convenience form; built-in potentials and trials reimplemented as C++ terms (precompiled into
   _core); runtime compiler driver for user C++ (`$PIGS_CXX`/`$CXX`, flags, cache dir, hash, flock +
   atomic rename, readable compile errors); fused sums of C++ terms; C++ CustomPotential.
   Examples and docs for writing C++ physics. Tests: agreement with the njit versions of the same
   physics, cache behaviour, error reporting.
B5 Performance: port benchmarks (Numba-vs-C driver -> engine vs hand-written C++), measure here and
   provide an x86 run script for the user's machine; decide (measured) whether to move the per-sweep
   Python work (built-in observables, block accumulation) into C++; profile small-N overhead.
B6 Docs and cleanup: rewrite how-it-works/compilation.md as the architecture page, README, user
   guide, developer guide; remove dead Numba-engine docs/tests; final maintainability review;
   remove PLAN_CPP_CORE.md.

## Risks / open questions
- Statistical tests with fixed seeds will see different draws (NumPy normals instead of Numba's);
  they are statistical, so they should pass, but any that only pass by luck will surface.
- Exceptions: C++ exceptions must not cross the C ABI (plugins return status codes); Numba cfunc
  errors cannot propagate (error_model numpy, no raises in the hot path).
- Compile-time of user TUs including xsimd (~2.3 s): cache; include vmath only when used.
- x86 vectorisation unverified until measured on the user's machine.
