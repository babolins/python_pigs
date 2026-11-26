# Architecture

The cost of PIGS is one loop: propose a move, evaluate the change of the potential energy
($O(N)$ per bead), accept or reject. It runs $10^5$ to $10^6$ times per sweep, so the loop
is C++, and it has to call the *user's* potential without going through Python.

## Python configuration, C++ engine

Everything the user touches (`System`, `TimeGrid`, the actions, moves, potentials, trial
wavefunctions, observables) is a plain Python object that validates its input.
`Simulation.__init__` hands them to `pigs._assembly.assemble`, which builds one C++ `Engine`
in the extension module `pigs._core`. The engine owns:

- the **path** (NumPy arrays `x`, `u`, shared with Python, not copied) and the
  [energy cache](energy-cache.md);
- the **degrees of freedom** (`Translation`, `LinearRotor`) with their boundary, and the
  [actions](actions.md);
- the **moves** and the **schedule**, which picks a move by weight
  ([How moves are built](moves.md));
- the physics **plugins**: the potential and the trial wavefunction (below).

Python enters once per sweep: `Engine.run_steps(rng, n)` runs `steps_per_sweep` move
attempts, with no per-move Python dispatch, and returns; Python then evaluates the
observables on the path. The random numbers come from NumPy's own bit generator, through its
C interface ([Random numbers and concurrency](random-numbers-and-concurrency.md)). The GIL
is released for the whole call, so simulations in separate threads run in parallel. Move
scales and counters live in NumPy arrays that the engine reads and increments in place.

The same objects are the whole state of a simulation: nothing about it is global, and
`get_state()` / `set_state()` need only the arrays and the generator.

## The plugin ABI

The engine knows nothing about a particular potential. It calls a table of C function
pointers plus an opaque context, declared in `src/pigs/include/pigs/abi.h`
(`PigsEnergyTerm`, `PigsTrialTerm`). The calls are **per bead**, never per pair:

- `particle_energy`: the energy of particle $p$ placed at a proposed $(x_p, u_p)$ among the
  other particles of one slice. A term with pair interactions also writes each pair
  contribution to `pair_out[j]`, which the cache uses;
- `slice_energy`: the total energy of a slice and every particle's share of it (for
  recomputation);
- trial terms: `log_ratio` (the change of $\ln\Psi_T$ when one particle of an end slice
  moves) and either `derivs` (gradients and Laplacians of $\ln\Psi_T$, which the engine
  combines over a product into the local kinetic energy) or `kinetic_local` (a
  `CustomTrial`).

Arrays are row-major float64 (positions `(n, d)`, orientations `(n, w)`, species int64).
No exceptions and no Python calls cross the boundary; a non-finite energy marks an invalid
proposal and it is rejected. **Parameters are live**: a term reads its parameters through
pointers on every call, so assigning `pot.params[...]` between sweeps needs no recompilation,
and `Simulation` notices the change and recomputes the cache. Only the shape of an array is
fixed at construction. `PIGS_ABI_VERSION` (`version.h`) is checked when a plugin is loaded.

## Three ways to write physics

All three produce plugins that the engine sums (potentials) or multiplies (trial
wavefunctions). One potential may mix them.

| | Built-in C++ term | User C++ term | `@njit` term |
|---|---|---|---|
| Written as | provided (`HarmonicTrap`, `DipoleDipole`, ...) | a struct in C++ source, `Potential.from_cpp` etc. | a Python function, `Potential(pair=...)` |
| Compiled | into `pigs._core` at install | at run time, with the system compiler, cached | by Numba, as a `numba.cfunc`, at run time |
| Needs at run time | nothing | a C++20 compiler | Numba |
| Speed (translation bisection, vs hand-written C) | 1.05 to 1.3x | 1.05 to 1.3x | 1.3 to 1.5x |

Use a built-in term if one exists. Write `@njit` to try an idea quickly: it is ordinary
Python, with no compiler setup. Write C++ for production runs of a new potential, or when
you need the batched (SIMD) form of a pair term or a many-body term in C++. The timings are
those of `benchmarks/README.md` (one aarch64 machine, compare ratios, not times); C++ terms
fuse the displacement, the cutoff and the term in one pass per partner, and
all user C++ terms of one potential are compiled into one module, so their sum costs one
pass.

### `@njit` terms

The per-bead kernels that wrap the user's one-body and pair functions (and the cache logic
around them) are built by `pigs.potentials.kernels` and `pigs.trial.kernels`, compiled by
Numba and exported with `numba.cfunc` as the ABI functions. They are kernel factories:
Python functions that return new `@njit` functions closing over the user's, so Numba
treats the user's functions as constants and LLVM inlines them. The cfunc rebuilds `params`
from the context pointer on each call, so parameter values are live while their shapes are
frozen into it.

Numba's default error model makes every float division able to raise
`ZeroDivisionError`, and the raise path costs atomic reference-count operations per call
that LLVM cannot remove. `pigs` therefore recompiles the user's functions with
`error_model="numpy"` (`pigs._errmodel`), where division by zero gives `inf` or `nan`:

- A proposal with a non-finite energy is rejected, so `1 / r**2` at coincident particles acts
  as a hard core. A non-finite *initial* energy is an error (`ValueError`, "initial energy is
  not finite").
- A function that declares `error_model` itself, with either value, is used as written;
  `parallel=True` and self-recursive functions too.
- Only the function you pass in is recompiled. A helper that it calls and that divides keeps
  its own raise path: declare it `@njit(error_model="numpy")`.
- The built-in Numba functions that divide declare `error_model="numpy"` themselves.

Numba freezes module globals and closed-over arrays at compile time, so put anything you
want to vary in `params`.

### C++ terms

A C++ term is a struct whose fields are its parameters (float64 scalars or arrays), with a
`pair` and/or `one_body` function (a trial term has `log_ratio` and derivative functions),
registered with
`PIGS_POTENTIAL`, `PIGS_CUSTOM_POTENTIAL` or `PIGS_TRIAL` (`pigs/potential.h`, `pigs/trial.h`).
`pigs/plugin.h` generates the ABI functions from it: one displacement per pair, every term's
cutoff applied, minimum image or included images, and, for the batched form, SIMD batches of
partners with `pigs/vmath.h` (`exp`, `log`, `sqrt`, `erfc`; xsimd where the vector is
wider than one lane). The built-in terms are exactly such structs, compiled into
`pigs._core`. See [Potentials](../user-guide/potentials.md) for how to write one.

### Runtime compilation and its cache

A user C++ potential or trial is compiled the first time a simulation (or
`pigs.testing.check_*`) needs it, by `pigs/_cxx.py`: all the user terms of one potential
become one shared library, specialised for the system's dimension and boundary kind (open
or periodic; the box lengths stay runtime values), and loaded with `ctypes`. The library is
cached on disk under the SHA-256 of the generated source, the pigs headers, the compiler and
the flags, so changing any of them rebuilds, and an unchanged term is loaded without compiling
by every later process. Compiler, flags, cache directory, locking and errors are in
[Building](../developer/building.md#compiler-and-cache-for-c-terms). `@njit` terms are not
cached on disk (see below).

## What is compiled when

1. **`Simulation(...)` validation** is plain Python and fast.
2. **Assembly** builds the engine, the plugins and the energy cache. This is when `@njit`
   terms are compiled to cfuncs (a few seconds), user C++ is compiled or loaded from the
   cache, and the initial energy and path are checked.
3. **A sweep** is a call into the already compiled engine: there is nothing left to compile.

The built-in components need no compilation at all. The test suite shares simulations
because Numba and C++ compilation dominate its time (see
[Testing](../developer/testing.md)). Nothing uses Numba's disk cache (`cache=True`): it is
keyed on the file that defines a function, not on the functions it calls, so it can
silently run stale machine code, and it cannot cache kernels that close over user functions.

## Limits

- `@njit` terms must be Numba-compilable (NumPy arrays and scalars, no Python objects) and
  must not allocate arrays in the pair function, which is called $O(N)$ times per move.
- A C++ term needs a C++20 compiler at run time on the machine that runs the simulation
  (not for the built-ins). The target is Linux (developed on aarch64, x86-64 is the other
  intended platform). `-march=native` is the default, so a cache or a wheel is not portable
  between CPUs (`PIGS_NATIVE=OFF` for a portable wheel).
- Interactions that do not fit one-body plus pairwise (many-body terms, neighbour lists) are
  `CustomPotential` / `PIGS_CUSTOM_POTENTIAL`, which are not pairwise: only the `"none"`
  cache strategy applies and they cannot be added to other potentials.
- Observables are Python (they run once per sweep). For small systems the Python per sweep
  (about 8 to 13 microseconds, from `benchmarks/README.md`) dominates a sweep.
- A new degree of freedom, action or move is C++: add it in `cpp/` (see
  [Conventions](../developer/conventions.md)).
