# Compilation

The cost of PIGS is one loop: propose a move, evaluate the change of the potential energy
($O(N)$ per bead), accept or reject. It runs $10^5$ to $10^6$ times per sweep. It has to be
compiled, and it has to call the *user's* potential without going through Python. `pigs`
uses Numba in nopython mode, with NumPy arrays as the only data containers, so that
potentials, trial wavefunctions and kernels are all ordinary `@njit` functions that the
compiler can specialise and inline.

A sweep is compiled end to end: move selection, every move and every acceptance test run in
a single Numba call, so there is no per-move Python dispatch. Python is entered once per
sweep, to evaluate the observables.

## The kernel-factory pattern

Each component holds `@njit` functions and exposes a *factory*: a Python function that runs
once and returns new `@njit` functions closing over the ones it was given. For example, the
energy of one particle is built from the potential's one-body and pair functions and the
boundary's minimum-image kernel (in outline; the library's version differs in detail):

```py
def make_particle_energy(one_body, pair, displacement):
    @njit(nogil=True)
    def particle_energy(x_s, u_s, p, xp, up, species, params, pair_out, work):
        e = one_body(xp, up, p, species[p], params)
        for j in range(x_s.shape[0]):
            if j == p:
                continue
            displacement(xp, x_s[j], work)  # minimum-image vector, into caller's scratch
            pair_out[j] = pair(work, up, u_s[j], p, j, species[p], species[j], params)
            e += pair_out[j]
        return e

    return particle_energy
```

Numba treats the closed-over functions as compile-time constants and inlines them, so the
user's potential ends up inside the compiled move, with no indirect call. The library's own
kernels are built the same way: a DOF's kernels close over its tables and the boundary, the
action's over the grid, the energy kernels over the potential, the trial kernels over the
trial terms, a move over all of these, and the schedule over the moves. Moves are compiled
per DOF, so each (move, DOF) pair becomes its own kernel with the geometry inlined, and the
compiled code never branches on the DOF type.

The user-facing components follow the same pattern. `Potential.__add__` generates a summed
kernel (so a sum of potentials is one compiled function), and `TrialWavefunction.__mul__`
does the same for the terms of a trial function.

The alternatives were worse. Passing functions as first-class arguments would make every
pair term an indirect call that cannot be inlined. `jitclass` and `structref` are
experimental and give no better specialisation.

## What compiles when

Numba compiles a function the first time it is called with concrete argument types, not when
it is defined, and the factories above only *define* functions.

1. **`Simulation(...)` validation** (potential, trial, action, moves, observable names) is
   plain Python and fast.
2. **Assembly** (`pigs._assembly.assemble`) builds the boundary kernels (once per boundary
   instance and dimension, then shared), the DOF kernel bundles and their rotor tables, the
   energy kernels, the action kernels, the trial kernels, each move's kernel and the
   schedule's `run_steps`. The constructor already calls the energy `recompute` to fill the
   cache, and the action's `log_ratio_full` to check the initial path, so those compile
   during construction.
3. **The first sweep** compiles the move kernels and the dispatch chain, and the first
   measurement compiles the trial's `kinetic_local`.

Compilation takes a few seconds per simulation, and a second simulation of the same
structure in the same process pays it again: each factory call produces new functions.
For production runs this is negligible. It is not negligible in a test suite, which is why
the tests share compiled simulations (see [Testing](../developer/testing.md)).

Nothing uses Numba's disk cache (`cache=True`), and a test keeps it out of `src/pigs`. The
cache is invalidated only when the file that defines a function changes, not when a function
that it calls from another module does, so it can silently run stale machine code; it also
cannot cache kernels that close over user functions.

## Runtime parameters and frozen globals

Numba freezes the globals and closed-over arrays that a function uses into the machine code
at compile time: changing them afterwards has no effect, and a different value needs a
recompile. `pigs` uses this on purpose for structure and avoids it for values:

- **Structure is frozen.** The tables built for a simulation (the rotor propagator tables,
  the width tables $\sqrt{\lambda 2^k\tau}$, the box lengths, the cache strategy, the number
  of bisection levels) are closed over by the kernels. They belong to the one build, are
  read-only afterwards, and are never shared through global state.
- **Parameters are runtime arguments.** The `params` of a potential or trial function is an
  argument of every call: any Numba-compatible value (a float array, a tuple of arrays, a
  record). Changing a coupling constant, a trap frequency or a field strength therefore needs
  no recompile, and a scan over a parameter reuses the compiled kernels (by assigning new
  `params`, not by closing over a Python float). Precomputed tables, such as a lattice sum
  stored in a `CouplingTensor`, are passed the same way.

In your own potential, then, put anything you may want to vary in `params`, and treat module
constants as frozen at the moment of the first call.

## `nogil` and inlining

Every compiled kernel is `@njit(nogil=True)`, so the GIL is released while a sweep runs, and
simulations in separate threads proceed in parallel (see
[Random numbers and concurrency](random-numbers-and-concurrency.md)).

The kernels that a move calls for each bead (`particle_energy`, `delta`, `commit`, and the
translation DOF's `sample_bridge`, `log_bridge_density` and `log_link`) are
`inline="always"`. A compiled call that is not inlined pays an atomic reference-count
increment and decrement per array argument, which LLVM cannot remove, and for a small system
this dominated a move. Selecting a pair term's parameters once per particle, instead of
inside the per-pair loop, removes the same overhead there. Inlining depends on code size and
is fragile, so a change to a hot path should be re-measured (see
[Benchmarks](../developer/benchmarks.md)).

No kernel allocates: a small array in Numba is a heap allocation that costs more than the
arithmetic of a whole free link. The kernels take caller-owned scratch buffers and return
small vectors as tuples, and a test (`tests/unit/test_allocations.py`) enforces it for the
DOF kernels.

## Limits

User code has to be Numba-compilable: no Python objects, dictionaries of mixed types or
arbitrary library calls inside a potential. `pigs.testing.check_potential` and `check_trial`
catch contract violations early. Where a many-body potential or a neighbour list does not fit
the one-body-plus-pair interface, `CustomPotential` takes the two energy kernels directly.
