# Random numbers and concurrency

## Bring your own generator

`pigs` does not implement a random number generator. A `Simulation` accepts any
`numpy.random.Generator`, on any NumPy bit generator (PCG64, PCG64DXSM, Philox, SFC64,
MT19937 or a third-party one). Numba supports `Generator` objects in nopython mode, so the
compiled kernels draw directly from your bit generator's stream.

The `rng` argument of `Simulation` goes through `pigs.as_generator`, which takes a
`Generator` (used as it is, not copied), a `BitGenerator` (wrapped), an integer seed or
`None`. The legacy `RandomState` is rejected.

The default bit generator is PCG64DXSM. NumPy recommends it for large numbers of parallel
streams; it is fast and statistically strong, and its state is small, which makes
checkpointing cheap. MT19937 is available but not the default: its state is large, it is
slow, and it fails some statistical test batteries.

## Streams for replicas

Independent replicas need statistically independent streams, and seeding them with
`seed + k` does not give that. `pigs.default_rng(seed, replica=k)` uses
`SeedSequence(seed, spawn_key=(k,))`, so the streams of different replicas are independent
by construction. `pigs.spawn_rngs(seed, n)` returns $n$ generators, and generator $k$ has
the same stream as `default_rng(seed, replica=k)`.

```py
rngs = pigs.spawn_rngs(2026, 4)  # one per replica; replica k == default_rng(2026, replica=k)
```

Whether the replicas are threads or processes does not matter: each takes its own generator.
The per-replica results are combined with `pigs.analysis.combine_replicas`.

## How the kernels use the generator

- Every acceptance test draws `rng.random()`, which is in $[0,1)$, and compares in log space,
  `log(u) < log_A`. This avoids both $\ln 0$ and the overflow of an exponential.
- Inside Numba `rng.integers` allocates on the heap on every call, so the kernels draw
  indices from `rng.random()` instead (`pigs.moves.base.random_index`).
- Inside Numba the normal and other distributions are Numba's own implementations, driven
  by your bit stream. A seed is therefore reproducible for a given Numba version, but its
  draws can differ from those of pure-NumPy calls with the same seed.

## Reproducibility and restarts

A run is a deterministic function of the generator state and the code. `Simulation.get_state()`
returns a plain dictionary that includes the generator state, as a JSON string; restoring it
with `set_state()` continues the same Markov chain exactly, bit for bit, provided that the
code versions are the same. `set_state` refuses a state from a simulation that is configured
differently, and lists what differs.

## Concurrency guarantees

The library is single-threaded *per simulation* and safe for many simulations per process,
or many processes.

- **A `Simulation` owns its generator.** Two simulations must not share one, whatever the
  threads: NumPy's own lock is bypassed inside Numba, so there is no protection, and the
  draws would interleave unpredictably. A simulation registers the bit generator it uses, and
  a second live simulation that is built on the same bit generator emits a `UserWarning`.
  The check is by identity, so it detects sharing, not equal seeds; it concerns live
  simulations only, so a generator can be reused once the first simulation has gone.
- **There is no mutable module-level state.** The rotor tables, caches and statistics all
  belong to the `Simulation`, and what is shared between simulations is immutable. The only
  deliberate exceptions are the lock-guarded registry of generators above, and the memo
  of each boundary's compiled kernels, which is built under a lock and never modified once
  built.
- **The kernels release the GIL.** Every compiled kernel is `nogil=True`, so simulations in
  separate threads really run in parallel. Numba's compiler lock makes the concurrent
  *first-time* compilation of several simulations safe.
- **Processes.** Each process compiles its own kernels once. With the `spawn` start method
  nothing depends on state inherited by a fork.

One `Simulation` object must not be driven from two threads at once (`sweep`, `run`,
`equilibrate`, `set_state`...): its path and counters are not locked. Parallelism is across
simulations, which are the replicas.
