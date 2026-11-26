# Running simulations

## Building a `Simulation`

```py
sim = pigs.Simulation(
    system,
    potential=pot,
    trial=trial,
    grid=grid,
    action=pigs.ExtrapolatedAction(),  # default
    moves=moves,  # default: pigs.moves.default_schedule(system, grid)
    observables=[pigs.MixedEnergy(), pigs.PairCorrelation(r_max=5.0, n_bins=100)],
    rng=pigs.default_rng(seed=2026, replica=0),
    initial=None,  # see Systems
    cache="particle",  # "none", "particle" or "pair"
    check_interval=100,  # sweeps between full energy recomputations
)
```

{py:class}`pigs.Simulation` validates everything first: the potential and trial against
the system, the action and every move against the grid, and the observable names for
uniqueness. Then it builds the path, fills the energy cache, compiles your `@njit` or C++ terms (a few
seconds the first time; built-in terms need none) and finally binds the observables. Errors name the
offending setting; warnings flag a bridge that is wide against a periodic box, or a
generator shared with another simulation.

`cache` selects the energy-cache strategy, a speed and memory trade-off with no effect on
the physics: `"particle"` (the default) stores the energy of each particle on each slice,
`"pair"` also stores every pair term (memory $\propto MN^2$, small $N$ only) and `"none"`
stores only the slice energies.

## Equilibration and production

```py
sim.equilibrate(2000, tune=True)

for block in sim.run(n_blocks=500, sweeps_per_block=50):
    ...
```

{py:meth}`~pigs.Simulation.equilibrate` runs sweeps without measuring, optionally tunes
the move scales (see [Moves](moves.md)) and zeroes the move statistics. How many sweeps
are needed depends on the start: monitor the energy of a pilot run for a trend.

{py:meth}`~pigs.Simulation.run` is a generator that yields one
{py:class}`pigs.BlockResult` per block of `sweeps_per_block` sweeps. After every sweep each
observable is measured once, and the block holds the mean of those samples. The
generator is lazy, so you can save each block as it arrives or stop early; call `run`
again to continue the same chain (the block index carries on). `Simulation.sweep()`,
`step(n)` and `measure()` are available for custom drivers.

### The block result

{py:class}`pigs.BlockResult` holds plain data only:

| Field | Meaning |
|---|---|
| `index` | Number of blocks the simulation completed before this one |
| `n_sweeps` | Sweeps in the block |
| `means` | Observable name to block mean (a NumPy array of the observable's `shape`) |
| `move_stats` | Move name to acceptance statistics, cumulative (see [Moves](moves.md)) |
| `energy_drift` | Largest cache drift found by recomputations during the block |
| `wall_time` | Seconds spent in the block |

The keys of `means` are the observables' `name` attributes, **not their class names**:

| Observable | `means` key | Layout of the block mean |
|---|---|---|
| `MixedEnergy` | `"energy"` | `(3,)`: $V_c$, $T$, $E$, **per particle** |
| `CenterPotential` | `"center_potential"` | scalar, potential per particle |
| `PairCorrelation` | `"g_r"` | `(n_bins,)`, bins from `bin_edges` |
| `RadialDensity` | `"radial_density"` | `(n_bins,)` |
| `Polarization` | `"polarization"` | `(3,)`: mean orientation vector |
| `OrientationHistogram` | `"cos_theta"` | `(n_bins,)`, density on $[-1, 1]$ |
| `RotationalPairCorrelation` | `"g_rot"` | `(2, n_channels, n_bins)`: `[0]` real, `[1]` imaginary part |
| `RotationalStructureFactor` | `"s_k_rot"` | `(2, n_shells, n_h, n_h)`: `[0]` real, `[1]` imaginary part |

The energy is **per particle**: $E = $ `means["energy"][2]` $\times N$ is the total. Keep a
reference to an observable object to read its `bin_edges` (there is no public list of a
simulation's observables). Observable names must be unique within a simulation, so to measure the same observable
twice with different settings, subclass it and give the subclass its own `name`. See
[Observables](observables.md) for each observable's definition.

### Block counts and lengths

Successive block means are still correlated, so errors need the binning analysis of
[Analysis](analysis.md) ({py:func}`pigs.analysis.binning_analysis`), which needs at least
64 blocks to produce two levels. Rules of thumb:

- Make a block longer than the autocorrelation time of the slowest observable you care
  about, so block means are nearly independent. Estimate it from a pilot run with
  `sweeps_per_block=1` and {py:func}`pigs.analysis.integrated_autocorrelation_time`.
- Use at least a few hundred blocks. Few, short blocks make the binning analysis
  *underestimate* the error: a run of 64 blocks of 20 sweeps gave an energy about six
  standard deviations from the exact value, with a far too small error bar.
- Check that the binning curve has levelled off. If it is still rising at the largest bin
  size, the run is too short for a reliable error: run longer or use independent
  replicas.
- Energies can look right while the configurations are not ergodic. In a deep periodic
  potential (wells of depth much larger than the kinetic energy) particles can stay in
  their initial wells, with a plausible energy but a wrong density. Compare a structural
  observable (a density, $g(r)$) with an independent estimate, and start from different
  initial conditions.

## Recomputation, renormalisation and energy drift

Moves update the cached energies incrementally, so rounding errors accumulate over millions
of updates. Every `check_interval` sweeps (default 100, counted over `sweep`, `equilibrate`
and `run`; `step` does not count) the simulation:

1. projects every bead back onto its manifold: positions are wrapped into the box and
   orientations renormalised to unit length;
2. recomputes every cached energy from scratch, and
3. records the **drift**, the largest absolute change of any cache entry.

`BlockResult.energy_drift` is the largest drift in the block (0.0 if none fell in it). A
drift above $10^{-10} + 10^{-8}\max|V|$ raises a `RuntimeWarning` naming its size; the
recomputation has already repaired the cache, so the run continues. A drift
near the rounding level of the energies is the expected case. A large or growing drift is
worth investigating: check custom potentials for huge energy differences or for
inconsistencies between the one-body and pair terms.
`Simulation.recompute_energies()` does the recomputation on demand and returns the drift.

## Checkpoints

`get_state()` returns a plain dictionary of NumPy arrays, numbers and strings: the path, the
energy cache, move counters and scales, the generator state, the sweep and block counters
and the configuration keys used to check compatibility. `set_state` restores it into an
identically configured simulation, and the chain continues **exactly**: bit for bit, as
if it had never stopped.

```python
import numpy as np
import pigs


def build(rng):
    return pigs.Simulation(
        pigs.System(n_particles=1, rotation=pigs.LinearRotor(B=1.0)),
        potential=pigs.ExternalField(strength=2.0),
        trial=pigs.FieldAlignedRotorTrial(a=1.0),
        grid=pigs.TimeGrid(beta=2.0, n_slices=33),
        observables=[pigs.MixedEnergy()],
        rng=rng,
    )


sim = build(pigs.default_rng(seed=7))
sim.equilibrate(20, tune=True)
state = sim.get_state()
first = [b.means["energy"] for b in sim.run(n_blocks=2, sweeps_per_block=5)]

other = build(pigs.default_rng(seed=999))  # a different seed: the state overrides it
other.set_state(state)
again = [b.means["energy"] for b in other.run(n_blocks=2, sweeps_per_block=5)]
print(np.array_equal(first, again))

np.savez("checkpoint.npz", **state)  # saving is up to you: no pickle needed
other.set_state(np.load("checkpoint.npz"))
```

`set_state` checks the number of particles and slices, the DOF widths, the cache strategy,
the move names and the bit-generator type, and raises `ValueError` listing every
difference, without changing anything. It does *not* check the physics: the potential,
trial wavefunction, action and parameters must be the same objects you built the
checkpointed simulation from. Because `get_state` is flat and plain, `np.savez`, `pickle`
or any serialiser works, and the library never writes files itself.

## Replicas and random numbers

A simulation needs its own random generator, and it takes ownership of it: sharing one
between two simulations, or running them concurrently with one, makes both unreproducible
(a `UserWarning` is emitted when the same generator is detected in a second live
`Simulation`). Any `numpy.random.Generator` works. The default is PCG64DXSM.

```python
rng = pigs.default_rng(seed=2026, replica=3)  # PCG64DXSM, stream for replica 3
rngs = pigs.spawn_rngs(seed=2026, n=16)  # 16 independent generators
print(np.array_equal(rngs[3].random(4), pigs.default_rng(seed=2026, replica=3).random(4)))
other_kind = np.random.Generator(np.random.Philox(42))  # or any NumPy Generator
```

`default_rng(seed, replica=k)` and `spawn_rngs(seed, n)[k]` give the same stream, and
streams for different replicas are independent by construction. So give one seed to the
study and a different `replica` index to each independent run, for example the array index
of a cluster job. An integer `rng=` is accepted by `Simulation` as a seed.

Independent replicas are the simplest parallelism, and the way to a trustworthy error bar
when a single run is too correlated:

```py
from concurrent.futures import ProcessPoolExecutor


def run_replica(k):
    sim = build_simulation(rng=pigs.default_rng(seed=2026, replica=k))
    sim.equilibrate(1000, tune=True)
    return [b.means for b in sim.run(100, 50)]


if __name__ == "__main__":
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(run_replica, range(16)))
```

Combine them with {py:func}`pigs.analysis.combine_replicas`.

### Threads and processes

A simulation is single-threaded: there is no parallelism inside a sweep. Many simulations
can run side by side:

- **Processes** are the most robust choice. Each pays its own compilation time for `@njit` terms (seconds; C++ terms come from the disk cache).
  Results are plain data, so they pickle.
- **Threads** also work: the engine releases the GIL during a sweep and simulations share no
  mutable state, so a thread per simulation scales until the cores run out. Python-level
  observables hold the GIL, so heavy ones favour processes.

Use as many workers as you have physical cores, and give each its own generator.
